# 第 18 章 低精度算子：输入格式、缩放与实际 MMA

> 目标：区分存储 dtype、乘法精度、累积精度与输出精度；实际运行低精度输入的矩阵乘，
> 并检查 PTX 路径。FP8 能装进 tensor，并不自动证明使用原生 FP8 MMA。

## 18.1 四种精度需要分别记账

“INT8/FP8 GEMM”至少要问：输入怎样量化和存储，乘法使用哪种数值格式，累积器多宽，最终输出是什么。
Tensor Core 可以执行特定形状/类型的矩阵操作，但是否走该路径取决于架构、布局、库与编译实现。[1][2]
不能只读 tensor.dtype 或 GPU 峰值规格就宣布性能。

| 层面 | 本章 INT8 路线 | 本章 FP8 输入路线 |
|---|---|---|
| 输入存储 | signed int8，静态 per-tensor scale | float8_e4m3fn，静态 per-tensor scale |
| 局部计算 | PTX 检查 s8×s8→s32 | PTX 检查实际转换后的乘法路径 |
| 累积 | int32 | float32 |
| 输出 | 乘回 scale_a×scale_b，存 float32 | 同样反缩放，存 float32 |

精度边界与接口用 PTX/cuBLAS 文档、Triton API 和实际生成操作码交叉检查。[1][2][3]

## 18.2 INT8：尺度决定哪些数值保留下来

本章教学对称量化使用 `s=amax/127`，`q=round(x/s)`，裁剪到 −127…127，重建 `x_hat=s*q`。
全零输入单独取 s=1，避免除零。浮点 scale 是额外元数据，不计入“每元素一个字节”本身。[4]

两矩阵相乘的重建关系是：

```text
A_hat = scale_a * A_int8
B_hat = scale_b * B_int8
C_hat = (A_int8 @ B_int8) * scale_a * scale_b
```

int32 也有范围，不能无限增加 K 而不检查累积溢出。
本章 K=128，输入绝对值不超过 127，点积绝对和的上界为 `128*127*127`，远低于 int32 上限。
更长 K、zero point、分块累积或饱和规则都需重新分析，不能用本例代替通用安全边界。

## 18.3 FP8：指数扩大动态范围，也改变误差分布

E4M3 与 E5M2 在指数/尾数预算之间取舍。原始 FP8 论文中的 E4M3 对特殊值也有专门约定，
不能把“8 位浮点”理解为唯一格式。[4]
本章明确采用 PyTorch `float8_e4m3fn`，用实际 `torch.finfo` 读取可表示最大值，
取 `s=amax/FP8_MAX`，缩放后 cast，再按 scale 重建。

量化误差、乘法误差与累积误差要分开检查。
本章先与**已量化输入反量化后的 float64 GEMM**对照，检查 kernel 是否正确；
再与**原始未量化输入的 float64 GEMM**对照，估计整个低精度路线的误差。
若只看第二个误差，就可能把实现 bug 混进量化损失。

## 18.4 Amax、离群值与缩放粒度

per-tensor 的一个极端值会把整张矩阵的 scale 拉大。
INT8 线性网格随后变粗，原本小但有意义的值可能变为零。
按通道/块缩放可以减少不相关数值共享尺度的影响，却增加元数据、布局与 kernel 约束；
不能只换个 scale 张量，就假设原本的 GEMM 自动支持新粒度。[4][5]

本章 scale 根据当前静态矩阵计算，不复现训练 recipe。
训练中 current/delayed scaling、历史 amax、分布式归约等都有状态与开销；
Transformer Engine 的 delayed scaling 文档描述用历史估计尺度。[5]
这些是进一步学习的路线，不能由一次随机 GEMM 的误差推断训练会收敛。

```mermaid
flowchart LR
    X["原始输入"] --> A["按粒度计算 amax / scale"] --> Q["量化存储"]
    Q --> M["实际乘法 + 累积"] --> D["反缩放 / 输出"]
    X --> T["原始 float64 真源"]
    Q --> QT["反量化 float64 真源"]
    D --> E["分别检查 kernel 与量化误差"]
    T --> E
    QT --> E
```

## 18.5 真机：离群值影响与 PTX 证据

RTX 5090，compute capability 12.0，torch `2.8.0a0+5228986c39.nv25.05`，Triton 3.3.0。
两个 128×128 输入：普通随机矩阵，以及将 A 的一个值设为原 amax 的 100 倍。
相对 L2 误差定义为 `norm(C_hat-C_truth)/norm(C_truth)`。

| 输入 | FP16 | BF16 | INT8 | FP8 输入路线 |
|---|---:|---:|---:|---:|
| 普通随机 | 0.000362 | 0.002864 | 0.012931 | 0.036987 |
| 单个离群值 | 0.000268 | 0.003032 | 0.256293 | 0.027403 |

离群情况下，A 的 INT8 零比例从 0.0109 升到 0.8951；FP8 的零比例为 0.0007。
这是所定义分布的观测，不是“FP8 对任何离群值都安全”的结论。
相对 L2 的分母也被离群值改变，因此第二行 FP8 误差较小不等于全部普通元素更准。

两份 FP32 输入占 131,072 字节，量化后的输入占 32,768 字节；不含 scale 与输出。
但这次 PTX 给出：

```text
INT8: mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32
FP8 input: mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
```

**FP8 输入实际转成了 FP16 MMA**。本实验验证了 FP8 存储/量化后的结果，
没有验证原生 E4M3 MMA 或其吞吐。不同编译器版本可能有不同 lowering，必须再次检查。[1][3]
PTX 说明编译目标，进一步研究最终 SASS 与动态执行可用工具验证；本章没有硬件吞吐计数。

## 18.6 性能与质量的验收要同时存在

判断低精度是否值得用，要测包括量化、scale、GEMM、反量化与布局变换的完整路径。
只测已经准备好的 int8 kernel，不能代表每步都需量化输入的训练速度。
还要在目标模型/数据上评估质量和数值稳定性；局部矩阵误差不是模型准确率。[2][6]

本章只验证数值与实际编译路径，没有性能排名、训练、weight-only 或 KV 量化结论。
相关推理取舍见第 6 章；完整混合精度训练在第 35 章继续。

## 18.7 思考题

1. 存储 FP8 的 tensor 能否证明使用原生 FP8 MMA？本次证据是什么？
2. 为什么一个离群值会让很多 INT8 值归零？是否能直接断言 FP8 更好？
3. 两个 float64 真源各检查什么？
4. 输入字节减到四分之一，为什么不能据此宣布端到端提速四倍？

> 📖 **参考答案**：[Q1](../../qa/18-low-precision-qa.md#q1) · [Q2](../../qa/18-low-precision-qa.md#q2) · [Q3](../../qa/18-low-precision-qa.md#q3) · [Q4](../../qa/18-low-precision-qa.md#q4)

## 18.8 一手资料

查阅日期：2026-10-12。实验软件版本固定；引用中的开发版 recipe 仅用于解释机制。

1. [CUDA 12.9 PTX ISA](https://docs.nvidia.com/cuda/archive/12.9.1/parallel-thread-execution/index.html)：MMA 输入/累积类型。
2. [cuBLAS 12.9](https://docs.nvidia.com/cuda/archive/12.9.1/cublas/index.html)：输入、计算类型、布局与 scale 接口。
3. [Triton dot](https://triton-lang.org/main/python-api/generated/triton.language.dot.html)：低精度矩阵乘输入与累积，结合本机 PTX 验证实际 lowering。
4. [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433)：E4M3/E5M2、缩放与格式设计。
5. [Transformer Engine delayed scaling](https://nvidia.github.io/TransformerEngine/features/low_precision_training/fp8_delayed_scaling/fp8_delayed_scaling.html)：本次页面标注 2.21.0.dev0；本章不复现其训练实现或默认值。
6. [PyTorch 2.8 Numerical accuracy](https://docs.pytorch.org/docs/2.8/notes/numerical_accuracy.html)：精度模式与数值比较边界。

## 18.9 附录：源码与真实输出

在本书目录运行 `python scripts/run_exercises.py 18`。
固定 128×128、32×32 tile，代码没有任意尺寸 mask，不能直接套给非规整形状。

<!-- CODE:exercises/02-gpu-kernels/18_low_precision.py START -->
```python
#!/usr/bin/env python
"""第 18 章：INT8/FP8 输入的 Triton dot 与独立反量化矩阵乘对照。

每张矩阵一个静态 scale，128×128 演示；不训练、不测性能。
输出 PTX 操作码检查实际计算类型；FP8 存储不保证原生 FP8 MMA。
"""
import torch
import triton
import triton.language as tl


@triton.jit
def quant_gemm(A,B,C,N:tl.constexpr,INTEGER:tl.constexpr,
               SCALE:tl.constexpr,BLOCK:tl.constexpr):
    rows=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    cols=tl.program_id(1)*BLOCK+tl.arange(0,BLOCK)
    ks=tl.arange(0,BLOCK)
    acc=tl.zeros((BLOCK,BLOCK),tl.int32 if INTEGER else tl.float32)
    for start in range(0,N,BLOCK):
        a=tl.load(A+rows[:,None]*N+(start+ks[None,:]))
        b=tl.load(B+(start+ks[:,None])*N+cols[None,:])
        acc+=tl.dot(a,b)
    tl.store(C+rows[:,None]*N+cols[None,:],acc.to(tl.float32)*SCALE)


def quantize(x,kind):
    maximum=127.0 if kind=="int8" else torch.finfo(torch.float8_e4m3fn).max
    scale=x.abs().max().item()/maximum
    if scale==0: scale=1.0
    if kind=="int8":
        q=(x/scale).round().clamp(-127,127).to(torch.int8)
    else:
        q=(x/scale).clamp(-maximum,maximum).to(torch.float8_e4m3fn)
    return q,scale


def main():
    if not torch.cuda.is_available(): raise RuntimeError("需要 CUDA")
    torch.manual_seed(18)
    torch.backends.cuda.matmul.allow_tf32=False
    print(f"GPU={torch.cuda.get_device_name(0)}, capability={torch.cuda.get_device_capability(0)}")
    print(f"torch={torch.__version__}, triton={triton.__version__}")
    n=128
    for name in ["normal","outlier"]:
        a,b=torch.randn(n,n,device="cuda"),torch.randn(n,n,device="cuda")
        if name=="outlier": a[0,0]=a.abs().max()*100
        truth=a.double()@b.double()
        norm=truth.norm().item()
        print(f"\ncase={name}, full_fp32_bytes={(a.numel()+b.numel())*4}")
        for dtype in [torch.float16,torch.bfloat16]:
            out=(a.to(dtype)@b.to(dtype)).float()
            relative=(out.double()-truth).norm().item()/norm
            print(f"{str(dtype):18} relative_L2={relative:.6f}")
        for kind in ["int8","fp8"]:
            qa,sa=quantize(a,kind); qb,sb=quantize(b,kind)
            out=torch.empty(n,n,device="cuda")
            compiled=quant_gemm[(n//32,n//32)](qa,qb,out,n,kind=="int8",sa*sb,32,num_warps=4)
            dequant=(qa.double()*sa) @ (qb.double()*sb)
            torch.testing.assert_close(out.double(),dequant,rtol=2e-4,atol=2e-4)
            relative=(out.double()-truth).norm().item()/norm
            zeros=(qa.float()==0).float().mean().item()
            print(f"{kind:18} relative_L2={relative:.6f} scale_a={sa:.6f} "
                  f"zero_fraction_a={zeros:.4f} input_bytes={qa.numel()+qb.numel()}")
            opcodes=sorted({line.strip().split()[0] for line in compiled.asm['ptx'].splitlines()
                            if line.strip().startswith('mma.sync')})
            print(f"  PTX matrix_opcodes={opcodes}")
    zeros=torch.zeros(n,n,device="cuda")
    for kind in ["int8","fp8"]:
        q,s=quantize(zeros,kind)
        assert s==1 and (q.float()==0).all()
    print("\nINT8/FP8 dot 与独立反量化 float64 参考、全零 scale 边界全部通过。")
    print("仅静态 per-tensor 教学量化；没有性能、训练收敛、动态 scaling 或 weight-only 结论。")


if __name__=="__main__": main()
```
<!-- CODE:exercises/02-gpu-kernels/18_low_precision.py END -->

<!-- OUTPUT:exercises/02-gpu-kernels/outputs/18_low_precision.txt START -->
```text
GPU=NVIDIA GeForce RTX 5090, capability=(12, 0)
torch=2.8.0a0+5228986c39.nv25.05, triton=3.3.0

case=normal, full_fp32_bytes=131072
torch.float16      relative_L2=0.000362
torch.bfloat16     relative_L2=0.002864
int8               relative_L2=0.012931 scale_a=0.030834 zero_fraction_a=0.0109 input_bytes=32768
  PTX matrix_opcodes=['mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32']
fp8                relative_L2=0.036987 scale_a=0.008741 zero_fraction_a=0.0000 input_bytes=32768
  PTX matrix_opcodes=['mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32']

case=outlier, full_fp32_bytes=131072
torch.float16      relative_L2=0.000268
torch.bfloat16     relative_L2=0.003032
int8               relative_L2=0.256293 scale_a=3.222472 zero_fraction_a=0.8951 input_bytes=32768
  PTX matrix_opcodes=['mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32']
fp8                relative_L2=0.027403 scale_a=0.913513 zero_fraction_a=0.0007 input_bytes=32768
  PTX matrix_opcodes=['mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32']

INT8/FP8 dot 与独立反量化 float64 参考、全零 scale 边界全部通过。
仅静态 per-tensor 教学量化；没有性能、训练收敛、动态 scaling 或 weight-only 结论。
```
<!-- OUTPUT:exercises/02-gpu-kernels/outputs/18_low_precision.txt END -->
