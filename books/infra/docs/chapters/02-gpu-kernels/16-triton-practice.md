# 第 16 章 Triton 实战：Residual + RMSNorm 融合

> 目标：把一个真实的算子链写成可验证的前向接口，处理 stride、调优键与首次调用成本。
> 本章实现 `RMSNorm(x+residual)`，支持连续或切片二维 float32 CUDA 输入。

## 16.1 先写清数学与接口

设输入 x、残差 r 为 `[M,N]`，缩放权重 w 为 `[N]`，本章固定参考 eps=1e−5：[1][2]

```text
z_i = x_i + r_i
inv = 1 / sqrt(sum_i(z_i*z_i)/N + eps)
y_i = z_i * inv * w_i
```

RMSNorm[^rmsnorm] 不减均值，也没有本章未声明的 bias。不能用 LayerNorm 作为同语义基线。
eps 必须显式固定；PyTorch RMSNorm 的默认 eps 跟 dtype 有关，不保证等于 1e−5。[2]

接口规定：输入同设备 CUDA float32，二维且非空，N 不超过 8192，w 连续；输出连续，输入不被修改。
只提供前向，`requires_grad=True` 时主动报错，避免训练代码以为它自动具有反向支持。
没有承诺极大有限值平方不溢出、NaN/Inf 的所有传播规则，也没实现混合精度。

## 16.2 融合保留了什么

普通 eager 公式会产生 z、z²、归约统计量与后续逐元素结果。
融合后一个 program 处理一行，把 z 与统计量留在片上，只写最终 y。
这是一种减少中间数组和发射次数的路线；实际 HBM 流量仍需 profiler 验证。[3]

```mermaid
flowchart LR
    X["x + residual"] --> Z["片上 z"] --> Q["sum(z²)/N + eps"]
    Q --> I["rsqrt"] --> Y["z × inv × w"]
    Z --> Y
    Y --> O["只写最终输出"]
```

若模型还需要返回更新后的 residual，接口就变成多输出，本章的字节账与收益也随之变化。
别为了少写一次数组，丢掉后续真正需要的结果。

## 16.3 Stride：连续性必须由接口决定

地址不是一律 `row*N+col`。输入 x 的通用二维地址为 `X+row*stride0+col*stride1`。
对 `x[:,::2]`，列 stride 是 2；忽略它就会读错元素。
本章分别传入 x 与 residual 的 stride，输出则按连续布局写回。[3]

测试不仅比较输出，还保留输入副本检查没有修改输入。
随机数种子相同不等于结果正确：必须有独立参考公式和边界案例。
本章覆盖 N=1/33/781 的连续/切片输入，以及全零输入的 eps 行为。

## 16.4 Autotune：选择的是配置，不是数学结果

本章用 `@triton.autotune` 在 1、4、8 个 warp 三个候选中选择。
`triton.Config` 描述 launch/编译配置，`key` 决定什么输入变化会触发重新比较。[4][5]

调优键包括 M、N 和两份输入的 stride。只用 N，会把少量行和大量行的测量混为一谈；
只用 shape，又可能把连续与稀疏切片的访存成本混起来。
本章 dtype 和设备支持范围固定，因此没有声称这个键已覆盖所有生产条件。
换后端、dtype 或 kernel 逻辑后，需要重新审视专门化与缓存策略。

调优会多次执行候选。覆盖写输出的 kernel 可以重复执行；如果 kernel 做累加或修改输入，
必须考虑 `reset_to_zero`、恢复状态或独立 scratch，否则调优本身就改变了计算结果。[4]
每个候选都应在目标支持范围内正确，不能靠“这次没被选中”掩盖错误配置。

## 16.5 首次调用和稳态计时分开

第一次遇到一个键，可能包含编译、读取编译缓存与调优。其成本不是一次 GPU 运算的成本。
本章分别记录首次调用的主机秒数，以及已调优后的 CUDA Graph GPU 时间。
正式计时前已运行并检查对应形状，避免在 graph capture 中触发新的编译或调优。

RTX 5090、torch `2.8.0a0+5228986c39.nv25.05`、Triton 3.3.0，M=4096：

| N | 本次最佳 warp 数 | 首次调用（s） | eager 公式 Graph 时间（ms） | 融合 Graph 时间（ms） | 比值 |
|---:|---:|---:|---:|---:|---:|
| 1024 | 1 | 0.558 | 0.037962 | 0.010135 | 3.746 |
| 4096 | 8 | 0.746 | 0.317030 | 0.115631 | 2.742 |

较宽行这次选择更多 warp；这是自动调优的观测，不是所有 GPU 的默认建议。
首次调用可能命中已有编译缓存，不能把表中秒数当作“完全无缓存的编译成本”。
性能基线是同一 FP32 **eager 公式**，不是 `torch.compile` 或某个生产 fused RMSNorm。
没有测训练反向、模型端到端速度、所有并发与形状，也没有证明全模型会快同样倍数。

## 16.6 从教学实现接到模型

接入时应依次确认输出语义、dtype/stride、误差界、生命周期、autograd，以及未覆盖输入如何走回退路径。
同一个算子在模型不同层可能形状相同，却有不同别名关系与输入生命周期。
先使用本章作为 forward-only 调优实验，再按模型需要扩展接口。

第 21 章会比较编译融合；第 44 章再把自定义算子放进完整模型测端到端收益。
“kernel 快了”与“模型快了”之间，还隔着占比、调度和其他瓶颈。

## 16.7 思考题

1. RMSNorm 与 LayerNorm 的数学差异是什么？为什么 eps 也要统一？
2. 调优键为什么包含行数和 stride？什么时候必须重新考虑键？
3. 累加型 kernel 在 autotune 中有什么风险？
4. 表中的 3.746 倍能否写成模型训练提速？首次调用秒数又代表什么？

> 📖 **参考答案**：[Q1](../../qa/16-triton-practice-qa.md#q1) · [Q2](../../qa/16-triton-practice-qa.md#q2) · [Q3](../../qa/16-triton-practice-qa.md#q3) · [Q4](../../qa/16-triton-practice-qa.md#q4)

## 16.8 一手资料

查阅日期：2026-10-12。RMSNorm 定义用论文与 PyTorch 文档交叉验证；Triton 接口用本机 3.3.0 跑通。

1. [RMSNorm 原论文](https://arxiv.org/abs/1910.07467)：均方根归一化。
2. [PyTorch 2.8 RMSNorm](https://docs.pytorch.org/docs/2.8/generated/torch.nn.RMSNorm.html)：公式与 dtype 相关默认 eps。
3. [Triton 官方 Layer Normalization](https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html)：行处理、stride 与融合结构；本章使用不同归一化公式。
4. [Triton autotune](https://triton-lang.org/main/python-api/generated/triton.autotune.html)：键、多次执行、reset/restore。
5. [Triton Config](https://triton-lang.org/main/python-api/generated/triton.Config.html)：warp 和编译配置。

## 16.9 附录：源码与真实输出

在本书目录运行 `python scripts/run_exercises.py 16`。

<!-- CODE:exercises/02-gpu-kernels/16_fused_rmsnorm.py START -->
```python
#!/usr/bin/env python
"""第 16 章：有 stride 支持、自动调优的 residual + RMSNorm 前向。

输入 CUDA 二维 float32，权重连续一维；不提供 autograd，不改变输入。
调优与编译在计时前完成。固定 eps=1e-5，与 FP32 PyTorch 公式对照。
"""
from statistics import median
import time
import torch
import triton
import triton.language as tl


@triton.autotune(configs=[triton.Config({},num_warps=w) for w in [1,4,8]],
                 key=["M","N","SX0","SX1","SR0","SR1"])
@triton.jit
def fused(X,R,W,Y,M:tl.constexpr,N:tl.constexpr,SX0:tl.constexpr,SX1:tl.constexpr,
          SR0:tl.constexpr,SR1:tl.constexpr,BLOCK:tl.constexpr,EPS:tl.constexpr):
    row=tl.program_id(0)
    col=tl.arange(0,BLOCK)
    x=tl.load(X+row*SX0+col*SX1,mask=col<N,other=0.0)
    r=tl.load(R+row*SR0+col*SR1,mask=col<N,other=0.0)
    z=x+r
    inv=tl.rsqrt(tl.sum(z*z,0)/N+EPS)
    weight=tl.load(W+col,mask=col<N,other=0.0)
    tl.store(Y+row*N+col,z*inv*weight,mask=col<N)


def apply(x,r,w,eps=1e-5):
    if x.ndim!=2 or x.shape!=r.shape or w.shape!=(x.shape[1],):
        raise ValueError("需要 X/R[M,N] 和 W[N]")
    if any(t.dtype!=torch.float32 or not t.is_cuda or t.device!=x.device for t in [x,r,w]):
        raise ValueError("需要同设备 CUDA float32")
    if any(t.requires_grad for t in [x,r,w]):
        raise ValueError("教学实现只有前向，没有 autograd")
    if not w.is_contiguous() or not 1<=x.shape[1]<=8192 or x.shape[0]<1 or eps<=0:
        raise ValueError("连续 W、非空输入、N<=8192、eps>0")
    y=torch.empty(x.shape,device=x.device,dtype=x.dtype)
    fused[(x.shape[0],)](x,r,w,y,*x.shape,*x.stride(),*r.stride(),
                         triton.next_power_of_2(x.shape[1]),eps)
    return y


def reference(x,r,w):
    z=x+r
    return z*torch.rsqrt(z.square().mean(-1,keepdim=True)+1e-5)*w


def timed(fn):
    for _ in range(10): fn()
    torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(100): fn()
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    results=[]
    for _ in range(7):
        a.record(); graph.replay(); b.record(); b.synchronize()
        results.append(a.elapsed_time(b)/100)
    return median(results)


def main():
    if not torch.cuda.is_available(): raise RuntimeError("需要 CUDA")
    torch.manual_seed(16)
    print(f"GPU={torch.cuda.get_device_name(0)}, torch={torch.__version__}, triton={triton.__version__}")
    for n in [1,33,781]:
        for strided in [False,True]:
            x=torch.randn(7,n*2 if strided else n,device="cuda")
            if strided: x=x[:,::2]
            r=torch.zeros_like(x) if n==1 else torch.randn(7,n,device="cuda")
            w=torch.randn(n,device="cuda")
            saved=x.clone()
            y=apply(x,r,w)
            torch.testing.assert_close(y,reference(x,r,w),rtol=2e-5,atol=3e-6)
            torch.testing.assert_close(x,saved,rtol=0,atol=0)
            print(f"N={n}, x_stride={x.stride()}: correctness + input-preservation passed")
    print("\nM=4096,连续 float32；cold 秒包含调优/编译，warm 为 Graph GPU 时间")
    zero=torch.zeros(3,33,device="cuda")
    torch.testing.assert_close(apply(zero,zero,torch.ones(33,device="cuda")),zero,rtol=0,atol=0)
    for n in [1024,4096]:
        x,r=torch.randn(4096,n,device="cuda"),torch.randn(4096,n,device="cuda")
        w=torch.ones(n,device="cuda")
        start=time.perf_counter(); y=apply(x,r,w); torch.cuda.synchronize()
        cold=time.perf_counter()-start
        torch.testing.assert_close(y,reference(x,r,w),rtol=2e-5,atol=3e-6)
        base,custom=timed(lambda:reference(x,r,w)),timed(lambda:apply(x,r,w))
        print(f"N={n} best={fused.best_config} cold_s={cold:.3f} "
              f"torch_ms={base:.6f} fused_ms={custom:.6f} ratio={base/custom:.3f}")
    print("验证的是同一 FP32 公式的前向；没有训练反向、torch.compile 对照或生产形状覆盖。")


if __name__=="__main__": main()
```
<!-- CODE:exercises/02-gpu-kernels/16_fused_rmsnorm.py END -->

<!-- OUTPUT:exercises/02-gpu-kernels/outputs/16_fused_rmsnorm.txt START -->
```text
GPU=NVIDIA GeForce RTX 5090, torch=2.8.0a0+5228986c39.nv25.05, triton=3.3.0
N=1, x_stride=(1, 1): correctness + input-preservation passed
N=1, x_stride=(2, 2): correctness + input-preservation passed
N=33, x_stride=(33, 1): correctness + input-preservation passed
N=33, x_stride=(66, 2): correctness + input-preservation passed
N=781, x_stride=(781, 1): correctness + input-preservation passed
N=781, x_stride=(1562, 2): correctness + input-preservation passed

M=4096,连续 float32；cold 秒包含调优/编译，warm 为 Graph GPU 时间
N=1024 best=num_warps: 1, num_ctas: 1, num_stages: 3, maxnreg: None cold_s=0.558 torch_ms=0.037962 fused_ms=0.010135 ratio=3.746
N=4096 best=num_warps: 8, num_ctas: 1, num_stages: 3, maxnreg: None cold_s=0.746 torch_ms=0.317030 fused_ms=0.115631 ratio=2.742
验证的是同一 FP32 公式的前向；没有训练反向、torch.compile 对照或生产形状覆盖。
```
<!-- OUTPUT:exercises/02-gpu-kernels/outputs/16_fused_rmsnorm.txt END -->

[^rmsnorm]: [RMSNorm](../../glossary.md#rmsnorm)。
