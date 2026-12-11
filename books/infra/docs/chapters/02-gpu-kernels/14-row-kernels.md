# 第 14 章 手撕经典 kernel ①：归约、Softmax 与 LayerNorm

> 目标：把第 13 章的布局与资源知识用到真正的行算子上。手写四个 Triton 前向 kernel，
> 对照 PyTorch 检查正确性，再解释为什么有的融合有效、有的只快一点。

## 14.1 四种算子，共用一个行处理骨架

逐元素运算各元素独立；归约[^reduction]把多个元素合成一个值；softmax 和 LayerNorm 则先归约、再广播统计量。
本章每个 program 处理一行，`tl.arange` 定义逻辑元素，多个 warp 协作完成归约。
它不会让一个线程串行算完整行，也不会把一个逻辑元素误当成一个物理线程。[1][2]

```mermaid
flowchart LR
    A["一行输入 + 尾部 mask"] --> B["线程局部处理"] --> C["warp / block 内归约"]
    C --> D["行统计量广播"] --> E["逐元素变换与写回"]
```

教学实现只支持非空、连续的二维 CUDA float32 张量，行长不超过 8192。
这是一组前向演示，没有 autograd、任意 stride、跨 block 超长行或自动调优支持。

## 14.2 Reduction：工作量相同，依赖深度可以不同

串行求和需要约 N 次相加，最长依赖链也是 O(N)。树状归约每层把元素两两合并，
总加法工作仍是 O(N)，深度降到 O(log N)。这解释了第 10 章 work/span 的意义。
线程先处理若干元素，再用 warp 内交换与 block 协作归约，通常比每个元素都走全局 atomic 更可控。[3][4]

Triton 的 `tl.sum` 描述逻辑归约，具体低层策略由编译器与布局决定。
不要把调用它视为“完全不需要懂归约”，也不要声称这段代码逐条复现了某个 CUDA shuffle 实现。
跨 block 的归约需要第二阶段或其他全局协调；普通 block 内 barrier 无法让整个 grid 同步。[4]

尾部 mask 的填充值必须是运算的单位元：求和填 0，求最大值通常填负无穷。
浮点加法改变顺序会改变舍入；正确性不能要求任意求和都与另一个实现逐位相等。
本章以 float64 求和作真源，用与绝对项之和成比例的误差界检查，避免消去后的相对误差误判。

## 14.3 Softmax：先稳定，再融合

一行有限输入 x 的稳定计算是：[1]

```text
m = max(x)
e_i = exp(x_i - m)
z = sum(e_i)
y_i = e_i / z
```

减去同一个最大值不改变精确数学结果，却避免正数指数溢出。
仅用 `exp(x)/sum(exp(x))`，在大正值输入时容易失效。
`tl.exp` 是近似指数实现，结果需要容差检查，不能要求与 PyTorch 位级一致。[1]

尾部填充要分两次处理：最大值归约里用负无穷，指数的求和里保证无效 lane 贡献 0。
若把不存在的元素当作 0，它可能超过全负数行的真实最大值；若让无效 lane 参与分母，就会改变概率。
本章还专门检查长度 33 的全负数行。

融合的目的，是把最大值、指数与分母保留在片上，不将每个中间数组写回显存。
但 `torch.softmax` 自己已经是优化过的行算子：不能拿多次 eager 运算的成本，冒充内置 softmax 的实际成本。

## 14.4 LayerNorm：统计的是一整行，不是整个 batch

本章对每行 N 个元素计算 LayerNorm[^layernorm]：[2][5]

```text
mean = sum(x_i) / N
variance = sum((x_i - mean)^2) / N
y_i = (x_i - mean) / sqrt(variance + eps) * weight_i + bias_i
```

分母是 **N**；PyTorch LayerNorm 的方差使用有偏估计，不能随意改成 N−1。[5]
本章先求均值，再对中心化值求平方和；这样避免直接用 `E[x²]-E[x]²` 时两个大数相减造成明显消去。
它仍然有 float32 舍入误差。生产实现可采用 Welford 等更稳健的归约路线，需单独验证。

mask 后的无效位置，中心化值应再次置零；不然填充的 0 减去均值后会错误进入方差。
`eps` 保证常数行的分母不为零。本章常数行的归一化部分应为零，最终输出为 bias。
LayerNorm 的反向还涉及行统计量与 weight/bias 的梯度归约，前向性能不能代表训练性能。

## 14.5 Elementwise：mask 与消除分支的边界

第四个 kernel 计算 `2*relu(x)+1`。把逐元素链条合成一次读写，可少产生中间数组。
这里用 `tl.where` 表达选择，尾部访问用 `tl.load/store` 的 mask 保护。
这段源码没有直接测量 warp divergence；“没有显式 if”也不是分支效率的硬件证据。[4]

第 13 章的边界仍适用：选择结果不能替代访问保护。
有副作用、越界地址或昂贵运算的两个分支，不能为了消除分支就一律提前计算。

## 14.6 真机：形状决定融合收益

环境：RTX 5090、torch `2.8.0a0+5228986c39.nv25.05`、Triton 3.3.0。
先跑行长 1/31/33/781/1024/4097 的随机、常数、极端有限输入，再测试 4096 行的速度。
使用第 13 章相同的 CUDA Graph + CUDA Event 方法：7 轮，每轮 100 次，取中位数；编译与检查不计时。

| 行长 | 算子 | PyTorch（ms） | 本章 Triton（ms） | PyTorch / Triton |
|---:|---|---:|---:|---:|
| 781 | sum | 0.003612 | 0.002831 | 1.276 |
| 781 | softmax | 0.006536 | 0.006028 | 1.084 |
| 781 | LayerNorm | 0.030490 | 0.007378 | 4.132 |
| 781 | relu + affine | 0.015535 | 0.006599 | 2.354 |
| 4096 | sum | 0.011552 | 0.010922 | 1.058 |
| 4096 | softmax | 0.074434 | 0.073334 | 1.015 |
| 4096 | LayerNorm | 0.074623 | 0.069366 | 1.076 |
| 4096 | relu + affine | 0.190814 | 0.073521 | 2.595 |

这次宽行 softmax 几乎一样快；逐元素链条的融合收益则更明显。
781 列 LayerNorm 的结果只说明本版本、本形状的前向差异，不能推广成“Triton 总能快四倍”。
固定地址重复会影响缓存；图内 GPU 时间不包括普通 eager 逐次 Python 提交，不含反向，
也没有用硬件计数器把差异拆解为带宽、占用率或指令吞吐。

## 14.7 思考题

1. 求和为什么填 0、最大值为什么填负无穷？LayerNorm 为什么还要对中心化后的无效元素置零？
2. 树状归约改变了哪些复杂度？为什么不能假设浮点结果与串行求和逐位一致？
3. LayerNorm 的方差为什么除以 N？常数行应输出什么？
4. 为什么 `relu+affine` 明显获益，却不能预测 softmax 也会有同样收益？

> 📖 **参考答案**：[Q1](../../qa/14-row-kernels-qa.md#q1) · [Q2](../../qa/14-row-kernels-qa.md#q2) · [Q3](../../qa/14-row-kernels-qa.md#q3) · [Q4](../../qa/14-row-kernels-qa.md#q4)

## 14.8 一手资料

查阅日期：2026-10-12。逻辑实现同时与 PyTorch 真源及本章边界测试核对。

1. [Triton 官方 Fused Softmax](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)：稳定 softmax、mask、归约与融合。
2. [Triton 官方 Layer Normalization](https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html)：均值/方差与前后向结构。
3. [NVIDIA：Optimizing Parallel Reduction](https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf)：经典归约工作分配；其硬件与性能数字属于历史示例，不用作本机性能预期。
4. [CUDA 12.9 Programming Guide](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html)：线程协作、同步与控制流边界。
5. [PyTorch 2.8 LayerNorm](https://docs.pytorch.org/docs/2.8/generated/torch.nn.LayerNorm.html)：归一化维度、方差约定、eps 与仿射参数。

## 14.9 附录：源码与真实输出

在本书目录运行 `python scripts/run_exercises.py 14`。这组教学 kernel 只有前向，支持范围见代码开头。

<!-- CODE:exercises/02-gpu-kernels/14_row_kernels.py START -->
```python
#!/usr/bin/env python
"""第 14 章：手写行归约、softmax、LayerNorm 与带 mask 的逐元素算子。

仅支持连续 CUDA 二维 float32 输入，有限非空行；LayerNorm 只有前向。
不含 autograd、跨 block 归约、自动调优或任意 stride 支持。
"""

from statistics import median
import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def row_kernel(X, Y, W, B, N: tl.constexpr, BLOCK: tl.constexpr,
               MODE: tl.constexpr, EPS: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    valid = col < N
    x = tl.load(X + row * N + col, mask=valid, other=0.0)
    if MODE == 0:
        tl.store(Y + row, tl.sum(x, 0))
    elif MODE == 1:
        # max 的填充单位是 -inf；不能用零冒充不存在的元素。
        maximum = tl.max(tl.where(valid, x, -float("inf")), 0)
        numerator = tl.exp(x - maximum)
        numerator = tl.where(valid, numerator, 0.0)
        result = numerator / tl.sum(numerator, 0)
        tl.store(Y + row * N + col, result, mask=valid)
    elif MODE == 2:
        mean = tl.sum(x, 0) / N
        centered = tl.where(valid, x - mean, 0.0)
        variance = tl.sum(centered * centered, 0) / N
        weight = tl.load(W + col, mask=valid, other=0.0)
        bias = tl.load(B + col, mask=valid, other=0.0)
        result = centered * tl.rsqrt(variance + EPS) * weight + bias
        tl.store(Y + row * N + col, result, mask=valid)
    else:
        # masked store 控制尾部；这里只做简单的逐元素选择，不宣称测到了分支发散。
        result = tl.where(x > 0, x, 0.0) * 2.0 + 1.0
        tl.store(Y + row * N + col, result, mask=valid)


def launch(x, y, weight, bias, mode, eps=1e-5):
    rows, cols = x.shape
    if x.dtype != torch.float32 or not x.is_cuda or not x.is_contiguous():
        raise ValueError("需要连续 CUDA float32 输入")
    if cols < 1 or cols > 8192:
        raise ValueError("本教学 kernel 的行长限制为 1…8192")
    return row_kernel[(rows,)](x, y, weight, bias, cols,
                              triton.next_power_of_2(cols), mode, eps,
                              num_warps=4, enable_fp_fusion=False)


def benchmark(fn, repeat=100):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(repeat):
            fn()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(7):
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / repeat)
    return median(samples)


def check():
    print("正确性：行长 1/31/33/781/1024/4097，随机/常数/极端有限输入")
    for cols in [1, 31, 33, 781, 1024, 4097]:
        for kind in ["random", "constant", "extreme"]:
            x = torch.randn(7, cols, device="cuda")
            if kind == "constant":
                x.fill_(3.0)
            elif kind == "extreme":
                x.mul_(30.0).add_(1000.0)
            w = torch.randn(cols, device="cuda")
            b = torch.randn(cols, device="cuda")
            outputs = [torch.empty(7, device="cuda")] + [torch.empty_like(x) for _ in range(3)]
            references = [x.sum(-1), x.softmax(-1), F.layer_norm(x, (cols,), w, b),
                          torch.relu(x) * 2.0 + 1.0]
            for mode, (y, ref) in enumerate(zip(outputs, references)):
                launch(x, y, w, b, mode)
                if mode == 0:
                    # 消去严重时，用 float64 真源与按绝对项之和缩放的误差界。
                    truth = x.double().sum(-1)
                    error = (y.double() - truth).abs()
                    bound = 2e-6 * x.double().abs().sum(-1).clamp_min(1)
                    assert (error <= bound).all()
                elif mode == 2:
                    torch.testing.assert_close(y, ref, rtol=2e-3, atol=3e-3)
                else:
                    torch.testing.assert_close(y, ref, rtol=2e-5, atol=2e-6)
                assert torch.isfinite(y).all()
    # 填充值必须不参与负数行的 softmax 最大值。
    x = -torch.arange(1, 34, device="cuda", dtype=torch.float32)[None, :]
    y = torch.empty_like(x)
    launch(x, y, x[0], x[0], 1)
    torch.testing.assert_close(y, x.softmax(-1), rtol=2e-5, atol=2e-6)
    print("全部通过；不覆盖 NaN/Inf、反向、非连续输入或空行。")


def timings():
    print("\nCUDA Graph 7轮×100次；固定地址，float32，行数=4096")
    print("cols operation     torch_ms   triton_ms   torch/triton")
    for cols in [781, 4096]:
        x = torch.randn(4096, cols, device="cuda")
        w, b = torch.ones(cols, device="cuda"), torch.zeros(cols, device="cuda")
        for mode, name in enumerate(["sum", "softmax", "layernorm", "relu_affine"]):
            y = torch.empty(4096, device="cuda") if mode == 0 else torch.empty_like(x)
            refs = [lambda: x.sum(-1), lambda: x.softmax(-1),
                    lambda: F.layer_norm(x, (cols,), w, b), lambda: torch.relu(x) * 2.0 + 1.0]
            custom = lambda: launch(x, y, w, b, mode)
            torch_ms, custom_ms = benchmark(refs[mode]), benchmark(custom)
            print(f"{cols:4} {name:12} {torch_ms:10.6f} {custom_ms:11.6f} {torch_ms/custom_ms:14.3f}")
    print("PyTorch 内置 sum/softmax/LayerNorm 已有优化；relu_affine 基线是多个 eager 算子。")
    print("Graph 排除了逐次 Python 提交间隙；不表示 eager 端到端速度或训练反向速度。")


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("需要 CUDA GPU")
    torch.manual_seed(14)
    print(f"GPU={torch.cuda.get_device_name(0)}, torch={torch.__version__}, triton={triton.__version__}")
    check()
    timings()


if __name__ == "__main__":
    main()
```
<!-- CODE:exercises/02-gpu-kernels/14_row_kernels.py END -->

<!-- OUTPUT:exercises/02-gpu-kernels/outputs/14_row_kernels.txt START -->
```text
GPU=NVIDIA GeForce RTX 5090, torch=2.8.0a0+5228986c39.nv25.05, triton=3.3.0
正确性：行长 1/31/33/781/1024/4097，随机/常数/极端有限输入
全部通过；不覆盖 NaN/Inf、反向、非连续输入或空行。

CUDA Graph 7轮×100次；固定地址，float32，行数=4096
cols operation     torch_ms   triton_ms   torch/triton
 781 sum            0.003612    0.002831          1.276
 781 softmax        0.006536    0.006028          1.084
 781 layernorm      0.030490    0.007378          4.132
 781 relu_affine    0.015535    0.006599          2.354
4096 sum            0.011552    0.010922          1.058
4096 softmax        0.074434    0.073334          1.015
4096 layernorm      0.074623    0.069366          1.076
4096 relu_affine    0.190814    0.073521          2.595
PyTorch 内置 sum/softmax/LayerNorm 已有优化；relu_affine 基线是多个 eager 算子。
Graph 排除了逐次 Python 提交间隙；不表示 eager 端到端速度或训练反向速度。
```
<!-- OUTPUT:exercises/02-gpu-kernels/outputs/14_row_kernels.txt END -->

[^reduction]: [Reduction（归约）](../../glossary.md#reduction)。
[^layernorm]: [LayerNorm（层归一化）](../../glossary.md#layernorm)。
