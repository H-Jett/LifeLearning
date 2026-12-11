# 第 13 章 算子优化基本功：布局、资源与分支

> 本章目标：接着第 12 章的瓶颈定位，学会解释五个常见优化旋钮：shared memory 的 bank conflict、
> occupancy、向量化访存、register spill、warp divergence。用地址枚举验证布局，用 RTX 5090 实测资源与耗时。

## 13.1 优化的是哪一种浪费

同样一个数学表达式，可以有很多线程分工与数据布局。优化先问：硬件在多搬字节、多发指令，
还是等依赖、等内存？下面这张表是排查起点，不是看到症状就能确定病因的诊断书。

| 观察 | 可能的原因 | 下一步验证 |
|---|---|---|
| global memory 事务多，有效字节少 | 地址不连续或不对齐 | 画出相邻 lane 的地址，检查访存合并 |
| shared memory 请求被拆成多次处理 | 同 bank 的不同地址冲突 | 检查 shared 地址布局与 profiler 的冲突统计 |
| 活跃 warp 少 | 寄存器、shared memory、线程或 block 数限制 | 看编译资源和 occupancy 限制因素 |
| local memory 流量增加 | 寄存器溢出或线程私有数组 | 查编译产物、spill 与 local load/store |
| 分支里的有效 lane 少 | warp 内条件不一致 | 看分支指令及活跃线程情况 |

先保留正确基线，再逐项改动并复测。大工作块、少指令、高 occupancy 都只是手段。

## 13.2 Bank conflict：片上内存也有布局问题

访存合并讨论的是 **global memory**；bank conflict[^bank] 讨论的是 **shared memory**。
按照 CUDA 文档的标量 32 位访问模型，连续 word 分配到连续 bank，共 32 个 bank。
假设地址按 4 字节对齐，可以写成：

```text
word = byte_address / 4
bank = word % 32
```

一个 warp 的不同线程访问同 bank 的**不同 word**，请求需要拆分；读同一个 word 则可以广播。
不能把“32 个线程都访问 bank 0”直接判为 32 路冲突，必须检查是否是同一个地址。[1][2]

以行优先 `float tile[32][32]` 为例。lane `l` 读第 `c` 列，word 索引是 `32*l+c`，
对 32 取模得到 `c`：32 个不同 word 挤进同一 bank。
若改成 `float tile[32][33]`，索引成为 `33*l+c`，bank 是 `(l+c)%32`，各 lane 分散开。
这就是 padding[^padding] 的地址推导。数组多占 `32*4=128` 字节，32×32 原始 tile 是 4096 字节。

```mermaid
flowchart LR
    A["按列读取：lane 0…31"] --> B["行跨度 32 个 word"] --> C["全部进入同一 bank 的不同 word"]
    A --> D["行跨度 33 个 word"] --> E["分散到 32 个 bank"]
```

另一种思路是 swizzling[^swizzle]：改变逻辑坐标到物理坐标的映射。
**本章自定义的教学映射**是 `physical_col = col ^ row`，限定 `row,col` 都在 0…31：
固定 row 时是列的置换；固定 col 时，`col ^ row` 也恰好遍历 0…31，因而行读和列读都能分散到各 bank。
写入与读取必须使用同一映射。这是可以枚举证明的例子，不能直接当作 NVIDIA TMA 的硬件 swizzle 格式。
硬件 swizzle 还有粒度与对齐条件，留到第 19 章。[2]

> **边界**：这里推导的是一个 warp 的单次标量 float32 请求。
> 宽向量、其他元素宽度或矩阵指令可能被拆成多个事务，需要按实际指令分析。
> 地址模型里的 32 路冲突也不代表整个 kernel 必然慢 32 倍。

## 13.3 Occupancy：给硬件留出能切换的工作

Occupancy[^occupancy] 是每个 SM 的活跃 warp 数占硬件最大可驻留 warp 数的比例。
warp 在等待时，调度器可以选其他就绪 warp 执行；可驻留资源由线程数、block 数、寄存器、shared memory 共同限制。[1][2]

只考虑寄存器，假设每线程使用 `r` 个寄存器，每 block 有 `T` 个线程，一个 SM 有 `R_SM` 个寄存器，
则寄存器给出的 block 数上界近似为：

```text
blocks_by_registers <= floor(R_SM / (r * T))
```

这个式子省略了分配粒度，也没考虑其他限制，**不能当精确 occupancy 计算器**。
CUDA 的 occupancy API 或 Nsight Compute 能按设备和 kernel 资源给出更完整的结果。
理论可驻留数量、实际活跃 warp、实际可发射 warp，还是三件不同的事。[1][2]

工程上的取舍是：每线程多保留一些中间结果，可能减少重复加载，却占用更多寄存器；
tile 更大，可能提高复用，却消耗更多 shared memory。应比较最终耗时，不能只追求占用率。
Triton 官方 softmax 教程也把寄存器与 shared memory 资源用于决定驻留 program 数；
那是特定 kernel 的估算方法，不能原样套在所有算子上。[3]

## 13.4 向量化读取：少发访存指令，仍然要对齐

访存合并解决“**不同线程**的地址能否合并”；向量化访存[^vector] 则让“**同一线程**”的一条指令处理多个值。
例如 CUDA 中对满足条件的指针使用 `float4`，可能把多个标量 load/store 合成更宽的访问。[2][4]

条件必须一起检查：起始地址有 16 字节自然对齐、有效区域足够容纳整个向量、尾部单独处理。
原始分配对齐不意味着 `x+1` 仍然对齐。不要把任意偏移的 float 指针强转成 `float4*`。
更宽的访问不会减少数学上必需的输入输出字节，还可能提高寄存器压力。[2][4]

本章练习里 `tl.arange` 定义的是逻辑元素块；最终每线程持有什么、用哪种访存宽度，由编译器决定。
**`BLOCK=1024` 不是一个有 1024 个 CUDA 线程的 block，也不保证某条向量化机器指令。**
`num_warps=4` 才对应这个配置使用的 4 个 warp；更大的逻辑块意味着每线程可能处理更多元素。

## 13.5 Register spill：变量写在函数里，不保证就在寄存器里

Register spill[^spill] 指寄存器容纳不下活跃值时，编译器把部分值放到其他存储中。
本章 CUDA 12.9 的通常路径是 local memory：线程私有，但位于 device memory 并受缓存影响，
不是线程独享的片上高速 RAM。动态索引私有数组也可能进入 local memory，**local 流量不全是 spill**。[2]

减少 spill 可以从缩短变量生命周期、减小每线程 tile、降低展开程度开始。
强行压低寄存器上限可能使更多值溢出；也可能因 occupancy 改善而获益，需要一起看资源与计时。
仅有“寄存器数少了”并不能证明优化成功。

## 13.6 Warp divergence：先检查真正执行了哪些指令

同一 warp 内线程选择不同执行路径，会造成分支发散[^divergence]。[1][2]
例如 `lane < 16` 把一个 warp 分成两组；条件若只依赖 warp 编号，则一个 warp 内可以保持一致。

但源代码里有 `if` 不意味着机器代码一定有发散分支：编译器可对短分支使用谓词执行。
把它改成“两个分支都算，再选择结果”也不一定更快：可能多算很多工作，还会增加活跃值。[2]
尤其涉及除法、越界加载时，选择函数不一定能阻止未选表达式被计算。
练习使用 `tl.load(..., mask=...)` 来保护尾部访问，不能用“先读越界地址再 `where` 选掉”替代。

## 13.7 真机：大块工作为什么反而更慢

实验计算 `y = 2*x+1`，仅改变 `BLOCK` 和 `num_warps`。
所有配置均与 PyTorch 对照；另外用长度 1031 检查尾部 mask。
计时前完成编译与 warmup，然后把 100 次固定地址调用捕获到 CUDA Graph，
用 CUDA Event 测 7 轮 replay，取每次调用的中位数并记录最小/最大值。
这避免 Python 每次提交的间隙主导微小 kernel；结果包含图内调度，**不等于普通 eager 调用的端到端延迟**。[5]

环境：RTX 5090，torch `2.8.0a0+5228986c39.nv25.05`，CUDA 12.9，Triton 3.3.0。
大输入 `N=16,777,216` 的选取结果如下；完整结果在附录。

| BLOCK | warps | 每线程寄存器 | 编译器 spills 统计 | 中位耗时（ms） | 逻辑有效带宽（GB/s） |
|---:|---:|---:|---:|---:|---:|
| 256 | 4 | 10 | 0 | 0.069327 | 1936.0 |
| 4096 | 4 | 39 | 0 | 0.072824 | 1843.0 |
| 16384 | 4 | 167 | 0 | 0.073305 | 1831.0 |
| 65536 | 4 | 40 | 830 | 0.263420 | 509.5 |
| 65536 | 8 | 255 | 70 | 0.096273 | 1394.1 |

`65536/4` 的寄存器数降到了 40，但出现 spill，耗时约为 `256/4` 的 3.80 倍。
增加到 8 个 warp 后 spill 统计减少、耗时改善，却仍没超过较小块。
**实测事实**是资源统计与耗时同时变化；“spill 导致了多少额外 HBM 流量”仍需硬件计数器验证。
这里的 `n_spills` 是本版本编译后属性，不是动态访存次数或字节数。

小输入 `N=4096` 时，不少配置只启动一两个 program，整个 GPU 的工作量也不一样。
不能把这些时间差都归因于 occupancy。本实验没有测实际 occupancy、bank conflict 或分支效率。

带宽按一读一写的逻辑字节 `8*N / 时间` 计算；不含 spill 额外字节，也不扣除缓存命中。
重复固定地址会影响缓存状态，不能把它当成显存标称带宽的验证。
不同机器、编译器或输入规模的最佳配置应重新测量。

## 13.8 思考题

1. `tile[32][32]` 按列读为什么会冲突？改成 `[32][33]` 为什么有效？所有线程读同一个元素呢？
2. 把每线程寄存器数减半，能否推断 occupancy 翻倍、速度翻倍？
3. `float4` 是否会把传输字节减为四分之一？`x+1` 能否直接强转后读取？
4. 实验中 `BLOCK=65536, warps=4` 的寄存器数比 `16384/4` 少，为什么仍然更慢？
5. 把 `if` 改成两个表达式都计算再选择，一定能避免性能问题吗？尾部越界加载应怎样保护？

> 📖 **参考答案**（想清楚再看）：[Q1](../../qa/13-kernel-basics-qa.md#q1) · [Q2](../../qa/13-kernel-basics-qa.md#q2) · [Q3](../../qa/13-kernel-basics-qa.md#q3) · [Q4](../../qa/13-kernel-basics-qa.md#q4) · [Q5](../../qa/13-kernel-basics-qa.md#q5)

## 13.9 一手资料与实验范围

以下资料查阅日期均为 **2026-10-12**。CUDA 机制固定参考 12.9 文档；Triton 资源接口以本机 3.3.0 实测为准。

1. [CUDA 12.9 Best Practices Guide](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-best-practices-guide/index.html)：shared memory banks、padding、occupancy、控制流。
2. [CUDA 12.9 Programming Guide](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html)：内存空间、自然对齐、local memory、谓词执行与 swizzle；与 [1] 交叉核对基础机制。
3. [Triton 官方 Fused Softmax 教程](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)：编译后寄存器/shared memory 统计与驻留估算。
4. [NVIDIA：Vectorized Memory Access](https://developer.nvidia.com/blog/cuda-pro-tip-increase-performance-with-vectorized-memory-access/)：向量访存与对齐、寄存器压力的取舍；对齐要求同时核对 [2]。
5. [PyTorch 2.8 `torch.cuda.graph`](https://docs.pytorch.org/docs/2.8/generated/torch.cuda.graph.html) 与 [`CUDAGraph`](https://docs.pytorch.org/docs/2.8/generated/torch.cuda.CUDAGraph.html)：捕获和 replay API。

## 13.10 附录：本章练习与真实输出

在本书目录运行 `python scripts/run_exercises.py 13`。需要 torch、Triton 和 CUDA GPU。
练习故意保留会发生 spill 的极大配置，作为反例；不要照抄为生产默认值。

<!-- CODE:exercises/02-gpu-kernels/13_kernel_basics.py START -->
```python
#!/usr/bin/env python
"""第 13 章：bank 地址模型 + Triton 仿射算子的资源与计时。

bank 模型在 CPU 上枚举地址；GPU 实验不声称测到了 bank conflict。
需要 CUDA、torch、triton。编译和正确性检查均放在计时区间外。
"""

from collections import defaultdict
from statistics import median

import torch
import triton
import triton.language as tl


def bank_model():
    print("A) 地址模型：32 banks，每个 bank 对应连续 4-byte word 的模 32")
    patterns = {
        "row": [lane for lane in range(32)],
        "column_stride32": [lane * 32 for lane in range(32)],
        "column_stride33": [lane * 33 for lane in range(32)],
        "column_xor": [lane * 32 + (0 ^ lane) for lane in range(32)],
        "broadcast": [0] * 32,
    }
    expected = [1, 32, 1, 1, 1]
    for (name, words), want in zip(patterns.items(), expected):
        banks = defaultdict(set)
        for word in words:
            banks[word % 32].add(word)
        degree = max(map(len, banks.values()))
        assert degree == want
        print(f"{name:>18}: banks={len(banks):2}, distinct_words_per_bank={degree:2}")
    print("这只是标量 float32 单次访存的模型，不是硬件计数器或实测加速比。")


@triton.jit
def affine_kernel(X, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(X + offsets, mask=offsets < N, other=0.0)
    tl.store(Y + offsets, values * 2.0 + 1.0, mask=offsets < N)


def elapsed_ms(fn, repeat=100, rounds=7):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    # 批量捕获固定地址的 launch，避免把每次 Python 提交的间隙当成 kernel 时间。
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(repeat):
            fn()
    samples = []
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(rounds):
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / repeat)
    return median(samples), min(samples), max(samples)


def sweep(n):
    x = torch.randn(n, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    reference = x * 2.0 + 1.0
    print(f"\nB) N={n}, float32; logical_bytes={n * 8}; CUDA Graph 每配置 7 轮 × 100 次")
    print(" BLOCK warps regs spills smem(B)  median(ms)   min(ms)   max(ms) logical_GB/s")
    for block, warps in [(256, 4), (1024, 4), (4096, 4), (4096, 8),
                         (16384, 4), (16384, 8), (65536, 4), (65536, 8)]:
        def launch():
            return affine_kernel[(triton.cdiv(n, block),)](
                x, y, n, block, num_warps=warps, enable_fp_fusion=False)

        compiled = launch()
        torch.testing.assert_close(y, reference, rtol=0, atol=0)
        # 同配置另测非整块长度，确认尾部 mask 不漏写、不越界。
        tail_n = 1031
        tail_x = torch.arange(tail_n, device="cuda", dtype=torch.float32)
        tail_y = torch.full_like(tail_x, float("nan"))
        affine_kernel[(triton.cdiv(tail_n, block),)](
            tail_x, tail_y, tail_n, block, num_warps=warps, enable_fp_fusion=False)
        torch.testing.assert_close(tail_y, tail_x * 2.0 + 1.0, rtol=0, atol=0)
        middle, low, high = elapsed_ms(launch)
        # 编译后资源属性是 Triton 的版本相关接口，不能当成实测 occupancy。
        print(f"{block:6} {warps:5} {compiled.n_regs:4} {compiled.n_spills:6} "
              f"{compiled.metadata.shared:7} {middle:11.6f} {low:9.6f} {high:9.6f} "
              f"{n * 8 / (middle * 1e6):12.1f}")
    print("全部配置通过整块与尾部正确性检查；logical_GB/s 不等于 HBM 实际流量。")


def main():
    bank_model()
    if not torch.cuda.is_available():
        raise RuntimeError("GPU 计时需要 CUDA；CPU 地址模型不能代替 GPU 实验")
    torch.manual_seed(13)
    print(f"\nGPU={torch.cuda.get_device_name(0)}")
    print(f"torch={torch.__version__}, CUDA={torch.version.cuda}, triton={triton.__version__}")
    sweep(4096)
    sweep(1 << 24)


if __name__ == "__main__":
    main()
```
<!-- CODE:exercises/02-gpu-kernels/13_kernel_basics.py END -->

<!-- OUTPUT:exercises/02-gpu-kernels/outputs/13_kernel_basics.txt START -->
```text
A) 地址模型：32 banks，每个 bank 对应连续 4-byte word 的模 32
               row: banks=32, distinct_words_per_bank= 1
   column_stride32: banks= 1, distinct_words_per_bank=32
   column_stride33: banks=32, distinct_words_per_bank= 1
        column_xor: banks=32, distinct_words_per_bank= 1
         broadcast: banks= 1, distinct_words_per_bank= 1
这只是标量 float32 单次访存的模型，不是硬件计数器或实测加速比。

GPU=NVIDIA GeForce RTX 5090
torch=2.8.0a0+5228986c39.nv25.05, CUDA=12.9, triton=3.3.0

B) N=4096, float32; logical_bytes=32768; CUDA Graph 每配置 7 轮 × 100 次
 BLOCK warps regs spills smem(B)  median(ms)   min(ms)   max(ms) logical_GB/s
   256     4   10      0       0    0.000762  0.000751  0.001393         43.0
  1024     4   18      0       0    0.000816  0.000803  0.001338         40.1
  4096     4   39      0       0    0.001000  0.000982  0.001575         32.8
  4096     8   28      0       0    0.001109  0.001097  0.001849         29.5
 16384     4  157      0       0    0.001020  0.001014  0.001601         32.1
 16384     8   74      0       0    0.000943  0.000938  0.001494         34.7
 65536     4   40    860       0    0.026123  0.026080  0.026683          1.3
 65536     8  255     86       0    0.002933  0.002922  0.003484         11.2
全部配置通过整块与尾部正确性检查；logical_GB/s 不等于 HBM 实际流量。

B) N=16777216, float32; logical_bytes=134217728; CUDA Graph 每配置 7 轮 × 100 次
 BLOCK warps regs spills smem(B)  median(ms)   min(ms)   max(ms) logical_GB/s
   256     4   10      0       0    0.069327  0.069272  0.071535       1936.0
  1024     4   18      0       0    0.073768  0.073641  0.074621       1819.4
  4096     4   39      0       0    0.072824  0.072760  0.073048       1843.0
  4096     8   28      0       0    0.073058  0.072043  0.073617       1837.1
 16384     4  167      0       0    0.073305  0.073224  0.073935       1831.0
 16384     8   80      0       0    0.073170  0.073022  0.073600       1834.3
 65536     4   40    830       0    0.263420  0.263149  0.264280        509.5
 65536     8  255     70       0    0.096273  0.096181  0.096656       1394.1
全部配置通过整块与尾部正确性检查；logical_GB/s 不等于 HBM 实际流量。
```
<!-- OUTPUT:exercises/02-gpu-kernels/outputs/13_kernel_basics.txt END -->

[^bank]: [Bank conflict（共享内存 bank 冲突）](../../glossary.md#bank-conflict)。
[^padding]: [Padding（布局补齐）](../../glossary.md#padding)。
[^swizzle]: [Swizzling（地址重排）](../../glossary.md#swizzling)。
[^occupancy]: [Occupancy（占用率）](../../glossary.md#occupancy)。
[^vector]: [Vectorized memory access（向量化访存）](../../glossary.md#vectorized-access)。
[^spill]: [Register spill（寄存器溢出）](../../glossary.md#register-spill)。
[^divergence]: [Warp divergence（束内分支发散）](../../glossary.md#warp-divergence)。
