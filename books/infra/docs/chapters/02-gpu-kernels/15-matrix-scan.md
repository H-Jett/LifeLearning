# 第 15 章 手撕经典 kernel ②：矩阵、扫描与选择

> 目标：实现分块 SGEMM、split-K、转置、scan、稳定压缩与 top-k 值。
> 本章先验证工作分解与边界正确性；没有宣称这些教学实现超过 cuBLAS 或 CUB。

## 15.1 GEMM 的三重循环怎样变成 tile

矩阵乘 `C[M,N]=A[M,K]@B[K,N]` 中，M/N 确定独立输出，K 是每个输出的归约维度。
本章一个 program 负责 32×32 输出块，循环读取 32 个 K 元素的两个输入 tile，累加后写回。
同一 A tile 会参与多个输出列，同一 B tile 会参与多个输出行，因此复用输入能提高算术强度。[1][2]

```mermaid
flowchart LR
    A["A: BM×BK"] --> D["局部矩阵乘累加"]
    B["B: BK×BN"] --> D
    D --> C["C tile: BM×BN"]
    C --> K["继续下一 K tile"] --> D
    C --> O["循环结束后写回"]
```

更大的 tile 不保证更快：累加器占用寄存器，输入 staging 占用片上资源，尾部可能有大量无效元素。
生产 GEMM 还要处理流水线、线程/warp 层级 tile 与 epilogue。[1]
本章使用 `tl.dot(..., input_precision="ieee")` 做 float32 乘法，验证时用 float64 真源；
没有把默认允许 TF32 的结果误当成同一精度路线。[3]

三条边界都必须保护：M/N 尾部不写越界，K 尾部不读越界；K 不存在的位置填零。
本章故意测试 137×133 乘 133×119，以及只有一个元素的矩阵。

## 15.2 Split-K：增加并行度，也增加归约成本

M/N 很小而 K 很长时，输出 tile 太少，GPU 可能吃不满。
split-K[^split-k] 把 K 的部分工作分给多个 program，分别产生部分矩阵，最后求和。[1]
本章把 K tiles 轮转分配给 split 0…S−1；这与连续划分 K 具有相同数学目标，但实现布局不同。

```text
C_partial[s,m,n] = sum over K tiles assigned to s
C[m,n] = sum_s C_partial[s,m,n]
```

本章 scratch 是 `S*M*N*4` 字节，另有一次部分结果归约。
不能只计第一个 GEMM kernel 的时间，就宣布 split-K 提速；必须计全部工作。
数学上求和相同，浮点归约顺序不同，结果可能有不同误差。
有的实现使用 atomics 或其他协调路线；本章使用独立 scratch 与 PyTorch 第二阶段求和，避免多 program 竞争写同一输出。

## 15.3 Transpose：改的是物理排列

对连续输入，`X[r,c]` 的地址是 `X+r*N+c`，转置后的连续输出地址为 `Y+c*M+r`。
如果各线程按输入的相邻列读取，它们写输出时却可能跨行。
经典 CUDA 路线利用 shared memory 在读写之间交换分工，同时处理 bank conflict。[4]

本章用 Triton 二维 tile 描述地址变换，编译器决定跨线程的布局转换；
只验证 137×119 的实际物理拷贝逐元素正确，**没有测它是否实现了最优访存合并**。
`x.T` 的视图本身通常只改 stride，不能与真正物化转置的 kernel 时间直接比较。

## 15.4 Scan：每个输出都依赖前面的输入

Scan[^scan] 与 reduction 的差别是：归约只要总和，scan 还要每个前缀的结果。
对 `[3,1,4]`，inclusive sum 是 `[3,4,8]`，exclusive sum 是 `[0,3,4]`。[5][6]
本章用 `tl.cumsum` 在一个小行内做 inclusive scan，整数测试避免浮点顺序争议。

跨 block 的完整 scan 还需要处理块间累计量。常见教学分解是：
块内 scan → 对块总和做 scan → 给各块加上前面所有块的累计量。
它不是一次 block 内 barrier 能完成的全局协作；CUB 提供专门的 device-wide primitives。[6]

## 15.5 Stream compaction：flags 的前缀和决定写入位置

若选择 `x>0` 的元素，先得到 flags，再做 exclusive scan：

```text
x       = [3, -1, 4, 0, 2]
flag    = [1,  0, 1, 0, 1]
rank    = [0,  1, 1, 2, 2]
selected= [3, 4, 2]       # 只让 flag=1 的元素写 output[rank]
count   = sum(flag)       # 3
```

入选元素的 rank 唯一且按原位置递增，因此无需在小行内用 atomic 抢位置，也保留输入顺序。
稳定压缩[^compaction] 的输出长度是动态的；消费者只能读 `output[:count]`，后面的存储没有有效语义。
本章输出预填哨兵，并检查未选尾部没有被写入，覆盖零选择、全选择和混合选择。[7]

## 15.6 Top-k：排序网络不依赖数据分支

Bitonic[^bitonic] 排序网络由固定 compare-exchange 阶段组成。
长度为 2 的幂时，外层合并宽度依次为 2、4、8…；每轮交换距离依次减半，
配对下标为 `j=i xor distance`。方向由所在子序列决定。
本章给出手写 CPU 网络，8 个元素共做 24 次比较，与 `sorted` 对照；GPU 版本用本机 `tl.sort` 的 bitonic 实现。[8]

把全部元素排序再取前 k，只是简单 top-k 路线；小 k、大 N 时不一定合适。
本章 GPU 练习只返回最大的 k 个**值**，不返回索引，不承诺重复值的稳定顺序，也不支持 NaN/Inf。
补齐必须不能挤掉真实值，还要符合所用排序实现的数值边界。

> **本机踩坑**：Triton 3.3.0 这条排序路径用负无穷补齐，在长度 7 的测试中出现错误值。
> 查生成路径后改用 float32 最小有限值补齐，所有有限输入回归测试通过。
> 这是本版本、本机的观察，不能泛化成“负无穷在所有排序 kernel 中都不合法”。
> 更不能因为改了哨兵，就宣称支持所有非有限值。

## 15.7 真机结果与支持范围

RTX 5090、torch `2.8.0a0+5228986c39.nv25.05`、Triton 3.3.0；输入连续 float32，scan 使用小整数 int32。

| 项目 | 本次验证 |
|---|---|
| SGEMM / split-K | 三个非规整/极小形状，split=1/4，与 float64 对照 |
| 137×133 @ 133×119 | 最大绝对误差：split=1 为 1.751e−5，split=4 为 8.129e−6 |
| scratch | 该形状 split=1 为 65,212 B；split=4 为 260,848 B |
| transpose | 137×119 → 119×137，逐位相同 |
| scan / compaction / top-k | 行长 1/7/33/255，含重复值、零选择与全选择，全部通过 |

split=4 在这次样本中的误差较小，不保证总是更准。
本实验只证明所测形状的功能；没有性能排名、跨 block scan、top-k 索引或反向实现。

## 15.8 思考题

1. M/N 很小而 K 很长时，split-K 为什么可能有用？为什么增加 split 也可能变慢？
2. `x.T` 的视图操作与物化转置有什么差别？
3. 为什么 compaction 用 exclusive scan，为什么只有被选元素才能写？
4. 对重复值、NaN 和补齐哨兵，top-k 的接口必须说明什么？

> 📖 **参考答案**：[Q1](../../qa/15-matrix-scan-qa.md#q1) · [Q2](../../qa/15-matrix-scan-qa.md#q2) · [Q3](../../qa/15-matrix-scan-qa.md#q3) · [Q4](../../qa/15-matrix-scan-qa.md#q4)

## 15.9 一手资料

查阅日期：2026-10-12。CUDA/CUB 概念与 Triton 逻辑实现分别核对，代码以本机 3.3.0 运行验证。

1. [CUTLASS 4.3.3 Efficient GEMM](https://docs.nvidia.com/cutlass/4.3.3/media/docs/cpp/efficient_gemm.html)：层级 tiling、split-K 与第二阶段归约。
2. [Triton 官方 Matrix Multiplication](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)：tile 指针与工作分配。
3. [Triton `dot` API](https://triton-lang.org/main/python-api/generated/triton.language.dot.html)：float32 输入精度参数；本章以 float64 检查结果。
4. [NVIDIA：Efficient Matrix Transpose](https://developer.nvidia.com/blog/efficient-matrix-transpose-cuda-cc/)：读写分工与 shared memory 重排，其旧硬件性能不作为本机结果。
5. [Triton associative scan](https://triton-lang.org/main/python-api/generated/triton.language.associative_scan.html)：结合操作与扫描。
6. [CUB DeviceScan 文档](https://nvidia.github.io/cccl/unstable/cub/api/structcub_1_1DeviceScan.html)：inclusive/exclusive 与 device-wide scan；接口可能继续演化。
7. [NVIDIA CUB DeviceSelect 源码](https://github.com/NVIDIA/cccl/blob/main/cub/cub/device/device_select.cuh)：选择计数与稳定压缩语义。
8. [Triton v3.3.0 `standard.py`](https://github.com/triton-lang/triton/blob/v3.3.0/python/triton/language/standard.py) 与 [`sort` API](https://triton-lang.org/main/python-api/generated/triton.language.sort.html)：bitonic 实现及排序接口。

## 15.10 附录：源码与真实输出

在本书目录运行 `python scripts/run_exercises.py 15`。

<!-- CODE:exercises/02-gpu-kernels/15_matrix_scan.py START -->
```python
#!/usr/bin/env python
"""第 15 章：分块 SGEMM/split-K、transpose、行内 scan/compaction/top-k。

CUDA 连续 float32 矩阵；scan 是 int32 小行，top-k 只返回有限值、不返回索引。
这是正确性与工作分解练习，不宣称超过 cuBLAS/CUB。
"""
import torch
import triton
import triton.language as tl


@triton.jit
def gemm(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
         SPLIT: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    split = tl.program_id(2)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    # K tile 轮转分给各 split，各输出部分互不覆盖。
    for tile in range(split, tl.cdiv(K, BK), SPLIT):
        rk = tile * BK + tl.arange(0, BK)
        a = tl.load(A + rm[:, None] * K + rk[None, :],
                    mask=(rm[:, None] < M) & (rk[None, :] < K), other=0)
        b = tl.load(B + rk[:, None] * N + rn[None, :],
                    mask=(rk[:, None] < K) & (rn[None, :] < N), other=0)
        acc += tl.dot(a, b, input_precision="ieee")
    tl.store(C + split * M * N + rm[:, None] * N + rn[None, :], acc,
             mask=(rm[:, None] < M) & (rn[None, :] < N))


@triton.jit
def transpose(X, Y, M: tl.constexpr, N: tl.constexpr, TILE: tl.constexpr):
    r = tl.program_id(0) * TILE + tl.arange(0, TILE)
    c = tl.program_id(1) * TILE + tl.arange(0, TILE)
    mask = (r[:, None] < M) & (c[None, :] < N)
    tile = tl.load(X + r[:, None] * N + c[None, :], mask=mask, other=0)
    tl.store(Y + c[None, :] * M + r[:, None], tile, mask=mask)


@triton.jit
def scan_compact(X, Scan, Compact, Counts, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    x = tl.load(X + row * N + col, mask=col < N, other=0)
    prefix = tl.cumsum(x, axis=0)
    tl.store(Scan + row * N + col, prefix, mask=col < N)
    flags = ((x > 0) & (col < N)).to(tl.int32)
    rank = tl.cumsum(flags, axis=0) - flags  # exclusive scan
    tl.store(Compact + row * N + rank, x, mask=flags > 0)
    tl.store(Counts + row, tl.sum(flags, axis=0))


@triton.jit
def top_values(X, Y, N: tl.constexpr, TOP: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    # Triton 3.3.0 的此排序路径用算术交换；-inf 填充在本机产生错误结果。
    # 仅接收有限 float32，使用最小有限 float32 作为补齐哨兵。
    values = tl.load(X + row * N + col, mask=col < N, other=-3.4028234663852886e38)
    sorted_values = tl.sort(values, descending=True)
    tl.store(Y + row * TOP + col, sorted_values, mask=col < TOP)


def bitonic_network(values):
    """亲手展开 compare-exchange 网络；只用于小规模 CPU 演示。"""
    a = list(values)
    size = len(a)
    if size < 1 or size & (size - 1):
        raise ValueError("网络长度必须为 2 的幂")
    width, compares = 2, 0
    while width <= size:
        distance = width // 2
        while distance:
            for i in range(size):
                j = i ^ distance
                if j > i:
                    ascending = (i & width) == 0
                    if (a[i] > a[j]) == ascending:
                        a[i], a[j] = a[j], a[i]
                    compares += 1
            distance //= 2
        width *= 2
    return a, compares


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("需要 CUDA")
    torch.manual_seed(15)
    torch.backends.cuda.matmul.allow_tf32 = False
    print(f"GPU={torch.cuda.get_device_name(0)}, torch={torch.__version__}, triton={triton.__version__}")
    for m, n, k in [(1, 1, 1), (137, 119, 133), (64, 64, 65)]:
        a, b = torch.randn(m, k, device="cuda"), torch.randn(k, n, device="cuda")
        truth = a.double() @ b.double()
        for split in [1, 4]:
            partial = torch.empty(split, m, n, device="cuda")
            gemm[(triton.cdiv(m,32), triton.cdiv(n,32), split)](a,b,partial,m,n,k,split,32,32,32)
            result = partial.sum(0)
            torch.testing.assert_close(result.double(), truth, rtol=2e-4, atol=5e-5)
            print(f"SGEMM {m}×{k} @ {k}×{n} split={split}: "
                  f"max_abs_error={(result.double()-truth).abs().max().item():.3e}; scratch={partial.numel()*4}B")
    x = torch.randn(137,119,device="cuda")
    out = torch.empty(119,137,device="cuda")
    transpose[(triton.cdiv(137,32),triton.cdiv(119,32))](x,out,137,119,32)
    torch.testing.assert_close(out,x.T,rtol=0,atol=0)
    print("transpose 137×119 -> 119×137: exact")
    for cols in [1, 7, 33, 255]:
        x = torch.randint(-5,6,(5,cols),device="cuda",dtype=torch.int32)
        # 同时覆盖空选择、全选择和重复值。
        x[0].fill_(-1)
        x[1].fill_(2)
        scan, compact = torch.empty_like(x), torch.full_like(x, -999)
        counts = torch.empty(5,device="cuda",dtype=torch.int32)
        scan_compact[(5,)](x,scan,compact,counts,cols,triton.next_power_of_2(cols))
        torch.testing.assert_close(scan,x.cumsum(-1,dtype=torch.int32),rtol=0,atol=0)
        for row in range(5):
            expected = x[row][x[row]>0]
            count = counts[row].item()
            assert count == expected.numel()
            torch.testing.assert_close(compact[row,:count],expected,rtol=0,atol=0)
            assert (compact[row,count:] == -999).all()
        top = min(3,cols)
        values = x.float()
        y = torch.empty(5,top,device="cuda")
        top_values[(5,)](values,y,cols,top,triton.next_power_of_2(cols))
        torch.testing.assert_close(y,values.topk(top,dim=-1).values,rtol=0,atol=0)
        print(f"cols={cols}: scan/稳定 compaction/top-{top} values 通过")
    inputs = [7,1,4,1,9,-2,6,0]
    ordered, count = bitonic_network(inputs)
    assert ordered == sorted(inputs)
    print(f"手写 bitonic CPU 网络：{inputs} -> {ordered}; compares={count}")
    print("只检查正确性；未基准比较 cuBLAS/CUB，未实现跨 block scan 或 top-k 索引。")


if __name__ == "__main__":
    main()
```
<!-- CODE:exercises/02-gpu-kernels/15_matrix_scan.py END -->

<!-- OUTPUT:exercises/02-gpu-kernels/outputs/15_matrix_scan.txt START -->
```text
GPU=NVIDIA GeForce RTX 5090, torch=2.8.0a0+5228986c39.nv25.05, triton=3.3.0
SGEMM 1×1 @ 1×1 split=1: max_abs_error=1.147e-08; scratch=4B
SGEMM 1×1 @ 1×1 split=4: max_abs_error=1.147e-08; scratch=16B
SGEMM 137×133 @ 133×119 split=1: max_abs_error=1.751e-05; scratch=65212B
SGEMM 137×133 @ 133×119 split=4: max_abs_error=8.129e-06; scratch=260848B
SGEMM 64×65 @ 65×64 split=1: max_abs_error=8.052e-06; scratch=16384B
SGEMM 64×65 @ 65×64 split=4: max_abs_error=5.523e-06; scratch=65536B
transpose 137×119 -> 119×137: exact
cols=1: scan/稳定 compaction/top-1 values 通过
cols=7: scan/稳定 compaction/top-3 values 通过
cols=33: scan/稳定 compaction/top-3 values 通过
cols=255: scan/稳定 compaction/top-3 values 通过
手写 bitonic CPU 网络：[7, 1, 4, 1, 9, -2, 6, 0] -> [-2, 0, 1, 1, 4, 6, 7, 9]; compares=24
只检查正确性；未基准比较 cuBLAS/CUB，未实现跨 block scan 或 top-k 索引。
```
<!-- OUTPUT:exercises/02-gpu-kernels/outputs/15_matrix_scan.txt END -->

[^split-k]: [Split-K](../../glossary.md#split-k)。
[^scan]: [Scan（前缀扫描）](../../glossary.md#scan)。
[^compaction]: [Stream compaction（稳定压缩）](../../glossary.md#stream-compaction)。
[^bitonic]: [Bitonic sorting network](../../glossary.md#bitonic)。
