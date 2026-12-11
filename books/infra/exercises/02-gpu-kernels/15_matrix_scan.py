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
