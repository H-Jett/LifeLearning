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
