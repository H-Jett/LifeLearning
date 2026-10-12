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
