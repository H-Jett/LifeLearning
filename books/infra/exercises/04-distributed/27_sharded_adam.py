"""第 27 章：CPU 上验证分片 Adam 的更新等价性与静态字节预算。

单进程持有所有逻辑 rank；cat/切片不是实际网络 collective，也不是 FSDP。
"""
import torch


def main():
    torch.manual_seed(27)
    world, count = 3, 11
    initial = torch.randn(count, dtype=torch.float64)
    reference = torch.nn.Parameter(initial.clone())
    optimizer = torch.optim.Adam([reference], lr=0.03, betas=(0.9, 0.99), eps=1e-8)
    parameters = [chunk.clone() for chunk in initial.tensor_split(world)]
    moments = [torch.zeros_like(chunk) for chunk in parameters]
    variances = [torch.zeros_like(chunk) for chunk in parameters]
    maximum_error = 0.0
    for step in range(1, 6):
        local_gradients = torch.randn(world, count, dtype=torch.float64)
        global_gradient = local_gradients.mean(dim=0)
        # 模拟 reduce-scatter 的数学结果，局部数据量相同且目标是 rank 均值。
        gradient_shards = global_gradient.tensor_split(world)
        reference.grad = global_gradient.clone()
        optimizer.step()
        for parameter, moment, variance, gradient in zip(parameters, moments, variances, gradient_shards):
            moment.mul_(0.9).add_(gradient, alpha=0.1)
            variance.mul_(0.99).addcmul_(gradient, gradient, value=0.01)
            corrected_m = moment / (1 - 0.9**step)
            corrected_v = variance / (1 - 0.99**step)
            parameter.addcdiv_(corrected_m, corrected_v.sqrt() + 1e-8, value=-0.03)
        gathered = torch.cat(parameters)
        torch.testing.assert_close(gathered, reference, rtol=1e-12, atol=1e-12)
        state = optimizer.state[reference]
        torch.testing.assert_close(torch.cat(moments), state['exp_avg'], rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(torch.cat(variances), state['exp_avg_sq'], rtol=1e-12, atol=1e-12)
        maximum_error = max(maximum_error, (gathered-reference).abs().max().item())
    print(f"CPU float64; logical ranks={world}; shard sizes={[p.numel() for p in parameters]}")
    print(f"5 Adam steps: parameters and both moments match torch.optim.Adam; max_abs_error={maximum_error:.3e}")
    # 教学预算：参数/梯度各 2 B，FP32 master + 两个 FP32 moment 共 12 B。
    p, w, bp, bg, bo = 1_000_000, 4, 2, 2, 12
    budgets = {
        'replicated': p*(bp+bg+bo),
        'stage1': p*(bp+bg+bo/w),
        'stage2': p*(bp+(bg+bo)/w),
        'stage3': p*(bp+bg+bo)/w,
    }
    for name, byte_count in budgets.items():
        print(f"assumed P={p}, W={w}, {name}: persistent_model_state_bytes_per_rank={int(byte_count)}")
    print("预算不包含激活、临时全参数、通信缓冲、allocator、padding；不是峰值实测。")
    print("单进程 CPU 数学模型，不是 DeepSpeed/FSDP 或网络吞吐测试。")


if __name__ == '__main__':
    main()
