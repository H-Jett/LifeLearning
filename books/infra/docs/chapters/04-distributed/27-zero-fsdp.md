# 第 27 章 ZeRO 与 FSDP：分片状态，按需还原

> 目标：区分持久状态与瞬时工作集，验证分片如何保持优化器更新的数学目标。

## 27.1 DDP 的冗余在哪里

DDP 的每个 rank 有完整参数、梯度和优化器状态。Adam 的两个 moment 也是逐参数状态。
ZeRO[^zero] 沿数据并行组分片这些对象，三阶段逐步增加分片范围。[1][2]
分片不会让单个矩阵乘凭空变小；需要完整权重计算时，系统仍要按执行计划还原它。

| 策略 | 参数持久存储 | 梯度持久存储 | 优化器状态 |
|---|---|---|---|
| 副本数据并行 | 全量 | 全量 | 全量 |
| ZeRO-1 | 全量 | 全量 | 分片 |
| ZeRO-2 | 全量 | 分片 | 分片 |
| ZeRO-3 | 分片 | 分片 | 分片 |

表格说明状态归属，不等于每个时刻的分配细节。梯度积累与通信缓冲会改变瞬时占用。

## 27.2 一步更新如何成立

各 rank 对不同数据求局部梯度，再归约到参数负责者。
Adam 的更新是逐元素的，负责者只需相应梯度、参数、moment 和一致的 step、超参数。
更新后，其他 rank 计算这些参数时再获取新值。第 26 章关于 loss 分母的要求仍适用。

```mermaid
flowchart LR
    S["参数分片"] --> G["计算前还原当前参数组"]
    G --> F["前向 / 反向"] --> R["梯度归约并分片"]
    R --> O["负责者更新参数与 moment"] --> S
```

图示是一般全分片路径，各实现的通信时间线不必相同。
实验用单进程切片模拟归约后的结果，与完整 `torch.optim.Adam` 比较五步；没有真实 collective。

## 27.3 FSDP 是实现，ZeRO 是分片思路

PyTorch 2.8 FSDP2 的 `fully_shard` 用逐参数 DTensor 分片，hooks 组织参数 all-gather 和梯度 reduce-scatter。[3]
前向后 reshard 会释放完整参数，反向需再还原；保留则可能减少通信，但扩大工作集。
FSDP1 的 flat-parameter 表示与 FSDP2 不同，不能混用配置经验。

从子模块到根应用 `fully_shard` 可划定通信组；优化器应在分片之后创建。[3]
组过大，瞬时全参数可能很大；过小，通信启动次数增多。
预取提供重叠机会，也可能让多个参数组同时活跃。实际选择需测峰值显存与时间线。

## 27.4 显存公式里的假设

P 个参数，W 个 rank，每参数权重、梯度、优化器字节为 bp、bg、bo，均匀分片且不含 padding：

```text
replicated = P * (bp + bg + bo)
stage1     = P * (bp + bg + bo/W)
stage2     = P * (bp + (bg + bo)/W)
stage3     = P * (bp + bg + bo)/W
```

这是持久模型状态预算的推导。实验假设低精度权重和梯度各 2 B，
FP32 master 和两个 FP32 moment 共 12 B；并非所有混合精度 Adam 都这样存储。
P=1,000,000、W=4 时得到 16 / 7 / 5.5 / 4 MB（十进制）。
**峰值还要加激活、临时完整参数、通信缓冲、allocator、padding 与其他工作区**。
不能用 4 MB 宣称模型必然能放下。CPU offload 还有主机内存、传输与同步成本。

## 27.5 实验结果与边界

CPU float64，11 个参数分为 4/4/3；五步后最大参数误差 2.220e−16，两个 moment 也对齐。
检查覆盖不整除分片和连续多步状态。预算是计算值，未测 GPU 峰值，
没有运行 DeepSpeed/FSDP，也不能推断网络开销或吞吐收益。

## 27.6 思考题

1. 为什么 Adam 的 moment 可分片，哪些状态仍必须一致？
2. 为什么 ZeRO-3 的持久状态公式不能直接判断 OOM？
3. 前向后保留完整参数与立即 reshard 有什么取舍？

> 📖 **参考答案**：[Q1](../../qa/27-zero-fsdp-qa.md#q1) · [Q2](../../qa/27-zero-fsdp-qa.md#q2) · [Q3](../../qa/27-zero-fsdp-qa.md#q3)

[^zero]: [ZeRO / FSDP](../../glossary.md#zero-fsdp)。

## 27.7 一手资料

查阅日期：2026-10-12。

1. [ZeRO 论文](https://arxiv.org/abs/1910.02054)：状态冗余与分片设计。
2. [DeepSpeed ZeRO 教程](https://www.deepspeed.ai/tutorials/zero/)：三阶段范围，与论文交叉核对。
3. [PyTorch 2.8 FSDP2](https://docs.pytorch.org/docs/2.8/distributed.fsdp.fully_shard.html)：DTensor、hooks、通信分组与生命周期。

## 27.8 附录：代码与真实输出

在本书目录运行 `python scripts/run_exercises.py 27`，只需 torch。

<!-- CODE:exercises/04-distributed/27_sharded_adam.py START -->
```python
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
```
<!-- CODE:exercises/04-distributed/27_sharded_adam.py END -->

<!-- OUTPUT:exercises/04-distributed/outputs/27_sharded_adam.txt START -->
```text
CPU float64; logical ranks=3; shard sizes=[4, 4, 3]
5 Adam steps: parameters and both moments match torch.optim.Adam; max_abs_error=2.220e-16
assumed P=1000000, W=4, replicated: persistent_model_state_bytes_per_rank=16000000
assumed P=1000000, W=4, stage1: persistent_model_state_bytes_per_rank=7000000
assumed P=1000000, W=4, stage2: persistent_model_state_bytes_per_rank=5500000
assumed P=1000000, W=4, stage3: persistent_model_state_bytes_per_rank=4000000
预算不包含激活、临时全参数、通信缓冲、allocator、padding；不是峰值实测。
单进程 CPU 数学模型，不是 DeepSpeed/FSDP 或网络吞吐测试。
```
<!-- OUTPUT:exercises/04-distributed/outputs/27_sharded_adam.txt END -->
