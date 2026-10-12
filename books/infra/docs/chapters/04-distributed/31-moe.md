# 第 31 章 专家并行：token 去哪，结果怎么回来

> 目标：理解稀疏路由与专家分布，实际验证 dispatch/combine 的输出、梯度和容量策略。

## 31.1 参数多，不等于每个 token 都算全部专家

MoE[^moe] 的 router 为 token 选择专家，输出是选中专家结果的加权组合。
EP 将不同专家放在不同设备，token 因而需要送到拥有该专家的 rank；
它与将一个专家矩阵进一步拆分的 TP 责任不同。Switch 的 top-1 与一般 top-k 也不能混淆。[1][2]

本章定义三专家、top-2，**仅在选中的两个 logits 上 softmax**，得到和为 1 的 gate。
这与先对全部专家 softmax、取 top-k 后不重归一化的权重不同，不能用同一公式替换。
没有共享专家，专家只是 `tanh(x @ W_e)`，没有完整 Transformer 或 residual。

```text
selected = top2(router_logits)
gate = softmax(selected_logits)
output_t = sum_slot gate[t,slot] * expert[selected[t,slot]](x_t)
```

## 31.2 Dispatch 与 combine 是一个配对协议

```mermaid
flowchart LR
    T["token 与 top-k 路由"] --> P["按目标专家打包，保留 token/slot/gate"]
    P --> D["发送到专家所在 rank"] --> E["各专家批量计算"]
    E --> R["结果送回"] --> C["按原 token 加权累加"]
```

top-2 的一个 token 出现两条专家分配，combine 需要累加，而不是最后一个结果覆盖前一个。
真实 EP 常用 all-to-all 类 dispatcher；框架还可能提供其他路径，不能把所有 MoE 都等同于一个通信 API。[2]
本章以单进程分组与 `index_add` 模拟，token/slot 顺序明确保留。

粗略按全部分配计数，T 个 token、k 个专家、hidden D、每元素 b 字节，
dispatch 的激活载荷为 `T*k*D*b`；返回同宽输出再有相应载荷。
这是本章无压缩模型的逻辑张量字节，不是网络实发量：本地专家、去重、padding、metadata、反向都会改变账目。

## 31.3 负载均衡为什么影响整步耗时

路由数量不均衡时，最忙专家可能决定完成时间；总 FLOPs 不变也不能保证 step 时间不变。
应记录每专家实际分配数、保留数、丢弃数与各 rank 耗时，而不只看 router 平均概率。
Switch 用辅助损失鼓励负载均衡；当前框架也有其他选项，需核对具体路由目标与版本。[1][2]
本章没有训练 router，不能说明某种均衡方法提高质量或收敛。

## 31.4 容量限制是一项语义选择

本实验采用教学 top-k 容量 `C=ceil(T*k/E)`：T=8、k=2、E=3，C=6。
每专家按 token/slot 顺序保留前 C 条分配，超过的贡献置零，**丢弃后不重新归一化 gate**。
这是明确的实验策略，不是 Switch top-1 的原公式，也不是 Megatron 默认设置。
论文与框架文档共同表明容量、padding、丢弃会影响成本和训练行为。[1][2]

| 路由情况 | 原始分配数 | C=6 后保留 | 丢弃的专家分配 |
|---|---|---|---:|
| 随机 logits | 6 / 6 / 4 | 6 / 6 / 4 | 0 |
| 第三专家不被选中 | 8 / 8 / 0 | 6 / 6 / 0 | 4 |

“丢弃 4 条专家分配”不能直接写成“丢弃 4 个 token”：一个 token 可能失去一个或两个贡献。
无丢弃方案避免这类截断，但仍需要动态负载、内存、算子和通信调度，不自动保证均衡。

## 31.5 实验结果与梯度边界

CPU float64，以逐 token/slot 循环为真源，比较分专家执行和还原。
四种条件覆盖正常路由、空专家、有/无容量；输出以及输入、专家权重和 gate logits 梯度均对齐，
最大梯度差不超过 4.441e−16。容量截断策略两条实现也一致。
top-k 的离散索引没有普通连续导数；检查的是当前选中路径上的可微 gate 与专家计算。

没有实际 EP/all-to-all，没有训练 router，没有测吞吐、模型质量或稀疏模型的端到端收益。

## 31.6 思考题

1. top-2 combine 为什么需要累加，必须保留哪些路由信息？
2. 为什么总分配数相同仍可能出现不同 step 耗时？
3. 容量截断后的 gate 是否应该重新归一化？

> 📖 **参考答案**：[Q1](../../qa/31-moe-qa.md#q1) · [Q2](../../qa/31-moe-qa.md#q2) · [Q3](../../qa/31-moe-qa.md#q3)

[^moe]: [MoE / Expert Parallelism](../../glossary.md#moe-ep)。

## 31.7 一手资料

查阅日期：2026-10-12。

1. [Switch Transformers](https://arxiv.org/html/2101.03961v3)：top-1、容量与辅助负载损失。
2. [Megatron Core 0.17.0 MoE](https://docs.nvidia.com/megatron-core/developer-guide/0.17.0/user-guide/features/moe.html)：EP、dispatcher、容量和 drop policy。

## 31.8 附录：代码与真实输出

在本书目录运行 `python scripts/run_exercises.py 31`，只需 torch。

<!-- CODE:exercises/04-distributed/31_moe_dispatch.py START -->
```python
"""CPU 单进程 top-2 分组/还原，检查输出、梯度与显式容量策略。"""
import math
import torch


def routing(logits, capacity):
    scores, experts = logits.topk(2, dim=1)
    gates = scores.softmax(dim=1)  # 本实验：选中项重新归一化。
    keep = torch.ones_like(experts, dtype=torch.bool)
    if capacity is not None:
        for expert in range(logits.shape[1]):
            positions = (experts==expert).nonzero()
            overflow = positions[capacity:]
            keep[overflow[:, 0], overflow[:, 1]] = False
    return experts, gates, keep


def forward(x, weights, logits, capacity, grouped):
    experts, gates, keep = routing(logits, capacity)
    if not grouped:
        return torch.stack([sum((torch.tanh(x[t]@weights[experts[t,j]])*gates[t,j]
                                 if keep[t,j] else x[t]*0) for j in range(2)) for t in range(len(x))])
    output = x*0
    for expert in range(len(weights)):
        tokens, slots = ((experts==expert)&keep).nonzero(as_tuple=True)
        if len(tokens):
            values = torch.tanh(x[tokens]@weights[expert])*gates[tokens, slots, None]
            output = output.index_add(0, tokens, values)
    return output


def main():
    torch.manual_seed(31)
    inputs = torch.randn(8, 4, dtype=torch.float64)
    weights = torch.randn(3, 4, 4, dtype=torch.float64)
    normal = torch.randn(8, 3, dtype=torch.float64)
    collapsed = normal.clone(); collapsed[:, 2] = -30
    for name, logits in [('normal', normal), ('unused-expert', collapsed)]:
        for capacity in [None, math.ceil(8*2/3)]:
            a = [z.clone().requires_grad_(True) for z in (inputs, weights, logits)]
            b = [z.clone().requires_grad_(True) for z in (inputs, weights, logits)]
            truth = forward(*a, capacity, False)
            actual = forward(*b, capacity, True)
            torch.testing.assert_close(actual, truth, rtol=1e-12, atol=1e-12)
            truth.square().sum().backward(); actual.square().sum().backward()
            for left, right in zip(a, b):
                torch.testing.assert_close(left.grad, right.grad, rtol=1e-12, atol=1e-12)
            expert_ids, _, keep = routing(logits, capacity)
            counts = torch.bincount(expert_ids.flatten(), minlength=3).tolist()
            kept_counts = torch.bincount(expert_ids[keep], minlength=3).tolist()
            max_error = max((left.grad-right.grad).abs().max().item() for left, right in zip(a,b))
            print(f'{name}, capacity={capacity}: assigned={counts}, kept={kept_counts}, dropped_assignments={(~keep).sum().item()}, grad_error={max_error:.3e}')
    print('逐 token 真源与分专家 index_add：输出/输入梯度/专家梯度/选中 gate 梯度均对齐。')
    print('容量策略：每专家按 token/slot 顺序保留前 C 项，丢弃后不重归一化。')
    print('CPU float64 单进程；未训练 router、未运行 EP/all-to-all，不评价模型质量或性能。')


if __name__ == '__main__':
    main()
```
<!-- CODE:exercises/04-distributed/31_moe_dispatch.py END -->

<!-- OUTPUT:exercises/04-distributed/outputs/31_moe_dispatch.txt START -->
```text
normal, capacity=None: assigned=[6, 6, 4], kept=[6, 6, 4], dropped_assignments=0, grad_error=2.220e-16
normal, capacity=6: assigned=[6, 6, 4], kept=[6, 6, 4], dropped_assignments=0, grad_error=2.220e-16
unused-expert, capacity=None: assigned=[8, 8, 0], kept=[8, 8, 0], dropped_assignments=0, grad_error=4.441e-16
unused-expert, capacity=6: assigned=[8, 8, 0], kept=[6, 6, 0], dropped_assignments=4, grad_error=2.220e-16
逐 token 真源与分专家 index_add：输出/输入梯度/专家梯度/选中 gate 梯度均对齐。
容量策略：每专家按 token/slot 顺序保留前 C 项，丢弃后不重归一化。
CPU float64 单进程；未训练 router、未运行 EP/all-to-all，不评价模型质量或性能。
```
<!-- OUTPUT:exercises/04-distributed/outputs/31_moe_dispatch.txt END -->
