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
