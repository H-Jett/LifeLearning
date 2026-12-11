# 第 30 章 序列并行、上下文并行与并行组

> 目标：分清 token 局部算子和跨 token attention，验证 KV 分块后的全局 softmax。

## 30.1 两个名字不是通用同义词

本章采用 Megatron 的术语：SP[^spcp] 在 TP 组内让部分原本复制的激活沿序列分片，
常见对象是 token 局部的 LayerNorm/Dropout；CP 则将输入及更多层的激活沿序列分片。[1][2][3]
其他论文的“sequence parallel”可能指不同方案，阅读时先看它具体分了哪个轴、哪些算子。

LayerNorm 若沿完整 hidden 维归一化，每个 token 的结果独立，可以沿 token 轴分开算再拼回。
把 hidden 维也切掉时，局部均值/方差通常不等于完整统计，需另一套归约。
Dropout 还需要正确随机性约定；本章没有用 LayerNorm 的结论替它验证随机序列。

## 30.2 CP 不能把 attention 直接拆成孤岛

一个 query 需要访问可见 key/value。将 KV 沿序列切片后，仅对本地 key 做 softmax，
会改变归一化分母。真实 CP 要交换所需信息；Megatron 文档描述 KV 通信及对应反向。[3]
因果 mask 则必须保留**全局位置**，不能让每段都从位置零重新编号。

```mermaid
flowchart LR
    Q["query"] --> S0["KV chunk0：局部统计"] --> M["合并统计并全局归一化"]
    Q --> S1["KV chunk1：局部统计"] --> M
    Q --> S2["KV chunk2：局部统计"] --> M
    M --> O["同一 attention 输出"]
```

这是单进程前向数学模型，没有规定网络传输协议或复现高效 CP kernel。

## 30.3 用稳定统计合并 attention

对一个 query，块内分数 s_j、value v_j，记录三个量：

```text
m = max_j(s_j)
l = sum_j exp(s_j - m)
u = sum_j exp(s_j - m) * v_j
```

合并两个块，M=max(m0,m1)，a=exp(m0−M)、b=exp(m1−M)，
得到 `L=a*l0+b*l1`、`U=a*u0+b*u1`，最终 `output=U/L`。
推导来自把所有指数转换到同一个参考最大值，与第 17 章 online softmax 一致。
只有局部 `u/l`，再取等权均值，会丢掉各块的全局概率质量。

因果条件下一个块可能全部不可见。它应贡献 l=0、u=0，不能求 `-inf - (-inf)`。
代码用安全参考值避免 NaN；它假设每个 query 最终至少有一个可见 key。
若整个行都被 mask，应另行规定输出/报错，而不是默默除零。

## 30.4 3D 并行与 CP 的组边界

DP×PP×TP 是常见三维组合；引入独立 CP 维后，本章示例拓扑为 DP×PP×TP×CP。[3][4]
每个维度固定其他坐标、只改变本维坐标，构成对应逻辑组。
这个教学 rank 编号不是框架默认布局。

本章四维各为 2，共 16 个逻辑 rank。经过 rank0 的组为：

| 组 | 示例 ranks | 责任 |
|---|---|---|
| DP | 0 / 8 | 不同数据副本的训练状态同步 |
| PP | 0 / 4 | 相邻层段边界 |
| TP | 0 / 2 | 算子/特征切分 |
| CP | 0 / 1 | 同一序列的上下文切分 |

每副本每 micro-batch 有 2 条完整逻辑序列、积累 4 次时，全局为 `2*4*DP2=16` 条。
CP 切同一序列，不能再乘 CP 当独立样本。序列数、有效 token 数和 loss 分母仍需分别记账。
SP 常利用已有 TP 组，也不能机械再乘一个“SP 设备数”。

## 30.5 实验结果

CPU float64，11 个 token、hidden8，KV 分块4/4/3。
与完整 softmax attention 比较，双向最大差 8.882e−16、因果最大差 2.550e−16；
两种合并括号顺序都通过。局部 softmax 输出等权平均的反例被检测。
token 分片 LayerNorm 前向严格一致，逻辑组与 batch 计算也检查通过。
没有真实 SP/CP 网络、反向、KV 轮转或性能测试，不能推断长上下文显存/吞吐改善幅度。

## 30.6 思考题

1. 为什么完整 hidden 的 LayerNorm 可沿 token 分片，attention 却不能仅做本地归一化？
2. 合并 attention 为什么需要 m、l、u，局部输出等权平均错在哪里？
3. 为什么全局 batch 不能乘 CP？

> 📖 **参考答案**：[Q1](../../qa/30-sequence-context-qa.md#q1) · [Q2](../../qa/30-sequence-context-qa.md#q2) · [Q3](../../qa/30-sequence-context-qa.md#q3)

[^spcp]: [SP / CP](../../glossary.md#sequence-context-parallel)。

## 30.7 一手资料

查阅日期：2026-10-12。

1. [Reducing Activation Recomputation](https://arxiv.org/html/2205.05198v1)：Megatron 的序列分片。
2. [PyTorch 2.8 SequenceParallel](https://docs.pytorch.org/docs/2.8/distributed.tensor.parallel.html)：支持模块与序列布局，交叉核对 SP 范围。
3. [Megatron Core 0.17.0 CP](https://docs.nvidia.com/megatron-core/developer-guide/0.17.0/user-guide/features/context_parallel.html)：SP/CP 差异、KV 与并行维度。
4. [Megatron 多维并行论文](https://arxiv.org/abs/2104.04473)：TP、PP、DP 的组合。

## 30.8 附录：代码与真实输出

在本书目录运行 `python scripts/run_exercises.py 30`，只需 torch。

<!-- CODE:exercises/04-distributed/30_context_parallel.py START -->
```python
"""单进程 CPU：token 局部归一化、KV 分块 attention 与逻辑 rank 分组。

没有实际 CP/SP 网络通信；attention 仅前向数学验证。
"""
from itertools import product
import torch


def stats(scores, values):
    maximum = scores.max(dim=-1).values
    safe = torch.where(torch.isfinite(maximum), maximum, 0.0)
    weights = torch.exp(scores-safe[:, None])
    return maximum, weights.sum(-1), weights@values


def merge(left, right):
    m0, l0, u0 = left
    m1, l1, u1 = right
    maximum = torch.maximum(m0, m1)
    safe = torch.where(torch.isfinite(maximum), maximum, 0.0)
    a, b = torch.exp(m0-safe), torch.exp(m1-safe)
    return maximum, a*l0+b*l1, a[:, None]*u0+b[:, None]*u1


def main():
    torch.manual_seed(30)
    n, d = 11, 8
    q, k, v = [torch.randn(n, d, dtype=torch.float64) for _ in range(3)]
    scores = q@k.T / d**0.5
    for causal in (False, True):
        masked = scores.clone()
        if causal:
            masked.masked_fill_(torch.arange(n)[None, :]>torch.arange(n)[:, None], -torch.inf)
        truth = masked.softmax(-1)@v
        states = [stats(s, vv) for s, vv in zip(masked.tensor_split(3, dim=1), v.tensor_split(3))]
        merged = merge(merge(states[0], states[1]), states[2])
        actual = merged[2]/merged[1][:, None]
        reverse = merge(states[0], merge(states[1], states[2]))
        torch.testing.assert_close(actual, truth, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(reverse[2]/reverse[1][:, None], truth, rtol=1e-12, atol=1e-12)
        naive = sum(s.softmax(-1).nan_to_num()@vv for s, vv in zip(masked.tensor_split(3, dim=1), v.tensor_split(3)))/3
        assert (naive-truth).abs().max()>0.01
        print(f'causal={causal}: stable merge max_abs_error={(actual-truth).abs().max().item():.3e}; naive mean fails')
    whole_norm = torch.nn.functional.layer_norm(q, (d,))
    token_local_norm = torch.cat([torch.nn.functional.layer_norm(z, (d,)) for z in q.tensor_split(3)])
    torch.testing.assert_close(token_local_norm, whole_norm, rtol=0, atol=0)
    print('token-local LayerNorm forward matches exactly; hidden dimension remains complete')
    # 教学映射：(DP, PP, TP, CP) 各为 2，CP 不是独立的数据副本。
    coordinates = list(product(range(2), repeat=4))
    for axis, name in enumerate(('DP', 'PP', 'TP', 'CP')):
        group = [rank for rank, coord in enumerate(coordinates) if all(coord[j]==0 for j in range(4) if j!=axis)]
        assert len(group)==2
        print(f'{name} group through rank0={group}')
    print('logical world=16; batch=2 sequences * 4 microbatches * DP2 = 16 sequences, not 32')
    print('CPU float64 单进程模型；无真实 CP/SP 通信、反向或性能测试。')


if __name__ == '__main__':
    main()
```
<!-- CODE:exercises/04-distributed/30_context_parallel.py END -->

<!-- OUTPUT:exercises/04-distributed/outputs/30_context_parallel.txt START -->
```text
causal=False: stable merge max_abs_error=8.882e-16; naive mean fails
causal=True: stable merge max_abs_error=2.550e-16; naive mean fails
token-local LayerNorm forward matches exactly; hidden dimension remains complete
DP group through rank0=[0, 8]
PP group through rank0=[0, 4]
TP group through rank0=[0, 2]
CP group through rank0=[0, 1]
logical world=16; batch=2 sequences * 4 microbatches * DP2 = 16 sequences, not 32
CPU float64 单进程模型；无真实 CP/SP 通信、反向或性能测试。
```
<!-- OUTPUT:exercises/04-distributed/outputs/30_context_parallel.txt END -->
