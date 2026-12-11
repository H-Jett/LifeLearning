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
