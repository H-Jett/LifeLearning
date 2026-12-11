"""单进程 CPU 自动微分：列切分第一层 + 行切分第二层的数学等价。

所有分片在同一进程，sum 是可微本地求和，不是实际 AllReduce。
"""
import torch


def leaf(value):
    return value.detach().clone().requires_grad_(True)


def main():
    torch.manual_seed(28)
    x = torch.randn(5, 4, dtype=torch.float64, requires_grad=True)
    a = torch.randn(4, 7, dtype=torch.float64, requires_grad=True)
    b = torch.randn(7, 3, dtype=torch.float64, requires_grad=True)
    ba = torch.randn(7, dtype=torch.float64, requires_grad=True)
    bb = torch.randn(3, dtype=torch.float64, requires_grad=True)
    target = torch.randn(5, 3, dtype=torch.float64)
    full = torch.nn.functional.gelu(x@a + ba)@b + bb
    full.sub(target).square().mean().backward()
    xs = leaf(x)
    aa = [leaf(z) for z in a.tensor_split(3, dim=1)]
    bs = [leaf(z) for z in b.tensor_split(3, dim=0)]
    bias_a = [leaf(z) for z in ba.tensor_split(3)]
    bias_b = leaf(bb)
    partials = [torch.nn.functional.gelu(xs@ai + bai)@bi for ai, bai, bi in zip(aa, bias_a, bs)]
    combined = sum(partials) + bias_b
    torch.testing.assert_close(combined, full, rtol=1e-12, atol=1e-12)
    combined.sub(target).square().mean().backward()
    comparisons = [
        (xs.grad, x.grad), (torch.cat([z.grad for z in aa], dim=1), a.grad),
        (torch.cat([z.grad for z in bs], dim=0), b.grad),
        (torch.cat([z.grad for z in bias_a]), ba.grad), (bias_b.grad, bb.grad),
    ]
    for actual, expected in comparisons:
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    grad_error = max((p-q).abs().max().item() for p, q in comparisons)
    wrong_bias = sum(p + bb for p in partials)
    torch.testing.assert_close(wrong_bias-combined, 2*bb.expand_as(combined), rtol=1e-12, atol=1e-12)
    # 非线性不能随意移到求和前；这里只检验一个明确反例。
    u, v = torch.tensor([-1.0]), torch.tensor([2.0])
    assert not torch.equal(torch.relu(u+v), torch.relu(u)+torch.relu(v))
    print('CPU float64; mathematical shards=3; hidden sizes=[3, 2, 2]')
    print(f'forward max_abs_error={(combined-full).abs().max().item():.3e}; gradients max_abs_error={grad_error:.3e}')
    print('input, both weights and both biases: gradients match; repeated output bias negative case detected')
    print('ReLU(sum(partials)) != sum(ReLU(partials)): negative example passed')
    print('不是多进程 TP/NVLink 测试；没有通信、吞吐或显存扩展性测量。')


if __name__ == '__main__':
    main()
