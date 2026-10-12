# 第 28 章 张量并行：先画维度，再安排通信

> 目标：推导两层 MLP 的列/行切分，检查前向、反向与 bias，理解为何不能任意移动非线性。

## 28.1 TP 分的是层内计算

张量并行[^tp] 将一个算子的张量及计算划分给多设备；DDP 分数据副本，PP 则分执行层段。
Megatron 的两层 MLP 配对切分思路可与 PyTorch 的 Colwise/Rowwise 布局交叉理解。[1][2]
本章使用右乘记号 `X @ A`；`nn.Linear` 的实际权重存成 `[out, in]`，因此**不要照搬切分维号**。

## 28.2 列切第一层，行切第二层

设 X 为 `[B,D]`、A 为 `[D,H]`、Bmat 为 `[H,O]`，逐元素激活 f：

```text
Y = f(X @ A + bias_A) @ Bmat + bias_B
A = [A0 A1 ...]                 # 按输出 H 列切分
Bmat = stack_rows(B0 B1 ...)    # 按输入 H 行切分
Zi = f(X @ Ai + bias_Ai)
Y = sum_i(Zi @ Bi) + bias_B
```

每个 Zi 可独立计算激活，直接作为第二层的局部输入，不必先拼回完整 H。
第二层产生同形状的**部分和**，需要求和还原输出，而不是拼接。
这个布局推导与论文第 3 节和框架两类布局一致。[1][2]

```mermaid
flowchart LR
    X["复制 X"] --> A0["X A0 → GELU → B0"] --> S["求和部分输出"]
    X --> A1["X A1 → GELU → B1"] --> S
    S --> Y["加一次输出 bias"]
```

## 28.3 两个常见错误

若把第一层拆成输入部分和，必须先求和再做激活：通常 `f(u+v) != f(u)+f(v)`。
实验用 ReLU(-1+2)=1，而 ReLU(-1)+ReLU(2)=2，作为明确反例。

第二层的输出 bias 只需加一次。W 个部分和各自加完整 bias 再求和，额外产生 `(W-1)*bias`。
第一层 bias 则沿 H 随输出切片，两种 bias 责任不同。

## 28.4 反向也需要布局语义

输入 X 被各逻辑分片使用，来自这些路径的输入梯度必须相加。
权重分片各自得到对应权重梯度；下游完整输出梯度怎样分配，取决于前向输出布局。
本章本地 autograd 自动完成路径求和。真实系统需通信及其正确的自动微分语义；
不能把本地 `sum` 替换为任意原地通信调用就假设反向正确。

TP 降低单设备权重与部分计算规模，但通信会贯穿层执行。
工程上应将频繁通信的组映射到带宽和延迟合适的互联；并非 TP 必须使用 NVLink，
也不能假设当前机器有 NVLink。硬件拓扑放到第 33 章实际核查。

## 28.5 实验：不整除分片与梯度对照

CPU float64，两层 MLP `[5,4]→[5,7]→[5,3]`，H 分成 3/2/2。
与完整 MLP 同输入、权重、bias、目标和 mean MSE。
前向最大差 4.441e−16；输入、两个权重、两个 bias 的梯度最大差 2.665e−15。
重复 bias 及非线性移动的反例均被检测。

这是单进程数学验证，没有执行 PyTorch TP API、collective 或多 GPU，
也没有测吞吐、显存扩展性、attention 头切分或 vocabulary parallel。
真实方案还需处理参数整除/padding、dropout 随机性、布局转换与检查点。

## 28.6 思考题

1. 两层 MLP 为什么采用列切分后接行切分？
2. 第二层输出为什么求和，为什么输出 bias 只能加一次？
3. 前向对齐是否足够证明真实 TP 实现正确？

> 📖 **参考答案**：[Q1](../../qa/28-tensor-parallel-qa.md#q1) · [Q2](../../qa/28-tensor-parallel-qa.md#q2) · [Q3](../../qa/28-tensor-parallel-qa.md#q3)

[^tp]: [Tensor Parallelism](../../glossary.md#tensor-parallel)。

## 28.7 一手资料

查阅日期：2026-10-12。框架接口固定到 PyTorch 2.8。

1. [Megatron-LM 论文第 3 节](https://arxiv.org/html/1909.08053v4)：MLP 的配对切分与通信位置。
2. [PyTorch Tensor Parallelism](https://docs.pytorch.org/docs/2.8/distributed.tensor.parallel.html)：Colwise/Rowwise 与输入输出布局。

## 28.8 附录：代码与真实输出

在本书目录运行 `python scripts/run_exercises.py 28`，只需 torch。

<!-- CODE:exercises/04-distributed/28_tensor_parallel.py START -->
```python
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
```
<!-- CODE:exercises/04-distributed/28_tensor_parallel.py END -->

<!-- OUTPUT:exercises/04-distributed/outputs/28_tensor_parallel.txt START -->
```text
CPU float64; mathematical shards=3; hidden sizes=[3, 2, 2]
forward max_abs_error=4.441e-16; gradients max_abs_error=2.665e-15
input, both weights and both biases: gradients match; repeated output bias negative case detected
ReLU(sum(partials)) != sum(ReLU(partials)): negative example passed
不是多进程 TP/NVLink 测试；没有通信、吞吐或显存扩展性测量。
```
<!-- OUTPUT:exercises/04-distributed/outputs/28_tensor_parallel.txt END -->
