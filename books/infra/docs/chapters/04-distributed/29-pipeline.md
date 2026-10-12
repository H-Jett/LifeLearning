# 第 29 章 流水线并行：层段、micro-batch 与更新边界

> 目标：用两个进程实际传递激活与梯度，区分调度的气泡模型和训练的数学等价。

## 29.1 为什么只把层放到不同设备还不够

流水线并行[^pp] 沿执行路径分层段，相邻阶段传递边界张量。
单个 batch 顺次走全部阶段，大多数设备会等待；拆成 micro-batch 才能让不同阶段处理不同批次。[1][2]
分层应结合实测耗时、激活和通信，而不只均分层数。embedding 和输出层也可能很重。

```mermaid
sequenceDiagram
    participant A as stage0
    participant B as stage1
    A->>B: micro0 激活
    A->>B: micro1 激活
    A->>B: micro2 激活
    B->>A: micro2 边界梯度
    B->>A: micro1 边界梯度
    B->>A: micro0 边界梯度
    Note over A,B: 全部梯度积累后各更新一次
```

图是本章手写 fill-drain 的通信顺序，不是 GPU 时间线。

## 29.2 Fill-drain 与 1F1B

fill-drain 先完成全部前向，再执行反向。1F1B 在稳定阶段交替安排前向与反向；
interleaving 还可使一个 rank 持有多个虚拟阶段。PyTorch 2.8 提供这些不同 schedule。[2]
调度改变激活活跃期、通信次数和空闲时段，不能只靠 schedule 名称预测收益。

若 p 个阶段完全均衡，每阶段每 micro-batch 的前向耗时 f、反向 b，
忽略通信与启动，fill-drain 耗时可模型化为 `(m+p-1)*(f+b)`。
每设备有用计算为 `m*(f+b)`，因而利用比例 `m/(m+p-1)`，气泡比例为其补数。
这是本章推导的理想模型，与 GPipe 对均衡情况下气泡的分析方向一致。[1]

| 理想 p=4 | m=1 | m=4 | m=16 |
|---|---:|---:|---:|
| 有用时间比例（模型值） | 0.25 | 0.5714 | 0.8421 |

m 增大虽摊薄填充/排空，却可能降低单个 micro-batch 的算子效率，增加启动开销。
阶段不均衡、传输慢、重计算都使这个模型偏离实际；此表不能当吞吐实测。

## 29.3 一次 optimizer step 的目标

GPipe 的同步训练在一个 batch 内保持参数版本，积累梯度后更新一次。[1]
不能每个 micro-batch 都 step，却声称等价于同一个大 batch。
本章按 `局部平方误差.sum()/全局目标元素数` 累加，保证 2/2/3 的不等大小 micro-batch 正确归一化。
逐个 mean 再除 micro-batch 个数会把最后一个较大的批次赋予错误权重。

BatchNorm 的批统计、dropout 的随机序列、跨样本操作也可能使拆 batch 改变行为。
本章只用 Linear/Tanh、无跨样本依赖的模型，因此不声称对所有模型无条件等价。

## 29.4 通信边界与框架接口

发送张量不会自动把远端 autograd 图连接起来。
本章 stage1 将收到的激活作为叶子，反向得到边界梯度，发回 stage0，再调用 `activation.backward(gradient)`。
真实实现还要协调形状、dtype、tag/顺序与错误处理。
PyTorch 2.8 `PipelineStage` 的缓冲需要预期形状与 dtype；它的形状约束不能从本章手写动态接收推断。[2]

## 29.5 真机结果

两个独立 CPU/Gloo 进程，经 loopback TCP 用阻塞 send/recv 传递。
两层模型 `[7,3]→[7,5]→[7,2]`，float64，三个 micro-batch 为 2/2/3。
与完整模型全局 mean MSE 比较：stage0 最大梯度差 2.776e−17，stage1 为 6.939e−17；
两段的一步 SGD 更新均对齐。每个 worker 中的完整模型仅作为独立检查真源。

此实验是训练功能验证。没有运行框架 schedule、1F1B、GPU 或多机，
没有测流水线加速、激活峰值，也没有复现 GPipe 的重计算优化。

## 29.6 思考题

1. 为什么均分层数不一定均衡流水线？
2. micro-batch 大小 2/2/3 时怎样保证全局 mean loss？
3. 在进程边界传递激活后，反向还需传什么？

> 📖 **参考答案**：[Q1](../../qa/29-pipeline-qa.md#q1) · [Q2](../../qa/29-pipeline-qa.md#q2) · [Q3](../../qa/29-pipeline-qa.md#q3)

[^pp]: [Pipeline Parallelism](../../glossary.md#pipeline-parallel)。

## 29.7 一手资料

查阅日期：2026-10-12。

1. [GPipe 论文](https://arxiv.org/html/1811.06965v5)：同步更新、micro-batch、均衡与气泡假设。
2. [PyTorch 2.8 Pipeline Parallelism](https://docs.pytorch.org/docs/2.8/distributed.pipelining.html)：阶段边界、schedule、形状和梯度缩放约定。

## 29.8 附录：代码与真实输出

在本书目录运行 `python scripts/run_exercises.py 29`，使用两个 CPU 进程，日志顺序可能变化。

<!-- CODE:exercises/04-distributed/29_pipeline.py START -->
```python
"""两个 CPU/Gloo 进程，手动 fill-drain 传激活与梯度；不测吞吐。"""
from datetime import timedelta
import socket
import subprocess
import sys
import torch
import torch.distributed as dist


def worker(rank, port):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=f'tcp://127.0.0.1:{port}',
                            rank=rank, world_size=2, timeout=timedelta(seconds=30))
    torch.manual_seed(29)
    x = torch.randn(7, 3, dtype=torch.float64)
    target = torch.randn(7, 2, dtype=torch.float64)
    reference = torch.nn.Sequential(torch.nn.Linear(3, 5), torch.nn.Tanh(), torch.nn.Linear(5, 2)).double()
    full_loss = (reference(x)-target).square().mean()
    full_loss.backward()
    source = reference[0] if rank == 0 else reference[2]
    stage = torch.nn.Linear(3, 5).double() if rank == 0 else torch.nn.Linear(5, 2).double()
    stage.load_state_dict(source.state_dict())
    boundaries = [(0, 2), (2, 4), (4, 7)]
    retained = []
    for begin, end in boundaries:
        if rank == 0:
            activation = torch.tanh(stage(x[begin:end]))
            dist.send(activation.detach().contiguous(), dst=1)
            retained.append(activation)
        else:
            activation = torch.empty(end-begin, 5, dtype=torch.float64)
            dist.recv(activation, src=0)
            activation.requires_grad_(True)
            # sum / 全局元素数：处理最后一个不等大的 micro-batch。
            loss = (stage(activation)-target[begin:end]).square().sum()/target.numel()
            retained.append((activation, loss))
    for saved in reversed(retained):
        if rank == 1:
            activation, loss = saved
            loss.backward()
            dist.send(activation.grad.contiguous(), dst=0)
        else:
            gradient = torch.empty_like(saved)
            dist.recv(gradient, src=1)
            saved.backward(gradient)
    error = max((p.grad-q.grad).abs().max().item() for p, q in zip(stage.parameters(), source.parameters()))
    for p, q in zip(stage.parameters(), source.parameters()):
        torch.testing.assert_close(p.grad, q.grad, rtol=1e-12, atol=1e-12)
    torch.optim.SGD(stage.parameters(), lr=0.01).step()
    torch.optim.SGD(source.parameters(), lr=0.01).step()
    for p, q in zip(stage.parameters(), source.parameters()):
        torch.testing.assert_close(p, q, rtol=1e-12, atol=1e-12)
    print(f'rank={rank}: gradient max_abs_error={error:.3e}; one SGD step matches full model', flush=True)
    dist.destroy_process_group()


def main():
    if len(sys.argv)>1 and sys.argv[1]=='--worker':
        worker(int(sys.argv[2]), int(sys.argv[3])); return
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0)); port = probe.getsockname()[1]
    print('CPU/Gloo 2 stages, float64, micro-batch sizes=[2, 2, 3], fill-drain', flush=True)
    children = [subprocess.Popen([sys.executable, __file__, '--worker', str(rank), str(port)]) for rank in range(2)]
    statuses = [child.wait() for child in children]
    if statuses != [0, 0]:
        raise RuntimeError(f'worker exit={statuses}')
    for m in (1, 4, 16):
        print(f'ideal model only: stages=4, microbatches={m}, useful_fraction={m/(m+3):.4f}')
    print('真实进程功能对照；未运行框架 PP 调度器、1F1B、GPU 或吞吐测试。')


if __name__ == '__main__':
    main()
```
<!-- CODE:exercises/04-distributed/29_pipeline.py END -->

<!-- OUTPUT:exercises/04-distributed/outputs/29_pipeline.txt START -->
```text
CPU/Gloo 2 stages, float64, micro-batch sizes=[2, 2, 3], fill-drain
[Gloo] Rank 1 is connected to 1 peer ranks. Expected number of connected peer ranks is : 1
[Gloo] Rank 0 is connected to 1 peer ranks. Expected number of connected peer ranks is : 1
rank=0: gradient max_abs_error=2.776e-17; one SGD step matches full model
rank=1: gradient max_abs_error=6.939e-17; one SGD step matches full model
ideal model only: stages=4, microbatches=1, useful_fraction=0.2500
ideal model only: stages=4, microbatches=4, useful_fraction=0.5714
ideal model only: stages=4, microbatches=16, useful_fraction=0.8421
真实进程功能对照；未运行框架 PP 调度器、1F1B、GPU 或吞吐测试。
```
<!-- OUTPUT:exercises/04-distributed/outputs/29_pipeline.txt END -->
