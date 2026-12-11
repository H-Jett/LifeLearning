# 第 26 章 数据并行：同步梯度之前先同步目标

> 目标：理解每个 rank 的模型副本、数据分片与梯度同步，实际用两个 Gloo 进程验证一次训练步。

## 26.1 数据并行怎么分工

每个 rank 保留模型副本，用不同数据计算局部梯度；同步梯度后，以一致的优化器规则更新参数。
DDP[^ddp] 不自动把输入切给各进程，数据分配由调用者负责。[1][2]
传统 `nn.DataParallel` 与多进程 DDP 的执行组织不同，不能将二者视为同一种包装。

```mermaid
flowchart LR
    B["全局 batch"] --> X0["rank0：局部数据 / 模型"]
    B --> X1["rank1：局部数据 / 模型"]
    X0 --> G0["局部梯度"] --> A["梯度同步"]
    X1 --> G1["局部梯度"] --> A
    A --> U["各 rank 同样的优化器更新"]
```

多 GPU 常用每进程一个设备与 NCCL；本章只用 CPU/Gloo 实际验证数学，不测 GPU 性能。[1][3]

## 26.2 平均梯度对应哪个平均 loss

W 个 rank、rank i 有 n_i 个样本，局部 loss 为样本均值 L_i，局部梯度为 g_i。
本章使用的默认 DDP 同步对应 rank 梯度平均：[1]

```text
g_DDP = (1/W) * sum_i(g_i)
g_global = sum_i(n_i*g_i) / sum_i(n_i)
```

各 rank 样本数相同，二者一致；否则未必一致。
若希望优化全体样本的均值，可将每个局部 mean loss 乘 `W*n_i/N_total`，再由 DDP 平均。
这是本章目标与默认同步下的推导，通信 hook 或其他 reduction 约定改变时需重新计算。

LLM 场景若按有效 token 求均值，权重应该对应有效 token 数，而不是直接使用序列条数。
梯度积累、padding mask、不同 micro-batch 大小也都涉及分母，不能只凭相同 learning rate 判断等价。

## 26.3 Bucketing：梯度好了就可以逐步通信

DDP 通过梯度就绪机制把参数组织为 buckets，满足条件后进行归约，给反向计算与通信重叠提供机会。[2]
bucket 太小可能增加发射开销，太大可能推迟通信；具体收益需要真实时间线验证。
本章模型只有一个小权重，没有测 bucketing 或通信重叠。

所有 rank 的参数结构和 collective 顺序要兼容；模型分支、未使用参数及提前结束须按接口处理。[1][2]
“代码在一个 rank 上跑通”不能说明其他 rank 的通信也能完成。

## 26.4 初始化、数据与更新

进程组提供参与者与通信 backend；DDP 初始化同步模型状态，
训练中则通过梯度同步保持更新一致，不能假设每一步总是广播一遍所有新参数。[1]
所有 rank 还需具有一致的优化器状态和更新规则。

数据应明确分片，避免每个 rank 都用同一份样本而误认为扩大了有效 batch。
采样器的 epoch/种子和重复样本处理是数据工程的一部分；本章直接定义四个样本及分片范围。

## 26.5 真机：两个进程与三个条件

实验为 Python 启动的两个独立进程、loopback TCP、CPU/Gloo、torch `2.8.0a0+5228986c39.nv25.05`。
线性模型与四个样本的全局 mean MSE 作独立真源，比较同步梯度、各 rank 参数和一步 SGD 更新。

| 每 rank 样本数 | 是否按 n_i 加权 | 与全局梯度的最大绝对差 |
|---|---|---:|
| 2 / 2 | 否 | 0 |
| 1 / 3 | 否 | 0.8911 |
| 1 / 3 | 是 | 1.192e−7 |

三个条件下 rank 参数彼此一致，但第二行仍优化了不同权重的目标。
**rank 之间一致不等于与期望全局目标一致**，这也是本章最重要的回归检查。
第一、第三行的一步更新与全局单模型对照通过。
没有测收敛、GPU/NCCL、多机通信、吞吐或扩展性。

## 26.6 思考题

1. DDP 自动分片输入吗，为什么两个 rank 参数一致仍可能目标不对？
2. 局部 mean loss、rank 大小 1/3 时，怎样恢复全局 mean 梯度？
3. 本章为什么不能说明 GPU 通信重叠或训练吞吐？

> 📖 **参考答案**：[Q1](../../qa/26-ddp-qa.md#q1) · [Q2](../../qa/26-ddp-qa.md#q2) · [Q3](../../qa/26-ddp-qa.md#q3)

## 26.7 一手资料

查阅日期：2026-10-12。接口参考 PyTorch 2.8，实际构建见日志。

1. [DDP API](https://docs.pytorch.org/docs/2.8/generated/torch.nn.parallel.DistributedDataParallel.html)：输入分片责任、梯度约定与模型状态。
2. [DDP Design Note](https://docs.pytorch.org/docs/2.8/notes/ddp.html)：hooks、buckets 与通信，和 API 交叉核对。
3. [torch.distributed](https://docs.pytorch.org/docs/2.8/distributed.html)：进程组与 backend。

## 26.8 附录：代码与真实输出

在本书目录运行 `python scripts/run_exercises.py 26`。只需 torch，使用两个 CPU 进程；打印顺序可能变化。

<!-- CODE:exercises/04-distributed/26_ddp.py START -->
```python
#!/usr/bin/env python
"""第 26 章：两个真实 CPU/Gloo 进程的 DDP 梯度与全局 batch 对照。

不使用 NCCL/GPU，不测多机扩展性；子进程正常退出，不主动终止进程。
"""
from datetime import timedelta
import socket
import subprocess
import sys
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


def worker(rank,port):
    torch.set_num_threads(1)
    dist.init_process_group("gloo",init_method=f"tcp://127.0.0.1:{port}",
                            rank=rank,world_size=2,timeout=timedelta(seconds=30))
    x=torch.tensor([[1.,2.],[2.,1.],[-1.,1.],[1.,-2.]])
    target=torch.tensor([[1.],[0.],[0.5],[-1.]])
    for sizes,weighted in [([2,2],False),([1,3],False),([1,3],True)]:
        torch.manual_seed(26)
        model=torch.nn.Linear(2,1,bias=False)
        truth=torch.nn.Linear(2,1,bias=False)
        truth.load_state_dict(model.state_dict())
        ddp=DDP(model)
        begin=sum(sizes[:rank]); end=begin+sizes[rank]
        loss=(ddp(x[begin:end])-target[begin:end]).square().mean()
        if weighted: loss=loss*(2*sizes[rank]/sum(sizes))
        loss.backward()
        global_loss=(truth(x)-target).square().mean()
        global_loss.backward()
        error=(model.weight.grad-truth.weight.grad).abs().max().item()
        if sizes==[2,2] or weighted:
            torch.testing.assert_close(model.weight.grad,truth.weight.grad,rtol=1e-6,atol=1e-6)
            torch.optim.SGD(model.parameters(),lr=0.1).step()
            torch.optim.SGD(truth.parameters(),lr=0.1).step()
            torch.testing.assert_close(model.weight,truth.weight,rtol=1e-6,atol=1e-6)
        else:
            assert error>0.01
        gathered=[torch.empty_like(model.weight) for _ in range(2)]
        dist.all_gather(gathered,model.weight.detach())
        torch.testing.assert_close(gathered[0],gathered[1],rtol=0,atol=0)
        if rank==0:
            print(f"sizes={sizes}, weighted={weighted}: grad_max_error_vs_global={error:.3e}; ranks agree",flush=True)
    dist.destroy_process_group()


def main():
    if len(sys.argv)>1 and sys.argv[1]=="--worker":
        worker(int(sys.argv[2]),int(sys.argv[3])); return
    with socket.socket() as probe:
        probe.bind(("127.0.0.1",0)); port=probe.getsockname()[1]
    print(f"torch={torch.__version__}, backend=gloo, device=CPU, ranks=2",flush=True)
    children=[subprocess.Popen([sys.executable,__file__,"--worker",str(rank),str(port)]) for rank in range(2)]
    statuses=[child.wait() for child in children]
    if statuses!=[0,0]: raise RuntimeError(f"worker 退出码={statuses}")
    print("真实 DDP：等样本数对齐；不等样本数的未经加权均值不对齐；加权后梯度与一步更新对齐。")
    print("CPU/Gloo 功能实验不是 GPU/NCCL、吞吐或收敛评测。")


if __name__=="__main__": main()
```
<!-- CODE:exercises/04-distributed/26_ddp.py END -->

<!-- OUTPUT:exercises/04-distributed/outputs/26_ddp.txt START -->
```text
torch=2.8.0a0+5228986c39.nv25.05, backend=gloo, device=CPU, ranks=2
[Gloo] Rank 1 is connected to 1 peer ranks. Expected number of connected peer ranks is : 1
[Gloo] Rank 0 is connected to 1 peer ranks. Expected number of connected peer ranks is : 1
sizes=[2, 2], weighted=False: grad_max_error_vs_global=0.000e+00; ranks agree
sizes=[1, 3], weighted=False: grad_max_error_vs_global=8.911e-01; ranks agree
sizes=[1, 3], weighted=True: grad_max_error_vs_global=1.192e-07; ranks agree
真实 DDP：等样本数对齐；不等样本数的未经加权均值不对齐；加权后梯度与一步更新对齐。
CPU/Gloo 功能实验不是 GPU/NCCL、吞吐或收敛评测。
```
<!-- OUTPUT:exercises/04-distributed/outputs/26_ddp.txt END -->

[^ddp]: [DDP](../../glossary.md#ddp)。
