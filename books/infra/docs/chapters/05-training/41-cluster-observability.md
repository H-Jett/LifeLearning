# 第 41 章 集群、启动与可观测：资源、进程与时间线对上号

> 目标：真实启动两个torchrun worker，核对rank环境；用受控晚到区分通信等待与传输耗时。

## 41.1 四层身份别混淆

集群调度器分配资源，launcher创建进程，rendezvous[^rdzv] 协调参与者，
训练进程建立通信组并执行模型。torchrun与 `python -m torch.distributed.run` 对应同一启动入口。[1][2]

| 身份 | 本章含义 |
|---|---|
| 节点/Pod | 调度与资源单元 |
| global RANK / WORLD_SIZE | 整个worker组的身份与人数 |
| LOCAL_RANK / LOCAL_WORLD_SIZE | 当前节点的worker身份与人数 |
| 可见CUDA索引 | 进程实际访问的设备映射 |

global rank不能无条件当本地设备号。多机NCCL通常按local rank绑定可见GPU，
并验证每进程与设备映射，不依赖“rank编号刚好等于物理GPU编号”。
elastic重新建立worker组后，rank也不应作为永久的数据/检查点身份。[1]

## 41.2 从本机最小任务开始

本章父进程实际调用：

```text
python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 --max-restarts=0 ... --worker
```

两worker读取环境，建立CPU/Gloo，交换身份并核对SUM结果3。
`--standalone` 是本机设置；不是多机节点都各自使用它就能加入同一训练组。
多机要共享job id/backend/可达endpoint等rendezvous配置，并核对每节点worker数。[1][2]
本章没有向远端节点启动程序，没有故障注入和elastic重启。

```mermaid
flowchart LR
    S["资源分配"] --> L["每节点launcher"] --> W["local workers / 设备绑定"]
    L --> R["共同rendezvous"] --> G["global worker group"]
    W --> G --> T["模型与通信"]
```

网络可达不等于数据平面带宽足够；rendezvous成功也不等于所有后续collective能完成。

## 41.3 Slurm 与 Kubernetes：资源声明不是训练语义

Slurm的srun创建job step/tasks；将它与torchrun组合时应明确**谁创建每个GPU worker**。[3]
若每节点先启动多个相同launcher，每个launcher再创建全部GPU worker，容易重复进程和设备使用。
一种组织是每节点一个launcher，由它派生本地worker；另一种是调度器直接派生worker。
具体脚本取决于集群分配与通信配置，本章未提交Slurm任务。

Kubernetes通过设备插件暴露GPU资源供Pod申请；可见资源、驱动、网络和卷仍需匹配训练要求。[4]
“Pod申请GPU”不自动建立torch进程组，也不自动决定DP/TP/PP。
多个Pod协同训练还需明确启动、参与者身份与恢复机制。
本章未创建Pod、安装插件或部署服务，相关内容为官方调度模型导读。

## 41.4 实验：通信调用时间里混入了晚到等待

两个worker先barrier对齐阶段。第一轮无注入；第二轮rank1在collective前等待约30ms。
记录准备阶段、同步AllReduce调用与完整阶段的本地wall duration：

| 条件 | rank | 准备/注入，ms | AllReduce调用，ms | 完整阶段，ms |
|---|---:|---:|---:|---:|
| 无注入 | 0 | 0.000 | 0.091 | 0.114 |
| 无注入 | 1 | 0.000 | 0.102 | 0.123 |
| rank1晚到 | 0 | 0.000 | 30.111 | 30.119 |
| rank1晚到 | 1 | 30.056 | 0.065 | 30.129 |

数据是真实运行，日志顺序和计时会波动。rank0的AllReduce变长，主要原因是本实验显式让rank1晚到，
不能写成“网络传输这个标量耗时30ms”。
完整阶段还含创建payload等主机操作，因此不必等于表中前两列精确相加。
没有GPU/NCCL、多机网络、真实IO或训练负载；30ms是受控注入，不是测出的存储延迟。

## 41.5 可观测要同时覆盖应用和设备

| 层级 | 适合观察的证据 |
|---|---|
| 训练目标 | loss、有效target、lr、梯度范数、更新/跳步 |
| 管线 | batch等待、H2D、前向、反向、optimizer、checkpoint阶段 |
| 分布式 | 各rank到达/完成、collective顺序、消息量、rank映射 |
| 设备/节点 | 显存、活动、功耗/温度、链路/错误及资源竞争 |

DCGM Exporter将NVIDIA GPU telemetry输出为Prometheus指标。[5]
字段支持和兼容版本需按设备及安装版核对，本章没有在RTX5090上部署/验证它。
设备忙碌指标也不等于第38章的MFU。

单rank profiler解释局部执行，全rank阶段统计帮助识别晚到者。
绝对时间戳跨主机比较需时钟对齐或相关事件，不能把各机器未校准时间拼成准确全局时间线。
大规模trace还需限定rank、步骤与时间窗，避免采集开销改变观察对象。
本章的本地duration比较不声称已经解决跨机时钟同步。

## 41.6 一条可执行的排查路径

先核对资源与rank/设备身份，再验证最小collective，随后确认数据与模型训练步。
扩大到真实规模后，保留每rank的阶段分布及失败上下文，沿“谁先晚到”追上游。
恢复能力按第37章的状态和完成边界验收。
CPU双worker成功只是启动/语义检查，不能替代目标集群的NCCL、多机和完整模型验证。

## 41.7 思考题

1. global rank为何不能直接用作本地GPU号？
2. 晚到注入后rank0的AllReduce变长，为什么不是网络带宽证据？
3. 调度器已给Pod/task分配GPU，还需要核对什么？

> 📖 **参考答案**：[Q1](../../qa/41-cluster-observability-qa.md#q1) · [Q2](../../qa/41-cluster-observability-qa.md#q2) · [Q3](../../qa/41-cluster-observability-qa.md#q3)

[^rdzv]: [Rendezvous / torchrun](../../glossary.md#rendezvous)。

## 41.8 一手资料

查阅日期：2026-10-12。torchrun接口固定到PyTorch2.8；调度/监控页是当日官方文档。

1. [torchrun](https://docs.pytorch.org/docs/2.8/elastic/run.html)：进程、环境、多机与elastic身份。
2. [Rendezvous](https://docs.pytorch.org/docs/2.8/elastic/rendezvous.html)：参与组协商，与实际单机启动交叉核对。
3. [Slurm srun](https://slurm.schedmd.com/srun.html)：tasks与job steps。
4. [Kubernetes GPU scheduling](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/)：设备插件与GPU资源申请。
5. [DCGM Exporter](https://github.com/NVIDIA/dcgm-exporter)：telemetry/Prometheus及版本兼容。

## 41.9 附录：代码与真实输出

本书目录运行 `python scripts/run_exercises.py 41`，只需torch，启动两个CPU worker。
多进程stdout可能交错；下列日志保留真实输出。

<!-- CODE:exercises/05-training/41_torchrun.py START -->
```python
"""实际 torchrun 单节点双 CPU worker，控制注入晚到并观察等待。

worker 正常退出，不注入故障、不触发重启、不部署集群服务。
"""
from datetime import timedelta
import os
import subprocess
import sys
import time
import torch
import torch.distributed as dist


def worker():
    rank=int(os.environ['RANK']); local=int(os.environ['LOCAL_RANK'])
    world=int(os.environ['WORLD_SIZE']); local_world=int(os.environ['LOCAL_WORLD_SIZE'])
    assert world==2 and local_world==2 and rank==local
    torch.set_num_threads(1)
    dist.init_process_group('gloo',timeout=timedelta(seconds=30))
    identities=[None]*world
    dist.all_gather_object(identities,{'rank':rank,'local_rank':local,'world':world})
    if rank==0: print(f'torchrun assigned identities={identities}',flush=True)
    for injected in (False,True):
        dist.barrier()
        begin=time.perf_counter()
        if injected and rank==1: time.sleep(0.03)
        ready=time.perf_counter()
        payload=torch.tensor(float(rank+1))
        collective_begin=time.perf_counter()
        dist.all_reduce(payload)
        complete=time.perf_counter()
        assert payload.item()==3.0
        record={'rank':rank,'work_ms':(ready-begin)*1000,'allreduce_call_ms':(complete-collective_begin)*1000,
                'phase_ms':(complete-begin)*1000}
        records=[None]*world; dist.all_gather_object(records,record)
        if rank==0:
            print(f'injected_rank1_delay={injected}',flush=True)
            for row in records:
                print(f'  rank={row["rank"]}: work_ms={row["work_ms"]:.3f}, allreduce_call_ms={row["allreduce_call_ms"]:.3f}, phase_ms={row["phase_ms"]:.3f}',flush=True)
    dist.destroy_process_group()


def main():
    if '--worker' in sys.argv:
        worker(); return
    print(f'torch={torch.__version__}; launch torch.distributed.run --standalone, nodes=1, workers=2, backend=gloo',flush=True)
    child=subprocess.Popen([sys.executable,'-m','torch.distributed.run','--standalone','--nnodes=1',
                            '--nproc-per-node=2','--max-restarts=0',__file__,'--worker'])
    status=child.wait()
    if status!=0: raise RuntimeError(f'torchrun exit={status}')
    print('真实单机启动/环境/归约检查通过；30ms注入仅解释等待，不是网络性能或故障恢复测试。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/05-training/41_torchrun.py END -->

<!-- OUTPUT:exercises/05-training/outputs/41_torchrun.txt START -->
```text
torch=2.8.0a0+5228986c39.nv25.05; launch torch.distributed.run --standalone, nodes=1, workers=2, backend=gloo
[Gloo] Rank [Gloo] Rank 10 is connected to  is connected to 11 peer ranks.  peer ranks. Expected number of connected peer ranks is : Expected number of connected peer ranks is : 11

torchrun assigned identities=[{'rank': 0, 'local_rank': 0, 'world': 2}, {'rank': 1, 'local_rank': 1, 'world': 2}]
injected_rank1_delay=False
  rank=0: work_ms=0.000, allreduce_call_ms=0.091, phase_ms=0.114
  rank=1: work_ms=0.000, allreduce_call_ms=0.102, phase_ms=0.123
injected_rank1_delay=True
  rank=0: work_ms=0.000, allreduce_call_ms=30.111, phase_ms=30.119
  rank=1: work_ms=30.056, allreduce_call_ms=0.065, phase_ms=30.129
真实单机启动/环境/归约检查通过；30ms注入仅解释等待，不是网络性能或故障恢复测试。
```
<!-- OUTPUT:exercises/05-training/outputs/41_torchrun.txt END -->
