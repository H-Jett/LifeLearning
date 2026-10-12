# 第 32 章 NCCL 与集合通信：先确认语义，再谈带宽

> 目标：实际运行双 GPU/NCCL 原语，核对 rank 顺序与归约，并建立正确的计时和带宽口径。

## 32.1 原语是数据契约

集合通信[^collectives] 定义参与组、输入布局、输出布局和归约操作；NCCL 是 GPU 通信实现。
以下语义可由 NCCL 文档与 PyTorch distributed API 交叉核对。[1][2]

| 原语 | 每 rank 的结果 | 本章用途 |
|---|---|---|
| SUM AllReduce | 所有输入逐元素之和的完整副本 | 梯度/部分和归约 |
| ReduceScatter | 归约结果的 rank 对应切片 | 分片梯度 |
| AllGather | 按 rank 顺序拼接的全部切片 | 还原分片 |
| Broadcast | root 的副本 | 同步初值 |
| AllToAll | 来自各源 rank、发给当前 rank 的片段 | token/数据重分布 |

SUM 本身**不等于平均**。本章 AllReduce 输出不除 world size，与 DDP 的梯度平均约定要分开。
等长分片时，SUM ReduceScatter 后接 AllGather 与 SUM AllReduce 数学等价。[1]
浮点归约顺序可能不同，通常不能要求大随机张量逐 bit 相同。
实验用可精确表达的小整数 float32，做严格结果对照。

## 32.2 Rank 不是物理设备号

rank 决定 shard 的位置、AllGather 的拼接顺序和 root。
GPU 可见列表又把本地 CUDA 索引映射到物理设备；多机 global rank 也不等于 local rank。
本实验两个进程分别绑定可见 GPU0/GPU1，一 rank 一设备。[2][3]

同组各 rank 必须采用兼容的 collective 次序、count、dtype。
某个 rank 跳过一次调用，其他 rank 可能永远等不到它；不能用单 rank 的正确输出来证明整组正确。[1]
本章 PyTorch `all_to_all_single` 的后端实现不意味着本机 NCCL 版本存在同名原生 C API。

## 32.3 Ring 与 tree 是执行组织

```mermaid
flowchart LR
    A["rank0"] --> B["rank1"] --> C["rank2"] --> D["rank3"] --> A
```

ring 的教学 AllReduce 可分成 reduce-scatter 与 all-gather 两段，分块沿环推进。
tree 则沿层级归约和传播结果。不同组织的步数、分块与网络热点不同。[4]
不能只因知道 ring 公式就认定 NCCL 当前选中了 ring。
算法、协议和拓扑会共同影响表现，调参接口见官方环境变量文档；本章没有强制算法。[5]

## 32.4 算法带宽与 bus bandwidth

按 nccl-tests 的 AllReduce 口径：[4]

```text
algbw = S / t
busbw = algbw * 2*(W-1)/W
```

S 为每 rank 输入的完整张量字节，t 为一次操作时间。
busbw 是根据 collective 语义换算的指标，不是网卡端口或 PCIe 链路的实测计数。
W=2 时系数为 1，因此本实验两列相等，不是漏算。
ReduceScatter/AllGather 的 size 与系数约定不同，不能直接复用这一行。

## 32.5 双 GPU 真机结果

torch `2.8.0a0+5228986c39.nv25.05`、NCCL 2.26.5，两张 RTX 5090。
小张量原语、rank 顺序、RS+AG 等价全部通过。
AllReduce 预热 5 次，5 组各连续调用 20 次；每组用 CUDA events，
组外 barrier 与同步，再逐组取两个 rank 时间的最大值，最后取中位数。

| 每 rank 输入 | ms/op | algbw / busbw，GB/s（十进制） |
|---|---:|---:|
| 1 KiB | 0.0220 | 0.047 / 0.047 |
| 1 MiB | 0.0378 | 27.740 / 27.740 |
| 32 MiB | 0.7933 | 42.295 / 42.295 |

初始化、预热、组外同步与统计不计入区间；区间内 Python 连续发射导致的 GPU 空隙可能计入。
因此这是本脚本的有效调用间隔，不等于孤立通信 kernel 的纯传输时间。
计时输入为零，避免重复 SUM 放大溢出；正确性另用非零输入验证。
未使用 nccl-tests 二进制，没有确认内部算法/传输路径，也没有测多机、并发计算或训练扩展性。
下一章将实际读取拓扑，不能从此表推断 NVLink。

## 32.6 思考题

1. SUM AllReduce 与 DDP 平均梯度的差别是什么？
2. 为什么 RS+AG 的分片顺序必须一致？
3. W=2 时 busbw 与 algbw 为什么相等，能否据此认定使用 NVLink？

> 📖 **参考答案**：[Q1](../../qa/32-collectives-qa.md#q1) · [Q2](../../qa/32-collectives-qa.md#q2) · [Q3](../../qa/32-collectives-qa.md#q3)

[^collectives]: [Collective](../../glossary.md#collective)。

## 32.7 一手资料

查阅日期：2026-10-12。NCCL 网页当日显示 2.32.3，只引用基础语义，不据此假定本机 2.26.5 有新 API。

1. [NCCL collectives](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)：原语、rank 与等价关系。
2. [PyTorch 2.8 distributed](https://docs.pytorch.org/docs/2.8/distributed.html)：实际调用接口和设备绑定。
3. [NCCL communicator](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/communicators.html)：rank 到设备的映射。
4. [nccl-tests performance 说明](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)：ring/tree 示意及带宽口径。
5. [NCCL 环境变量](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)：调试/调参接口，使用时核对安装版本。

## 32.8 附录：代码与真实输出

双 GPU 重跑：`INFRA_EXERCISE_DEVICES=0,1 python scripts/run_exercises.py 32`。
默认运行器只暴露一张卡，此练习自动选择 CPU/Gloo，仅执行功能检查，不生成 GPU 时间。
也可设置 `INFRA_COLLECTIVE_BACKEND=gloo` 明确选择 CPU。这里保存的是双 GPU 日志。

<!-- CODE:exercises/04-distributed/32_collectives.py START -->
```python
"""两进程集合通信：NCCL 双 GPU 或 CPU/Gloo，语义对照与计时。"""
from datetime import timedelta
import os
import socket
import statistics
import subprocess
import sys
import torch
import torch.distributed as dist


def worker(rank, port, backend):
    torch.set_num_threads(1)
    device = torch.device('cuda', rank) if backend=='nccl' else torch.device('cpu')
    if backend=='nccl':
        torch.cuda.set_device(device)
    dist.init_process_group(backend, init_method=f'tcp://127.0.0.1:{port}',
                            rank=rank, world_size=2, timeout=timedelta(seconds=60))
    original = torch.arange(8, dtype=torch.float32, device=device)+rank*10
    actual = original.clone(); dist.all_reduce(actual)
    expected = 2*torch.arange(8, dtype=torch.float32, device=device)+10
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    shard = torch.empty(4, device=device)
    dist.reduce_scatter_tensor(shard, original)
    torch.testing.assert_close(shard, expected[rank*4:(rank+1)*4], rtol=0, atol=0)
    pieces = [torch.empty_like(shard) for _ in range(2)]
    dist.all_gather(pieces, shard)
    torch.testing.assert_close(torch.cat(pieces), actual, rtol=0, atol=0)
    root = torch.full((4,), rank+1.0, device=device)
    dist.broadcast(root, src=1)
    torch.testing.assert_close(root, torch.full_like(root, 2), rtol=0, atol=0)
    sent = torch.tensor([rank*10, rank*10+1], dtype=torch.float32, device=device)
    received = torch.empty_like(sent); dist.all_to_all_single(received, sent)
    torch.testing.assert_close(received, torch.tensor([rank, 10+rank], dtype=torch.float32, device=device), rtol=0, atol=0)
    if rank==0:
        print('SUM AllReduce == ReduceScatter + AllGather; rank-ordered shards, Broadcast and AllToAll passed', flush=True)
    if backend=='nccl':
        if rank==0:
            print(f'GPU={torch.cuda.get_device_name(device)}, NCCL={torch.cuda.nccl.version()}', flush=True)
        for byte_count in (1024, 1024**2, 32*1024**2):
            payload = torch.zeros(byte_count//4, device=device)
            for _ in range(5): dist.all_reduce(payload)
            samples = []
            for _ in range(5):
                dist.barrier(); torch.cuda.synchronize()
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(20): dist.all_reduce(payload)
                end.record(); end.synchronize()
                samples.append(start.elapsed_time(end)/20)
            durations = torch.tensor(samples, device=device)
            dist.all_reduce(durations, op=dist.ReduceOp.MAX)
            median_ms = statistics.median(durations.cpu().tolist())
            if rank==0:
                alg = byte_count/(median_ms/1000)/1e9
                print(f'AllReduce {byte_count} bytes: median max-rank CUDA ms/op={median_ms:.4f}, alg_GB/s={alg:.3f}, bus_GB/s={alg:.3f}', flush=True)
    dist.destroy_process_group()


def main():
    if len(sys.argv)>1 and sys.argv[1]=='--worker':
        worker(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]); return
    backend = os.environ.get('INFRA_COLLECTIVE_BACKEND', 'nccl' if torch.cuda.device_count()>=2 else 'gloo')
    if backend not in ('nccl', 'gloo'):
        raise ValueError('backend must be nccl or gloo')
    if backend=='nccl' and torch.cuda.device_count()<2:
        raise RuntimeError('NCCL requires two visible GPUs')
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0)); port=probe.getsockname()[1]
    print(f'torch={torch.__version__}, backend={backend}, ranks=2', flush=True)
    children = [subprocess.Popen([sys.executable, __file__, '--worker', str(rank), str(port), backend]) for rank in range(2)]
    statuses=[child.wait() for child in children]
    if statuses!=[0,0]: raise RuntimeError(f'worker exit={statuses}')
    print('No forced NCCL algorithm/protocol; measured path is not proof of Ring/Tree or NVLink use.')


if __name__=='__main__': main()
```
<!-- CODE:exercises/04-distributed/32_collectives.py END -->

<!-- OUTPUT:exercises/04-distributed/outputs/32_collectives.txt START -->
```text
torch=2.8.0a0+5228986c39.nv25.05, backend=nccl, ranks=2
SUM AllReduce == ReduceScatter + AllGather; rank-ordered shards, Broadcast and AllToAll passed
GPU=NVIDIA GeForce RTX 5090, NCCL=(2, 26, 5)
AllReduce 1024 bytes: median max-rank CUDA ms/op=0.0220, alg_GB/s=0.047, bus_GB/s=0.047
AllReduce 1048576 bytes: median max-rank CUDA ms/op=0.0378, alg_GB/s=27.740, bus_GB/s=27.740
AllReduce 33554432 bytes: median max-rank CUDA ms/op=0.7933, alg_GB/s=42.295, bus_GB/s=42.295
No forced NCCL algorithm/protocol; measured path is not proof of Ring/Tree or NVLink use.
```
<!-- OUTPUT:exercises/04-distributed/outputs/32_collectives.txt END -->
