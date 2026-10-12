# 第 33 章 网络拓扑与通信调优：路径、能力、实测

> 目标：读取真实 GPU 拓扑，区分可用路径与实际传输；建立多机通信的定位顺序。

## 33.1 逻辑并行组最终要映射到物理网络

TP 的层内频繁通信、PP 的阶段边界、DP 的梯度归约、EP 的 token 重分布有不同消息模式。
同样的 rank 数，映射到不同交换机、NUMA 或网卡，执行成本可能不同。
NVLink/NVSwitch 是 GPU 互联技术；PCIe 也是设备通信路径；跨主机还需相应网络。
InfiniBand/RDMA 与 TCP socket 不应只看名称比较，必须结合真实设备、连接、协议和负载。[2][3]

```mermaid
flowchart LR
    G["GPU / 并行组"] --> L["机内路径：PCIe 或 GPU 互联"]
    L --> H["网卡 / HCA"] --> N["交换网络 / rail"] --> R["另一主机"]
```

图是一般分层模型，不是本机实测结构；本实验没有接入第二台主机。

## 33.2 本机实际读到了什么

`nvidia-smi topo -m` 的 GPU 矩阵只出现 PIX/PXB：
GPU1↔2、GPU3↔4 为 PIX，其余非对角为 PXB，没有 NV#。
根据工具图例，PIX 为至多单 PCIe bridge 的路径，PXB 跨多个 PCIe bridges；
不能把它们改写为链路带宽数值。[1]

read P2P capability 矩阵所有非对角均为 OK；在可见 GPU0/1 上，
`torch.cuda.can_device_access_peer` 两个方向也为 True。[1][4]
两类查询共同支持这对设备的 peer 能力，但没有证明上一章 NCCL 选用了哪条传输路径。
**不能把本机双卡结果称为 NVLink 实测**。

| 证据 | 能支持什么 | 不能支持什么 |
|---|---|---|
| topo 的 PIX/PXB | 工具报告的连接类别 | 实测带宽、拥塞程度 |
| P2P read=OK / CUDA peer=True | 相应访问能力 | NCCL 已使用 P2P |
| 第 32 章 CUDA interval | 该配置脚本的有效耗时 | 独立传输速率、多机扩展性 |
| NCCL transport/算法日志 | 该运行选择的路径线索 | 无需时间线就证明重叠收益 |

输出只归档 GPU 矩阵，代码检查方阵、对角和对称性；
机器拓扑是实验时的观测，不是 RTX 5090 型号在所有主机上的固定连接方式。

## 33.3 Rail 与多网卡

rail 可理解为不同网卡连接到对应的网络通道/交换结构。
各节点相应 NIC 的连线与跨 rail 带宽决定是否应避免交叉通信。
NCCL 的 `NCCL_CROSS_NIC` 控制相关选择，官方明确说明它依赖 rail 拓扑。[2]
不能在不了解网络时照抄一个固定值；单 NIC 情况也不会因这项设置变出更多带宽。

工程定位时应分别核查 GPU 到 HCA 的距离、每 HCA 的链路状态、实际选中的 transport、
每组消息大小、负载分布与是否出现回退。上述是诊断步骤，本章未测 IB 或 rail 收益。

## 33.4 调参要形成一次可比较的实验

先固定模型、消息大小、并行组、rank 映射和计时口径，跑正确性与基线。
再针对证据改变一项配置，比较时间分布与实际训练 step。

| 现象 | 优先核查的证据 |
|---|---|
| 初始化不完成 | rank/设备映射、调用次序、rendezvous 与网络可达性 |
| 小消息慢 | 启动、消息次数、CPU 发射空隙、同步及协议 |
| 大消息慢 | 实际 transport、链路、拓扑、共享带宽与负载 |
| 单独通信快，训练仍慢 | 同步点、计算资源竞争、可重叠工作与时间线 |
| 换并行组后性能突变 | 物理映射、组规模、消息形状和通信频率 |

`NCCL_DEBUG=INFO` 可用于核查运行信息；具体 debug/算法变量应按安装版本读取文档。[2][3]
不把临时调试配置当永久优化，不将“关闭某路径后能跑”直接写成它原本更慢。
本章只执行只读查询，没有修改硬件、网卡或系统配置。

## 33.5 NVSHMEM 与 PGAS：另一种通信组织

NVSHMEM[^pgas] 提供跨 GPU 的分区全局地址空间及细粒度远端操作。[5]
对称分配中的对象通过本地对称地址与目标 PE 寻址；不是任意 `cudaMalloc` 指针都自动可远程使用。
远端访问的顺序、完成与可见性需按 API 协议同步，`fence` 与 `quiet` 责任不同。[6]
它提供编程能力，并非给现有程序加一个开关就自动融合通信与计算。
本章未安装/运行 NVSHMEM kernel，关于它的内容为官方编程模型导读。

## 33.6 思考题

1. PIX/PXB、peer=True 与实际 NCCL 路径有什么区别？
2. 为什么不能直接复制别人的 `NCCL_CROSS_NIC`？
3. 为什么微基准变快后仍必须测完整训练 step？

> 📖 **参考答案**：[Q1](../../qa/33-topology-qa.md#q1) · [Q2](../../qa/33-topology-qa.md#q2) · [Q3](../../qa/33-topology-qa.md#q3)

[^pgas]: [PGAS / NVSHMEM](../../glossary.md#pgas)。

## 33.7 一手资料

查阅日期：2026-10-12。使用调参变量前仍需核对安装版本。

1. [nvidia-smi topology](https://docs.nvidia.com/deploy/nvidia-smi/index.html)：拓扑图例与 P2P 查询。
2. [NCCL 环境变量](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)：rail、NIC 和 debug。
3. [NCCL troubleshooting](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting.html)：GPU 与网络诊断入口及对应子页。
4. [PyTorch 2.8 peer API](https://docs.pytorch.org/docs/2.8/generated/torch.cuda.can_device_access_peer.html)：CUDA 能力查询。
5. [NVSHMEM Introduction](https://docs.nvidia.com/nvshmem/api/latest/introduction.html)：PGAS 与 GPU 互联。
6. [Using NVSHMEM](https://docs.nvidia.com/nvshmem/api/latest/using.html)：对称地址与同步责任。

## 33.8 附录：代码与真实输出

`INFRA_EXERCISE_DEVICES=0,1 python scripts/run_exercises.py 33`。
需 nvidia-smi 和 torch；工具物理矩阵可能含全部设备，CUDA peer 只检查可见设备。

<!-- CODE:exercises/04-distributed/33_topology.py START -->
```python
"""只读查询 GPU 拓扑与 P2P 能力；不修改硬件或 NCCL 系统配置。"""
import re
import subprocess
import torch


def read_matrix(arguments):
    result = subprocess.run(['nvidia-smi', *arguments], capture_output=True, text=True, check=True)
    lines = re.sub(r'\x1b\[[0-9;]*m', '', result.stdout).splitlines()
    header = next(line for line in lines if 'GPU0' in line)
    labels = re.findall(r'GPU\d+', header)
    rows = {}
    for line in lines:
        fields = line.split()
        if fields and fields[0] in labels:
            rows[fields[0]] = fields[1:1+len(labels)]
    assert len(rows)==len(labels) and all(len(row)==len(labels) for row in rows.values())
    for i, label in enumerate(labels):
        assert rows[label][i]=='X'
        for j, other in enumerate(labels):
            assert rows[label][j]==rows[other][i]
    # 仅输出 GPU 矩阵，不归档 CPU affinity、主机名、UUID 或 NIC 标识。
    print(' '.join(['GPU', *labels]))
    for label in labels:
        print(' '.join([label, *rows[label]]))
    return labels, rows


def main():
    print('nvidia-smi topo -m: physical GPU matrix')
    labels, rows = read_matrix(['topo', '-m'])
    codes = sorted({cell for row in rows.values() for cell in row if cell!='X'})
    print(f'observed off-diagonal path codes={codes}')
    print('nvidia-smi topo -p2p r: read capability, not transfer performance')
    read_matrix(['topo', '-p2p', 'r'])
    print(f'visible CUDA devices={torch.cuda.device_count()}')
    for i in range(torch.cuda.device_count()):
        for j in range(i+1, torch.cuda.device_count()):
            print(f'visible pair {i}->{j}: peer_access={torch.cuda.can_device_access_peer(i,j)}; reverse={torch.cuda.can_device_access_peer(j,i)}')
    print('拓扑标签和 P2P 能力不证明 NCCL 选用该路径；未测多机、rail、IB 或 NVSHMEM。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/04-distributed/33_topology.py END -->

<!-- OUTPUT:exercises/04-distributed/outputs/33_topology.txt START -->
```text
nvidia-smi topo -m: physical GPU matrix
GPU GPU0 GPU1 GPU2 GPU3 GPU4 GPU5
GPU0 X PXB PXB PXB PXB PXB
GPU1 PXB X PIX PXB PXB PXB
GPU2 PXB PIX X PXB PXB PXB
GPU3 PXB PXB PXB X PIX PXB
GPU4 PXB PXB PXB PIX X PXB
GPU5 PXB PXB PXB PXB PXB X
observed off-diagonal path codes=['PIX', 'PXB']
nvidia-smi topo -p2p r: read capability, not transfer performance
GPU GPU0 GPU1 GPU2 GPU3 GPU4 GPU5
GPU0 X OK OK OK OK OK
GPU1 OK X OK OK OK OK
GPU2 OK OK X OK OK OK
GPU3 OK OK OK X OK OK
GPU4 OK OK OK OK X OK
GPU5 OK OK OK OK OK X
visible CUDA devices=2
visible pair 0->1: peer_access=True; reverse=True
拓扑标签和 P2P 能力不证明 NCCL 选用该路径；未测多机、rail、IB 或 NVSHMEM。
```
<!-- OUTPUT:exercises/04-distributed/outputs/33_topology.txt END -->
