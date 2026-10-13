# 第19章 · 多模态并行策略

多模态不会改变分布式计算的基本规则，却改变了工作量分布：视觉塔读patch序列，连接器可能压缩它，LLM再处理视觉与文本混合序列。不能只根据LLM参数量决定整条管线怎么切。

## 19.1 先确定瓶颈属于哪段

| 策略 | 切分对象 | VLM中需额外确认 |
|---|---|---|
| DP/DDP | 数据；复制模型并归约梯度 | 分辨率导致的负载差异、有效答案量和数据覆盖 |
| FSDP/ZeRO类分片 | 参数、梯度、优化器状态，具体层级依实现 | 冻结视觉参数的包装策略、materialize峰值和通信 |
| TP | 单层矩阵及相关张量 | 视觉/语言hidden不同，heads与分片整除条件不同 |
| PP | 模型深度或模块边界 | 视觉阶段与LLM阶段耗时不同，连接器边界的张量形状可变 |
| SP[^sp] | 某些逐token模块的序列激活，与TP配合 | 所称SP的实现语义、packing长度对齐 |
| CP[^cp] | 长上下文的序列维度 | attention仍须读完整合法上下文，视觉位置及样本边界随切分保留 |
| EP | MoE专家及token路由 | 图文token的路由分布、专家热点、dispatch/返回顺序 |

这些策略可以组合，但同一组设备不能按名称随意相乘。先确定进程组、tensor布局、每段通信及loss归约，再查模型和框架是否支持该组合。表中是原理分类，不是某版本的支持承诺。

## 19.2 视觉塔和LLM不必采用相同切法

一种设计是在每个DP副本中保留视觉塔，把大LLM做TP/状态分片；另一种设计是视觉模块也分片或独立分配流水阶段。选择依据是**该段实际内存、耗时、输入分布和通信量**，不是“视觉塔总是很小”。

```mermaid
flowchart LR
    D[样本与图像元数据] --> V[视觉阶段：patch序列]
    V --> C[连接器：形状与特征契约]
    C --> L[语言阶段：视觉加文本序列]
    L --> G[有效答案损失与梯度归约]
```

若视觉塔可训练，跨阶段传特征还要传回特征梯度，不能在边界detach。若视觉塔冻结且输入不需梯度，该段可以没有反向，但输出仍是训练连接器的输入。缓存冻结视觉特征需固定权重、预处理和增强，下一部分再讨论缓存键。

PP切分不能简单均分层数：一个视觉阶段可能被高分辨率样本拖慢，其他阶段等待；动态特征长度还影响传输和缓冲区。需要在代表性分布下测阶段耗时与流水调度，不能由“有四个阶段”推出四倍吞吐。

## 19.3 TP、SP和CP各自保留什么

线性层`Y=XWᵀ`沿输出维拆W，可以拼接各块Y；沿输入维同时拆X和W，各块乘积需要求和。练习在单进程float64验证两种等式：输出误差分别为0和`8.882e-16`，后一种梯度误差`7.105e-15`。这是代数验证，未实现分布式TP及其通信/反向规则。

本章所称SP采用2022年Megatron论文的语义，主要将LayerNorm、Dropout等逐token激活沿序列分配，与TP通信配合。CP则把输入及更广泛的激活沿序列切分；attention的每个query仍需访问本样本的合法K/V，可通过通信实现。Megatron Core文档也区分这两者。其他项目对“sequence parallel”命名可能不同，应读具体实现。

VLM使用M-RoPE、图像grid、packed样本时，切到某rank上的token必须仍带正确位置和边界；不能将rank本地索引直接作为新的图像坐标。只处理本地K/V而不通信一般会改变模型读取范围，这与第18章刻意隔离独立样本不是同一个操作。

## 19.4 MoE让负载问题进入层内部

专家并行通常先路由token、dispatch到专家，再将结果按原token映射combine。Megatron Core文档列出多种dispatcher，具体通信、padding、容量和丢弃策略由版本配置决定。

多模态需要分别看视觉与文本token的专家计数、路由概率和丢弃率，再看总量。一条图像序列占多数token时，即使样本数均衡，也可能出现专家热点。这是需要检查的工程假设，不能预先断言视觉token一定集中到某专家。额外的模态路由机制属于模型设计，不是给现有MoE打开EP就自动具备。

## 19.5 真机：DDP正确性从监督量开始

真实两进程CPU/Gloo实验用合成patch特征，经冻结的6→8视觉线性层、可训练8→12连接器，再经因果平均上下文与12→5输出层。它是最小三段训练模型，不是Transformer，也没有图片编码或语义质量评测。

rank 0序列长4、监督2个位置；rank 1序列长11、监督5个位置。先all-reduce有效数得到7，再令本地loss为`2 × local_sum / 7`，普通DDP平均梯度。两个rank的梯度和一次SGD更新相对单进程“两个样本损失和/7”参考误差均为0；56个冻结视觉参数没有梯度，视觉权重不变，173个可训练参数按参考更新。

这把第18章的代数关系放进真实DDP归约。没有测GPU/NCCL吞吐，也未复现FSDP、PP、SP、CP或MoE。进程正常退出后销毁通信组。实际训练若存在某batch未用参数、模态分支变化、梯度累积或空监督rank，还需核对DDP选项和一致的集体通信顺序，不能把本例通过当作任意动态结构都通过。

## 19.6 思考题

1. 冻结视觉塔，是否就应该把它独立放在流水线第一个阶段？
2. CP中各rank只用本地K/V，和正确切分完整上下文有何区别？
3. 本章DDP实验能证明什么，不能证明什么？

> 📖 **参考答案**：[Q1](../../qa/19-parallel-strategies-qa.md#q1) · [Q2](../../qa/19-parallel-strategies-qa.md#q2) · [Q3](../../qa/19-parallel-strategies-qa.md#q3)

## 19.7 参考资料

查阅日期：2026-10-13。NVIDIA latest文档为查阅时状态，未固定部署版本。

- [PyTorch 2.8 DDP](https://docs.pytorch.org/docs/2.8/generated/torch.nn.parallel.DistributedDataParallel.html)与[分布式通信](https://docs.pytorch.org/docs/2.8/distributed.html)：DDP与Gloo接口。
- [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/html/2205.05198v1)：论文中的sequence parallelism；不复述其性能数字。
- [Megatron Core CP](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/context_parallel.html)：SP/CP区别及attention通信。
- [Megatron Core并行指南](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/parallelism-guide.html)与[MoE文档](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/moe.html)：策略分类和dispatcher。

[^sp]: [Sequence parallelism](../../glossary.md#sequence-parallelism)。
[^cp]: [Context parallelism](../../glossary.md#context-parallelism)。

## 附录：代码与真实输出

<!-- CODE:exercises/04-training-engineering/19_parallel.py START -->
```python
"""真实2进程CPU/Gloo DDP：变长视觉特征、冻结与全局监督量归约。"""
import copy
import socket
from datetime import timedelta
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP


class ThreePart(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision=nn.Linear(6,8)
        self.connector=nn.Linear(8,12)
        self.language=nn.Linear(12,5)
        self.vision.requires_grad_(False)

    def forward(self,x):
        h=self.connector(self.vision(x).tanh()).tanh()
        # 因果平均读取视觉前缀，非Transformer或完整图像VLM。
        context=h.cumsum(0)/torch.arange(1,len(h)+1,dtype=h.dtype)[:,None]
        return self.language(h+context)


def sample(rank):
    n,answers=[(4,2),(11,5)][rank]
    g=torch.Generator().manual_seed(190+rank)
    x=torch.randn(n,6,generator=g,dtype=torch.float64)
    y=torch.full((n,),-100); y[-answers:]=torch.randint(0,5,(answers,),generator=g)
    return x,y,answers


def worker(rank,port):
    torch.set_num_threads(1); torch.manual_seed(19)
    dist.init_process_group('gloo',init_method=f'tcp://127.0.0.1:{port}',rank=rank,
                            world_size=2,timeout=timedelta(seconds=60))
    try:
        module=ThreePart().double(); reference=copy.deepcopy(module)
        frozen=module.vision.weight.detach().clone()
        ddp=DDP(module); x,y,count=sample(rank)
        global_count=torch.tensor(float(count),dtype=torch.float64)
        dist.all_reduce(global_count)
        local_sum=F.cross_entropy(ddp(x),y,ignore_index=-100,reduction='sum')
        (2*local_sum/global_count).backward()
        ref_sum=sum(F.cross_entropy(reference(sample(r)[0]),sample(r)[1],
                                   ignore_index=-100,reduction='sum') for r in range(2))
        (ref_sum/7).backward()
        err=max((p.grad-q.grad).abs().max().item() for p,q in zip(module.parameters(),reference.parameters()) if p.requires_grad)
        assert err<1e-12 and all(p.grad is None for p in module.vision.parameters())
        torch.optim.SGD((p for p in module.parameters() if p.requires_grad),lr=.1).step()
        torch.optim.SGD((p for p in reference.parameters() if p.requires_grad),lr=.1).step()
        update_err=max((p-q).abs().max().item() for p,q in zip(module.parameters(),reference.parameters()))
        assert update_err<1e-12 and torch.equal(frozen,module.vision.weight)
        reports=[None,None]
        dist.all_gather_object(reports,{'rank':rank,'sequence':len(x),'targets':count,
                                      'gradient_error':err,'SGD_error':update_err})
        if rank==0:
            print(f'actual backend=gloo, world_size=2, CPU float64, global_targets={int(global_count.item())}',flush=True)
            for report in reports: print(report,flush=True)
            print(f'frozen_visual_parameters={sum(p.numel() for p in module.vision.parameters())}, trainable_parameters={sum(p.numel() for p in module.parameters() if p.requires_grad)}; frozen_weight_unchanged=True',flush=True)
    finally:
        dist.destroy_process_group()


def partition_algebra():
    torch.manual_seed(19)
    x=torch.randn(7,6,dtype=torch.float64,requires_grad=True)
    w=torch.randn(10,6,dtype=torch.float64,requires_grad=True)
    ref=x@w.T
    column=torch.cat([x@part.T for part in w.chunk(2,0)],-1)
    row=sum(part@weight.T for part,weight in zip(x.chunk(2,-1),w.chunk(2,-1)))
    grad_ref=torch.autograd.grad(ref.square().sum(),(x,w),retain_graph=True)
    grad_part=torch.autograd.grad(row.square().sum(),(x,w))
    err=max((a-b).abs().max().item() for a,b in zip(grad_ref,grad_part))
    assert (column-ref).abs().max()<1e-12 and (row-ref).abs().max()<1e-12 and err<1e-10
    print(f'SINGLE-PROCESS linear partition algebra: column_error={(column-ref).abs().max().item():.3e}, row_error={(row-ref).abs().max().item():.3e}, row_gradient_error={err:.3e}')


def main():
    print(f'torch={torch.__version__}; input=synthetic patch features, no images/checkpoints',flush=True)
    with socket.socket() as listener:
        listener.bind(('127.0.0.1',0)); port=listener.getsockname()[1]
    context=mp.get_context('spawn')
    processes=[context.Process(target=worker,args=(rank,port)) for rank in range(2)]
    for process in processes: process.start()
    for process in processes: process.join()
    assert all(process.exitcode==0 for process in processes),'worker failed'
    partition_algebra()
    print('没有GPU/NCCL性能、FSDP/TP/PP/CP/SP/MoE复现；线性分片仅为单进程代数验证。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/04-training-engineering/19_parallel.py END -->

<!-- OUTPUT:exercises/04-training-engineering/outputs/19_parallel.txt START -->
```text
torch=2.8.0a0+5228986c39.nv25.05; input=synthetic patch features, no images/checkpoints
[Gloo] Rank 1 is connected to 1 peer ranks. Expected number of connected peer ranks is : 1
[Gloo] Rank 0 is connected to 1 peer ranks. Expected number of connected peer ranks is : 1
actual backend=gloo, world_size=2, CPU float64, global_targets=7
{'rank': 0, 'sequence': 4, 'targets': 2, 'gradient_error': 0.0, 'SGD_error': 0.0}
{'rank': 1, 'sequence': 11, 'targets': 5, 'gradient_error': 0.0, 'SGD_error': 0.0}
frozen_visual_parameters=56, trainable_parameters=173; frozen_weight_unchanged=True
SINGLE-PROCESS linear partition algebra: column_error=0.000e+00, row_error=8.882e-16, row_gradient_error=7.105e-15
没有GPU/NCCL性能、FSDP/TP/PP/CP/SP/MoE复现；线性分片仅为单进程代数验证。
```
<!-- OUTPUT:exercises/04-training-engineering/outputs/19_parallel.txt END -->
