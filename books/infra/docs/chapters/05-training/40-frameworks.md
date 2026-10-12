# 第 40 章 训练框架内部：谁负责布局、通信和更新

> 目标：沿真实调用边界读框架，用实际 Megatron Core TP 层验证前向、反向和一步更新。

## 40.1 一次训练步穿过哪些责任边界

```mermaid
flowchart LR
    C["配置 / 数据与模型定义"] --> P["并行布局 / 参数与buffer"]
    P --> F["前向 / loss语义"] --> B["反向 / 通信调度"]
    B --> O["梯度处理 / optimizer边界"] --> K["checkpoint / 指标 / 恢复"]
```

训练框架将前面章节的机制组织起来，但包装模型不自动证明目标、分母和更新顺序正确。
同名配置在不同版本的作用对象也可能不同。读源码先固定版本，再从入口追到参数布局和训练步。

| 系统 | 本章关注的组织方式 | 核对出处 |
|---|---|---|
| Megatron-LM / Core | 并行层、组和执行机制；Core是可调用库，不等于完整训练脚本 | [1]及安装源码 |
| DeepSpeed | initialize返回engine，engine组织backward/step及优化器机制 | [2][3] |
| torchtitan | PyTorch原生并行组合、TrainSpec与Trainer组件 | [4] |
| NeMo 2.0 / Megatron Bridge | recipe、模型/data配置与Megatron Core集成；迁移后入口/配置有所变化 | [5][6] |

表格是结构导读，不是相互排斥的能力清单，也不提供性能排名。
NeMo不同版本和Bridge不能统称为一份不变的源码；迁移指南明确区分旧/新配置边界。[6]

## 40.2 Megatron Core：参数布局与可微通信

先在本机安装版 `0.13.0rc4` 核对签名和源码，再对照官方 `core_v0.13.0` tag的同类实现。[1]
后者是邻近稳定版本，不声称与RC4逐行相同。
`ColumnParallelLinear` 将输出特征分片，`gather_output=False` 保留局部输出；
`RowParallelLinear(input_is_parallel=True)` 消费对应局部输入，再归约部分输出。
这些机制与第28章的数学切分、下节实际对照交叉核对。

库的权重存储为 `[out,in]`，本实验完整权重W1 `[8,4]`、W2 `[3,8]`：
TP2使每rank本地W1 `[4,4]`、W2 `[3,4]`。
“column parallel”不表示直接对PyTorch存储矩阵的列做同名切片。

输入X被复制到TP路径，反向需合并各路径的input gradient。
实际通信由库的可微层和映射实现，而不是本章手工把普通张量all_reduce后假设梯度自动正确。
源码还包含bias返回、序列并行、梯度融合等分支；本实验bias=False、SP=False、gradient accumulation fusion=False。
改变这些开关后，调用契约与梯度存放位置需重新检查，不能套用此配置的全部结论。

## 40.3 真机：实际库层，不只是切片模型

两个独立进程各绑定一张RTX5090，初始化NCCL与TP2，FP32、禁用TF32。
完整小MLP `[5,4]→[5,8]→[5,3]` 为独立真源；手动赋相同权重的相应分片，隔离初始化差异。
前向GELU、mean MSE、input gradient和两个本地weight gradient均对照。

| 条件 | rank0 | rank1 |
|---|---:|---:|
| 本地Column权重shape | 4×4 | 4×4 |
| 本地Row权重shape | 3×4 | 3×4 |
| 最大梯度绝对差 | 4.768e−7 | 4.768e−7 |
| 前向/一步SGD更新 | 容差内通过 | 容差内通过 |

日志出现的Gloo单rank组是框架初始化的辅助组，不能据此把主TP GPU通信写成CPU/Gloo实验。
实验没有运行完整Megatron训练入口、PP/CP/EP、分布式optimizer、真实数据或收敛。
没有计时，没有安装并运行DeepSpeed、torchtitan或NeMo来排名。
两个库层通过仍需进一步验证整模型的随机性、loss和checkpoint语义。

## 40.4 DeepSpeed：engine的方法有训练语义

官方入门路径由 `deepspeed.initialize` 建立engine/optimizer，应用调用engine的forward、backward、step。[2]
在 `v0.16.9` engine源码中，可沿backward与step追踪积累边界和优化器更新。[3]
它不是普通nn.Module加一个别名。
模型外部再调用另一个optimizer、额外除积累次数或手动step，可能与engine责任重复。

源码阅读应回答：loss在哪被缩放，梯度何时同步，哪次step执行更新，
ZeRO状态由谁持有，checkpoint由哪些rank参与。此处是阅读方法，没有实际DeepSpeed执行结果。

## 40.5 torchtitan：组合顺序也属于正确性

本章固定 `v0.2.0/torchtitan/train.py`：[4]
Trainer从TrainSpec取得模型、数据、loss、optimizer等组件，建立并行维度，
先应用并行化/初始化，再构建optimizer；checkpointer收集训练状态和相关组件。
这给第27章“分片后创建optimizer”和第37章“恢复完整状态”一个实际源码入口。

阅读时沿 `parallelize_fn`、`pipelining_fn`、loss rescaling与optimizer container追踪具体模型的实现。
最新main的组件路径与配置可变，不能把v0.2.0的路径当所有版本的固定接口。
本机未安装torchtitan，未跑其模型/性能；仅核对固定tag的组件组织。

## 40.6 NeMo 与 Bridge：recipe之外还要看forward step

Bridge0.1.0入口文档将配置、data iterator、model与forward step的责任分开。[5]
forward step取batch、跑模型并返回loss函数，外层训练循环再处理相应训练机制。
迁移指南说明NeMo2.0到Bridge的模型/训练配置对应关系，并保留Megatron Core基础。[6]

因此改自定义loss时，不只确认“返回了一个标量”，还需确认有效token数、
micro-batch和数据并行归约由哪一层处理。不同返回模式或版本的约定需从源码核对。
本章未运行NeMo/Bridge，也未推断所有recipe都支持任意模型或并行组合。

## 40.7 读源码与验收的顺序

先找到一个可运行的小配置，明确真实版本和依赖；再固定同输入/权重的独立真源。
逐步对照输出、梯度、更新、随机性及恢复，之后才profile和扩大并行规模。
优化开关要一次改变一项，并记录消息、参数和状态布局。
不能以“框架能启动”替代目标对齐，也不能以一个feature名替代最终时间线。

## 40.8 思考题

1. Column/Row层怎样保持中间分片，为什么还要查实际weight轴？
2. 为什么不能随意混用engine.step与外部optimizer.step？
3. 两个TP层对照通过是否代表完整框架训练已验证？

> 📖 **参考答案**：[Q1](../../qa/40-frameworks-qa.md#q1) · [Q2](../../qa/40-frameworks-qa.md#q2) · [Q3](../../qa/40-frameworks-qa.md#q3)

## 40.9 一手资料

查阅日期：2026-10-12，实际安装版Core0.13.0rc4见日志。

1. [Megatron Core TP layers：core_v0.13.0](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.13.0/megatron/core/tensor_parallel/layers.py)：布局、映射与梯度；另已检查安装版源码。
2. [DeepSpeed Getting Started](https://www.deepspeed.ai/getting-started/)：engine入口与训练调用。
3. [DeepSpeed v0.16.9 engine](https://github.com/deepspeedai/DeepSpeed/blob/v0.16.9/deepspeed/runtime/engine.py)：训练步和积累边界，仅源码导读。
4. [torchtitan v0.2.0 Trainer](https://github.com/pytorch/torchtitan/blob/v0.2.0/torchtitan/train.py)：组件、并行化与optimizer顺序。
5. [Bridge0.1.0 Entry Points](https://docs.nvidia.com/nemo/megatron-bridge/0.1.0/training/entry-points.html)：forward step与loss责任。
6. [NeMo2.0迁移指南](https://docs.nvidia.com/nemo/megatron-bridge/0.1.0/nemo2-migration-guide.html)：Core基础与配置差异。

## 40.10 附录：代码与真实输出

`INFRA_RUN_MEGATRON=1 INFRA_EXERCISE_DEVICES=0,1 python scripts/run_exercises.py 40`。
需兼容Megatron Core及两张GPU；本例按安装版0.13.0rc4写。
不设置opt-in时只打印依赖说明，未执行实验；下面保存的是实际双GPU运行。

<!-- CODE:exercises/05-training/40_megatron_layers.py START -->
```python
"""双 GPU 实际 Megatron Core TP Linear 的前向、梯度与更新对照。"""
from datetime import timedelta
import os
import socket
import subprocess
import sys
import torch
import torch.distributed as dist


def worker(rank,port):
    import megatron.core as core
    from megatron.core import parallel_state
    from megatron.core.model_parallel_config import ModelParallelConfig
    from megatron.core.tensor_parallel import ColumnParallelLinear,RowParallelLinear
    torch.set_num_threads(1); torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32=False
    dist.init_process_group('nccl',init_method=f'tcp://127.0.0.1:{port}',
                            rank=rank,world_size=2,timeout=timedelta(seconds=60))
    parallel_state.initialize_model_parallel(tensor_model_parallel_size=2)
    torch.manual_seed(40)
    x0=torch.randn(5,4); w1=torch.randn(8,4); w2=torch.randn(3,8); target=torch.randn(5,3).cuda()
    config=ModelParallelConfig(tensor_model_parallel_size=2,use_cpu_initialization=True,
                               params_dtype=torch.float32,gradient_accumulation_fusion=False,
                               sequence_parallel=False)
    col=ColumnParallelLinear(4,8,config=config,init_method=torch.nn.init.normal_,bias=False,gather_output=False).cuda()
    row=RowParallelLinear(8,3,config=config,init_method=torch.nn.init.normal_,bias=False,
                          input_is_parallel=True,skip_bias_add=False).cuda()
    with torch.no_grad():
        col.weight.copy_(w1[rank*4:(rank+1)*4]); row.weight.copy_(w2[:,rank*4:(rank+1)*4])
    x=x0.cuda().requires_grad_(True); xr=x0.cuda().requires_grad_(True)
    ref1=w1.cuda().requires_grad_(True); ref2=w2.cuda().requires_grad_(True)
    hidden,_=col(x); output,_=row(torch.nn.functional.gelu(hidden))
    expected=torch.nn.functional.linear(torch.nn.functional.gelu(torch.nn.functional.linear(xr,ref1)),ref2)
    torch.testing.assert_close(output,expected,rtol=1e-5,atol=1e-5)
    (output-target).square().mean().backward(); (expected-target).square().mean().backward()
    pairs=[(x.grad,xr.grad),(col.weight.grad,ref1.grad[rank*4:(rank+1)*4]),
           (row.weight.grad,ref2.grad[:,rank*4:(rank+1)*4])]
    for a,b in pairs: torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-5)
    error=max((a-b).abs().max().item() for a,b in pairs)
    parameters=list(col.parameters())+list(row.parameters())
    torch.optim.SGD(parameters,lr=0.01).step()
    torch.optim.SGD([ref1,ref2],lr=0.01).step()
    torch.testing.assert_close(col.weight,ref1[rank*4:(rank+1)*4],rtol=1e-5,atol=1e-5)
    torch.testing.assert_close(row.weight,ref2[:,rank*4:(rank+1)*4],rtol=1e-5,atol=1e-5)
    print(f'rank={rank}, core={core.__version__}, col_weight={tuple(col.weight.shape)}, row_weight={tuple(row.weight.shape)}, grad_max_error={error:.3e}; forward and SGD step passed',flush=True)
    parallel_state.destroy_model_parallel(); dist.destroy_process_group()


def main():
    if len(sys.argv)>1 and sys.argv[1]=='--worker':
        worker(int(sys.argv[2]),int(sys.argv[3])); return
    if os.environ.get('INFRA_RUN_MEGATRON','0')!='1':
        print('Optional actual Megatron TP: set INFRA_RUN_MEGATRON=1 and expose two GPUs; no experiment executed')
        return
    if torch.cuda.device_count()<2: raise RuntimeError('requires two visible GPUs')
    with socket.socket() as probe:
        probe.bind(('127.0.0.1',0)); port=probe.getsockname()[1]
    print(f'torch={torch.__version__}; actual Megatron Core TP2, NCCL, FP32; no performance benchmark',flush=True)
    children=[subprocess.Popen([sys.executable,__file__,'--worker',str(rank),str(port)]) for rank in range(2)]
    statuses=[child.wait() for child in children]
    if statuses!=[0,0]: raise RuntimeError(f'worker exit={statuses}')
    print('仅验证安装版的两个 TP Linear；无完整 Megatron/DeepSpeed/torchtitan/NeMo 训练或性能排名。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/05-training/40_megatron_layers.py END -->

<!-- OUTPUT:exercises/05-training/outputs/40_megatron_layers.txt START -->
```text
torch=2.8.0a0+5228986c39.nv25.05; actual Megatron Core TP2, NCCL, FP32; no performance benchmark
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
rank=1, core=0.13.0rc4, col_weight=(4, 4), row_weight=(3, 4), grad_max_error=4.768e-07; forward and SGD step passed
rank=0, core=0.13.0rc4, col_weight=(4, 4), row_weight=(3, 4), grad_max_error=4.768e-07; forward and SGD step passed
仅验证安装版的两个 TP Linear；无完整 Megatron/DeepSpeed/torchtitan/NeMo 训练或性能排名。
```
<!-- OUTPUT:exercises/05-training/outputs/40_megatron_layers.txt END -->
