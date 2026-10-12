# 第 37 章 分布式 checkpoint：可加载，不等于可继续同一条训练轨迹

> 目标：验证完整状态恢复与 DCP 分片读写，分清快照、提交完成和弹性重分片。

## 37.1 权重文件只解决一部分问题

训练 checkpoint[^ckpt] 的内容由恢复目标决定。
继续训练常需模型参数/缓冲、优化器、scheduler、实际更新计数、精度状态、RNG 与数据位置。[1]
model 的 train/eval 模式、数据版本、tokenizer、配置和并行布局也应明确。
“重新加载权重后能推理”不是训练恢复的充分条件。

| 状态 | 缺失可能造成的变化 |
|---|---|
| Adam moment / step | 即使参数相同，下一步更新不同 |
| scheduler / 更新计数 | 后续学习率和训练预算改变 |
| torch / Python / 数据相关 RNG | dropout、增强、采样次序改变 |
| 数据 cursor / shuffle 状态 | 重复或跳过样本 |
| scaler / FP8 recipe 状态 | 数值范围与跳步行为变化 |
| 参数与 buffer 结构、版本 | 加载失败或语义不匹配 |

## 37.2 真机：后续轨迹是更强的检查

CPU float64、小 MLP 含 Dropout，Adam、StepLR、torch/Python RNG 和固定数据 cursor。
训练3步后同步序列化到 BytesIO，继续5步为真源，再创建新对象恢复同一快照。
**恢复后的5个 loss 与最终参数严格一致**，不只在加载时比较权重。
构造对象会消耗 RNG，因此代码在对象创建与 state 载入后才恢复 RNG。

只省略 Adam 状态、其他恢复条件相同时，最终参数最大差为0.035008，后续 loss 不再相同。
这条反例说明 optimizer state 是训练轨迹的一部分。
实验没有 CUDA、多源数据、AMP/FP8、磁盘故障或跨版本；严格一致的范围限于本次 CPU 配置。

## 37.3 快照必须是同一个训练边界

`model.state_dict()` 的 tensor 仍可引用模型存储；实验继续训练后，保存的 live 字典也随参数变化。[1]
同步序列化完成的 bytes 则保持快照内容。
异步保存不能拿仍会被修改的对象，假设后台会自动得到同一时刻的状态。
模型、optimizer、数据和计数也必须来自同一更新边界，部分旧、部分新的状态难以解释。

```mermaid
flowchart LR
    B["一致训练边界"] --> S["快照 / staging"] --> W["写数据与 metadata"]
    W --> V["确认保存结果"] --> C["标记本版本可恢复"]
    S --> T["允许继续训练：按 staging 契约"]
```

图中的“标记可恢复”是应用层提交设计，需匹配存储系统；不是所有存储都有相同原子操作。
调用返回 future 不等于持久写入已成功。PyTorch 2.8 DCP `async_save` 有 staging 和异步保存阶段，
应检查对应完成结果；并发快照还增加主机内存压力。[2][3]
本章未运行 async_save，不给异步停顿或持久性数字。

## 37.4 真机：实际 DCP 分片保存与完整布局读取

另一个练习用两个 CPU/Gloo 进程，DTensor `Shard(0)` 保存8元素的一维张量。[2]
rank0 持有0/1/2/3，rank1持有104/105/106/107。
调用 DCP save 后将本地内容置零，再 DCP load，各 rank 分片严格恢复。
两个 worker 正常退出后，单进程以普通完整 tensor 作为目标，用 `no_dist=True` 实际读入：

```text
[0.0, 1.0, 2.0, 3.0, 104.0, 105.0, 106.0, 107.0]
```

这验证保存分片到完整目标布局的读取，确实执行了 DCP，不是手动拼接输出。
DCP 利用 metadata 和读取目标组织重分片；load 前目标存储及 key 要符合 API 契约。[2]
本例每次建新目录，并保留产物在 `.exercise-artifacts/37-dcp/`，二进制不提交进仓库。

**它没有验证完整训练的2 rank→1 rank弹性恢复**：只保存一个参数样式张量，
未保存分片 optimizer、数据 cursor 或 RNG。前一个实验的完整训练轨迹检查也没有变更 world size。
两项结果不能拼成“已验证任意拓扑的训练无缝恢复”。

## 37.5 故障恢复与 straggler 的工程边界

自动恢复应选择已确认完成且兼容的版本，而不是只选编号最大的目录。
应用层可记录状态清单、shape/dtype、配置/数据版本及完整性校验，并在恢复后检查训练进度。
以下是验收设计建议，本章未做故障注入：

| 条件 | 要验证的行为 |
|---|---|
| 某 shard 未完成 | 不把该版本当完整快照 |
| 返回异步保存错误 | 向上暴露错误，保留上一可恢复版本 |
| optimizer 或数据状态不匹配 | 明确拒绝或声明采用新的训练轨迹 |
| world size / 并行布局改变 | 参数与 optimizer 重分片，并重新核对数据/归约分母 |
| 个别 rank 慢 | 用各 rank 阶段耗时区分计算、IO 和 collective 等待 |

checkpoint 的恢复能力不会消除通信 straggler；collective 等待可能是上游某 rank 晚到。
变更 world size 也可能改变 batch、归约顺序和 RNG 分配，因此不能无条件要求 bitwise 轨迹相同。
频率选择需要 checkpoint 成本、恢复成本与实际故障分布，本章不提供集群经验常数。

## 37.6 思考题

1. 加载时权重相同为什么不足以证明训练恢复正确？
2. 异步保存为什么要区分快照完成和写入完成？
3. 本章 DCP 完整 tensor 读取能否证明弹性训练恢复？

> 📖 **参考答案**：[Q1](../../qa/37-checkpoint-qa.md#q1) · [Q2](../../qa/37-checkpoint-qa.md#q2) · [Q3](../../qa/37-checkpoint-qa.md#q3)

[^ckpt]: [Training Checkpoint / DCP](../../glossary.md#training-checkpoint)。

## 37.7 一手资料

查阅日期：2026-10-12。DCP 实验采用本机 torch2.8构建，跨版本兼容性不作保证。

1. [Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)：训练状态和 live state_dict；当日教程版2.14只作概念导读。
2. [PyTorch 2.8 DCP](https://docs.pytorch.org/docs/2.8/distributed.checkpoint.html)：分片、load目标和 async_save契约，与实验交叉核对。
3. [Asynchronous DCP recipe](https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html)：staging/完成与主机内存；本章未运行新版教程接口。

## 37.8 附录：完整状态恢复代码与输出

本书目录运行 `python scripts/run_exercises.py 37`，顺次执行两个练习。

<!-- CODE:exercises/05-training/37_resume.py START -->
```python
"""CPU 训练状态序列化到 BytesIO，检查中断恢复的后续轨迹。"""
import io
import random
import torch


def create():
    model=torch.nn.Sequential(torch.nn.Linear(3,16),torch.nn.Tanh(),torch.nn.Dropout(0.3),torch.nn.Linear(16,1)).double()
    optimizer=torch.optim.Adam(model.parameters(),lr=0.01)
    scheduler=torch.optim.lr_scheduler.StepLR(optimizer,step_size=2,gamma=0.8)
    return model,optimizer,scheduler


def advance(objects,cursor,x,target,steps):
    model,optimizer,scheduler=objects
    losses=[]
    for _ in range(steps):
        indices=torch.tensor([(cursor+i)%len(x) for i in range(3)])
        cursor+=3; jitter=0.01*random.random()
        optimizer.zero_grad(set_to_none=True)
        loss=(model(x[indices])-target[indices]-jitter).square().mean()
        loss.backward(); optimizer.step(); scheduler.step(); losses.append(loss.item())
    return cursor,losses


def restore(blob,optimizer_state=True):
    saved=torch.load(io.BytesIO(blob),weights_only=True)
    objects=create(); model,optimizer,scheduler=objects
    model.load_state_dict(saved['model'])
    if optimizer_state: optimizer.load_state_dict(saved['optimizer'])
    scheduler.load_state_dict(saved['scheduler'])
    # 模型构造消耗 RNG，因此恢复放在对象创建/载入之后。
    torch.set_rng_state(saved['torch_rng']); random.setstate(saved['python_rng'])
    return objects,saved['cursor']


def main():
    torch.set_num_threads(1); torch.manual_seed(37); random.seed(37)
    generator=torch.Generator().manual_seed(370)
    x=torch.randn(12,3,dtype=torch.float64,generator=generator)
    target=torch.randn(12,1,dtype=torch.float64,generator=generator)
    original=create(); cursor,_=advance(original,0,x,target,3)
    model,optimizer,scheduler=original
    live=model.state_dict()  # 浅快照：其中 tensor 仍引用模型存储。
    before={name:value.clone() for name,value in live.items()}
    buffer=io.BytesIO()
    torch.save({'model':live,'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),
                'torch_rng':torch.get_rng_state(),'python_rng':random.getstate(),'cursor':cursor},buffer)
    blob=buffer.getvalue()
    final_cursor,truth_losses=advance(original,cursor,x,target,5)
    assert any(not torch.equal(live[name],before[name]) for name in live)
    resumed,resumed_cursor=restore(blob)
    resumed_cursor,losses=advance(resumed,resumed_cursor,x,target,5)
    assert final_cursor==resumed_cursor and losses==truth_losses
    for a,b in zip(model.parameters(),resumed[0].parameters()):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    bad,bad_cursor=restore(blob,optimizer_state=False)
    _,bad_losses=advance(bad,bad_cursor,x,target,5)
    error=max((a-b).abs().max().item() for a,b in zip(model.parameters(),bad[0].parameters()))
    assert error>1e-6 and bad_losses!=truth_losses
    print(f'CPU float64; serialized_bytes={len(blob)}; snapshot_after_steps=3; replay_steps=5')
    print('model + Adam + scheduler + torch/Python RNG + data cursor: subsequent losses and final weights match exactly')
    print(f'without optimizer moments: final weight max_abs_error={error:.6f}; trajectory differs')
    print('live state_dict tensors changed during continued training; serialized snapshot stayed stable')
    print('BytesIO 恢复验证：不测磁盘持久性、故障注入、多机或弹性。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/05-training/37_resume.py END -->

<!-- OUTPUT:exercises/05-training/outputs/37_resume.txt START -->
```text
CPU float64; serialized_bytes=16560; snapshot_after_steps=3; replay_steps=5
model + Adam + scheduler + torch/Python RNG + data cursor: subsequent losses and final weights match exactly
without optimizer moments: final weight max_abs_error=0.035008; trajectory differs
live state_dict tensors changed during continued training; serialized snapshot stayed stable
BytesIO 恢复验证：不测磁盘持久性、故障注入、多机或弹性。
```
<!-- OUTPUT:exercises/05-training/outputs/37_resume.txt END -->

## 37.9 附录：DCP 代码与输出

<!-- CODE:exercises/05-training/37_distributed_checkpoint.py START -->
```python
"""两个 CPU/Gloo rank 实际保存 DTensor 分片，再以完整 CPU tensor 读取。

每次使用新目录并保留产物；不覆盖或清理已有 checkpoint。
"""
from datetime import timedelta
from pathlib import Path
import socket
import subprocess
import sys
import uuid
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Shard


def worker(rank,port,directory):
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method=f'tcp://127.0.0.1:{port}',
                            rank=rank,world_size=2,timeout=timedelta(seconds=60))
    mesh=DeviceMesh('cpu',[0,1])
    expected=torch.arange(rank*4,(rank+1)*4,dtype=torch.float32)+rank*100
    sharded=DTensor.from_local(expected.clone(),mesh,[Shard(0)],shape=torch.Size([8]),stride=(1,))
    state={'weight':sharded}
    dcp.save(state,checkpoint_id=directory)
    sharded.to_local().zero_()
    dcp.load(state,checkpoint_id=directory)
    torch.testing.assert_close(state['weight'].to_local(),expected,rtol=0,atol=0)
    print(f'rank={rank}: local shard restored exactly',flush=True)
    dist.destroy_process_group()


def main():
    if len(sys.argv)>1 and sys.argv[1]=='--worker':
        worker(int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]); return
    directory=Path('.exercise-artifacts')/'37-dcp'/uuid.uuid4().hex
    directory.mkdir(parents=True,exist_ok=False)
    with socket.socket() as probe:
        probe.bind(('127.0.0.1',0)); port=probe.getsockname()[1]
    print(f'torch={torch.__version__}; DCP save ranks=2, CPU DTensor Shard(0)',flush=True)
    children=[subprocess.Popen([sys.executable,__file__,'--worker',str(rank),str(port),str(directory)]) for rank in range(2)]
    statuses=[child.wait() for child in children]
    if statuses!=[0,0]: raise RuntimeError(f'worker exit={statuses}')
    # no_dist 完整张量作为不同布局的读取目标，实际读取两个保存分片。
    target={'weight':torch.empty(8)}
    dcp.load(target,checkpoint_id=str(directory),no_dist=True)
    expected=torch.tensor([0.,1.,2.,3.,104.,105.,106.,107.])
    torch.testing.assert_close(target['weight'],expected,rtol=0,atol=0)
    print(f'single-process full tensor restored={target["weight"].tolist()}')
    print('实际 DCP 分片保存/本地恢复/完整布局读取通过；非完整训练的弹性恢复。')
    print('产物保留在 .exercise-artifacts/37-dcp/ 的新子目录，不覆盖或清理旧产物。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/05-training/37_distributed_checkpoint.py END -->

<!-- OUTPUT:exercises/05-training/outputs/37_distributed_checkpoint.txt START -->
```text
torch=2.8.0a0+5228986c39.nv25.05; DCP save ranks=2, CPU DTensor Shard(0)
[Gloo] Rank 1 is connected to 1 peer ranks. Expected number of connected peer ranks is : 1
[Gloo] Rank 0 is connected to 1 peer ranks. Expected number of connected peer ranks is : 1
[Gloo] Rank 0 is connected to 1 peer ranks. Expected number of connected peer ranks is : 1
[Gloo] Rank 1 is connected to 1 peer ranks. Expected number of connected peer ranks is : 1
rank=1: local shard restored exactly
rank=0: local shard restored exactly
single-process full tensor restored=[0.0, 1.0, 2.0, 3.0, 104.0, 105.0, 106.0, 107.0]
实际 DCP 分片保存/本地恢复/完整布局读取通过；非完整训练的弹性恢复。
产物保留在 .exercise-artifacts/37-dcp/ 的新子目录，不覆盖或清理旧产物。
```
<!-- OUTPUT:exercises/05-training/outputs/37_distributed_checkpoint.txt END -->
