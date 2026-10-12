# 第 34 章 训练显存预算：状态之外，还有活跃工作集

> 目标：手算模型状态，真机比较保存激活、重计算与 CPU 保存张量的显存/时间取舍。

## 34.1 先列对象，再列字节

训练需要参数、梯度、优化器状态、反向所需激活、临时张量及各类工作区。
第 27 章状态分片只覆盖其中一部分。用下面的账目起步，再与峰值观测核对：

```text
peak ≈ persistent_state + max_over_time(live_activations + temporaries + communication + workspaces)
```

`max` 必须按时间取：不能把不同时刻的各项最大值相加后称为真实峰值。
权重共享、view、保存张量重复引用也不能重复计同一存储。
allocated、reserved 与进程总显存是不同口径，第 22 章和 PyTorch 文档说明了差别。[1]

## 34.2 参数、梯度与 Adam 的预算

P 个 FP32 参数，权重 4P B，完整 FP32 梯度 4P B，两个 FP32 moment 共 8P B。
这里合计 16P B，不含 step 标量、临时更新与其他对象。
低精度参数、FP32 master、不同 moment dtype 和分片会改变字节数；逐项查实际 tensor，别背一个总倍数。
Adam 状态可能在首次更新时才建立，因此刚建模型时的显存不能代表训练稳态。

本实验参数总字节 12,607,488，Adam GPU 状态张量字节 25,214,976。
参数+完整梯度+两个 moment 的账面和是 50,429,952 B。
这是对本实验存储的计数，不含输入和实际 allocated 中的其他分配。

## 34.3 激活重计算：少保存，再执行

activation checkpoint[^recompute] 保存边界，反向需要内部结果时重新计算，用额外执行换显存。[2][3]
不是用于故障恢复的训练 checkpoint，也不是停止求梯度。
本章每三个 Linear/Tanh/Dropout block 为一个 checkpoint 段，显式 `use_reentrant=False`。

```mermaid
flowchart LR
    E["普通：前向保存内部结果"] --> EB["反向读取"]
    C["重计算：保存段边界"] --> CF["反向按需重跑"] --> CB["计算梯度"]
    O["CPU 保存：前向搬出"] --> OB["反向搬回后使用"]
```

重跑必须保持函数语义、参数版本与必要随机状态。
默认 checkpoint 的 RNG 处理帮助同种子 dropout 对照；全局可变状态和段内设备迁移会增加正确性风险。[2]
分段还会改变边界保存量、重跑次数和调度，不能把一种小模型结果推广为固定百分比。

## 34.4 Offload：把什么搬出去

CPU 保存激活、CPU 优化器、参数 offload 是不同方案。
本实验 `save_on_cpu(pin_memory=True)` 将该前向上下文中**反向保存的张量**搬到主机，使用时搬回。[4]
其中可能包含算子保存的参数引用，不应简单称为“只搬激活”。
模型参数、梯度和 Adam 状态仍在 GPU，未执行 CPU optimizer 或 ZeRO-Offload。
DeepSpeed 的 ZeRO-Offload 教程描述另一套包含优化器/梯度迁移的训练设计。[5]

offload 把设备容量压力转成主机内存、传输和同步成本。
主机 pinned memory 也有资源成本；异步传输是否隐藏了等待必须看依赖与时间线。
本章未测主机峰值，也没有证明传输与计算有效重叠。

## 34.5 真机：省显存，但增加时间

RTX 5090、FP32、12 个 hidden512 block，输入 `[2048,512]`，Adam `foreach=False`。
每个模式同初值、输入与随机种子；预热并建立优化器状态，再对照 dropout loss、梯度与更新。
七次后续训练步，在步前清梯度并同步，重置 peak；wall 区间覆盖前向、反向、Adam 与末尾同步。
不包含数据加载、模型初始化和正确性快照的 CPU 拷贝。

| 模式 | 步前 allocated 中位数，MiB | 七步最大 peak allocated，MiB | wall 中位数，ms |
|---|---:|---:|---:|
| 普通 eager | 56.320 | 180.321 | 3.678 |
| 重计算 | 56.320 | 99.324 | 6.490 |
| CPU 保存张量 | 56.320 | 83.343 | 8.650 |

两种策略的同种子 loss、所有参数梯度和 Adam 更新都在声明容差内对齐。
本次测量确实降低 peak allocated，但时间增加；这不是所有模型上的恒定比例。
该表没有 reserved/进程总显存、CPU 峰值、分布式通信或实际大模型实验。
优化目标可以是让原本放不下的训练能运行，也可以是提高吞吐；二者需要不同的验收条件。

## 34.6 思考题

1. 为什么刚创建 Adam 时的显存不足以代表稳态？
2. 重计算为什么要检查 RNG 和参数版本？
3. 本章 CPU 保存张量为什么不能称为 ZeRO-Offload 实测？

> 📖 **参考答案**：[Q1](../../qa/34-training-memory-qa.md#q1) · [Q2](../../qa/34-training-memory-qa.md#q2) · [Q3](../../qa/34-training-memory-qa.md#q3)

[^recompute]: [Activation Checkpointing](../../glossary.md#activation-checkpointing)。

## 34.7 一手资料

查阅日期：2026-10-12，API 固定到 PyTorch 2.8。

1. [CUDA memory management](https://docs.pytorch.org/docs/2.8/notes/cuda.html#memory-management)：allocated/reserved。
2. [torch.utils.checkpoint](https://docs.pytorch.org/docs/2.8/checkpoint.html)：重计算、RNG 与接口约束。
3. [Training Deep Nets with Sublinear Memory Cost](https://arxiv.org/abs/1604.06174)：重计算的计算/内存取舍，交叉核对机制。
4. [save_on_cpu](https://docs.pytorch.org/docs/2.8/autograd.html#torch.autograd.graph.save_on_cpu)：保存张量与搬回语义。
5. [ZeRO-Offload](https://www.deepspeed.ai/tutorials/zero-offload/)：另一种 offload 设计，本章未运行。

## 34.8 附录：代码与真实输出

本书目录运行 `python scripts/run_exercises.py 34`，需要 CUDA；小模型无需下载权重。

<!-- CODE:exercises/05-training/34_training_memory.py START -->
```python
"""真实 GPU 训练：常规、activation checkpoint、保存张量到 CPU。

小 MLP + Adam，不是大模型/ZeRO-offload；wall 时间包含传输和同步，不含数据加载。
"""
from contextlib import nullcontext
import statistics
import time
import torch
from torch.utils.checkpoint import checkpoint


def run(mode):
    torch.manual_seed(34)
    blocks = torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Linear(512,512), torch.nn.Tanh(),
                                                     torch.nn.Dropout(0.1)) for _ in range(12)]).cuda()
    optimizer = torch.optim.Adam(blocks.parameters(), lr=1e-3, foreach=False)
    x = torch.randn(2048,512,device='cuda')

    def forward():
        h=x
        for start in range(0,12,3):
            def segment(value, start=start):
                for block in blocks[start:start+3]: value=block(value)
                return value
            h=checkpoint(segment,h,use_reentrant=False) if mode=='checkpoint' else segment(h)
        return h.square().mean()

    def step(seed, verify=False):
        optimizer.zero_grad(set_to_none=True)
        torch.manual_seed(seed)
        context=torch.autograd.graph.save_on_cpu(pin_memory=True) if mode=='save_on_cpu' else nullcontext()
        with context:
            loss=forward()
        loss.backward()
        gradients=[p.grad.detach().cpu().clone() for p in blocks.parameters()] if verify else None
        optimizer.step()
        if verify:
            return loss.item(), gradients, [p.detach().cpu().clone() for p in blocks.parameters()]

    step(100)  # 分配 Adam 状态并预热，每个模式使用相同种子/初值。
    verified=step(200,verify=True)
    parameter_bytes=sum(p.numel()*p.element_size() for p in blocks.parameters())
    optim_gpu_bytes=sum(v.numel()*v.element_size() for state in optimizer.state.values()
                        for v in state.values() if isinstance(v,torch.Tensor) and v.is_cuda)
    times=[]; peaks=[]; starts=[]
    for trial in range(7):
        optimizer.zero_grad(set_to_none=True); torch.cuda.synchronize()
        starts.append(torch.cuda.memory_allocated())
        torch.cuda.reset_peak_memory_stats()
        begin=time.perf_counter(); step(300+trial); torch.cuda.synchronize()
        times.append((time.perf_counter()-begin)*1000)
        peaks.append(torch.cuda.max_memory_allocated())
    print(f'{mode}: param_bytes={parameter_bytes}, optimizer_GPU_tensor_bytes={optim_gpu_bytes}, '
          f'start_allocated_MiB={statistics.median(starts)/2**20:.3f}, '
          f'peak_allocated_MiB={max(peaks)/2**20:.3f}, median_wall_ms={statistics.median(times):.3f}')
    return verified


def main():
    if not torch.cuda.is_available(): raise RuntimeError('requires CUDA')
    torch.backends.cuda.matmul.allow_tf32=False
    print(f'torch={torch.__version__}, GPU={torch.cuda.get_device_name(0)}, dtype=float32')
    truth=run('eager')
    for mode in ('checkpoint','save_on_cpu'):
        actual=run(mode)
        torch.testing.assert_close(torch.tensor(actual[0]),torch.tensor(truth[0]),rtol=1e-5,atol=1e-7)
        for a,b in zip(actual[1]+actual[2],truth[1]+truth[2]):
            torch.testing.assert_close(a,b,rtol=1e-4,atol=1e-7)
        print(f'{mode}: same-seed dropout loss, gradients and Adam update match eager')
    print('峰值为 PyTorch allocated，非进程总显存；CPU 主机占用未测。没有分布式/offloaded optimizer。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/05-training/34_training_memory.py END -->

<!-- OUTPUT:exercises/05-training/outputs/34_training_memory.txt START -->
```text
torch=2.8.0a0+5228986c39.nv25.05, GPU=NVIDIA GeForce RTX 5090, dtype=float32
eager: param_bytes=12607488, optimizer_GPU_tensor_bytes=25214976, start_allocated_MiB=56.320, peak_allocated_MiB=180.321, median_wall_ms=3.678
checkpoint: param_bytes=12607488, optimizer_GPU_tensor_bytes=25214976, start_allocated_MiB=56.320, peak_allocated_MiB=99.324, median_wall_ms=6.490
checkpoint: same-seed dropout loss, gradients and Adam update match eager
save_on_cpu: param_bytes=12607488, optimizer_GPU_tensor_bytes=25214976, start_allocated_MiB=56.320, peak_allocated_MiB=83.343, median_wall_ms=8.650
save_on_cpu: same-seed dropout loss, gradients and Adam update match eager
峰值为 PyTorch allocated，非进程总显存；CPU 主机占用未测。没有分布式/offloaded optimizer。
```
<!-- OUTPUT:exercises/05-training/outputs/34_training_memory.txt END -->
