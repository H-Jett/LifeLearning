# 第 43 章 端到端训练综合项目：一步一项，组合重新测

> 目标：运行一个可训练attention block，逐项切换SDPA与编译，比较完整训练步，并检查优化路径恢复。

## 43.1 先把实验目标固定

随机向量输入 `[B=4,S=128,D=128]`，4头，每头32维。
模型为pre-norm causal attention、输出投影和残差，再接LayerNorm/两层GELU FFN/残差。
目标是随机向量mean MSE；FP32参数、BF16 autocast、SGD、无dropout。
它是真实前向/反向/更新，但没有tokenizer或语言模型训练质量含义。

按三种模式逐项实验：

| 模式 | attention | 模型执行 |
|---|---|---|
| 基线 | 强制SDPA math | eager |
| 变更一 | 强制SDPA flash | eager |
| 变更二 | 同一flash选择 | torch.compile模型，optimizer仍eager |

每种模式重新使用相同初始化、输入、目标和学习率。
BF16 math为对照，不是无限精度真源。先检查输出、梯度和一步更新，再进入计时。

## 43.2 选择backend，还要观察实际执行

PyTorch `scaled_dot_product_attention` 可按输入选择实现，`sdpa_kernel` 可以限定backend。[1][2]
本章强制选择，若硬件/输入不支持，不静默改称flash成功。
profiler实际记录：math模式出现math算子；flash模式与compiled模式出现flash前后向算子。
这与配置一起支持实际backend路径，不能单凭模型中写了“SDPA”就判定执行flash。

本例方形因果attention，`dropout_p=0.0`。
非方形query/KV、mask格式、GQA和dropout有其他约束，改变输入后需重新验证。[1]
本章调用PyTorch集成的flash路径，不宣称复现或比较所有FlashAttention论文版本。

```mermaid
flowchart LR
    C["同一初值/输入/目标"] --> R["math对照"]
    C --> F["flash对照"] --> P["profile实际backend"]
    F --> K["增加compile"] --> V["再次核对误差与backend"]
    P --> T["完整step计时"]
    V --> T --> S["保存/恢复优化路径"]
```

## 43.3 正确性与恢复的实测

相对L2按差值范数除math对照范数，首次相同状态的训练步：

| 模式 | 输出relL2 | 梯度relL2 | 更新后参数relL2 |
|---|---:|---:|---:|
| flash eager | 0.0005670 | 0.0022639 | 1.921e−8 |
| flash compile | 0.0006197 | 0.0023734 | 1.998e−8 |

有限梯度、输出/梯度/更新的代码容差均通过。
这些是当前随机batch的数值检查，不是对真实任务质量的容差承诺。

编译模式完成计时后，将原模型state、SGD state、CPU/CUDA RNG序列化到BytesIO，
继续同一固定batch两步为真源；创建新模型与optimizer、载入状态、重新编译后也执行两步。
最终参数容差内对齐，本次最大绝对差0。
模型无随机前向、固定batch，因此不把保存RNG称为实际dropout/数据游标恢复测试。
没有scheduler、scaler、FP8状态、磁盘持久性或分布式checkpoint；第37章的完整状态要求仍适用。

## 43.4 完整训练步测量

RTX5090，torch `2.8.0a0+5228986c39.nv25.05`。
正确性与profile阶段排除；预热8步，再5组各20个前向、反向和SGD step，组前后同步。
表是wall中位数与5组最大peak allocated；输入/目标已在GPU，不含IO或H2D。

| 模式 | ms/step | 步前allocated中位数，MiB | peak allocated，MiB |
|---|---:|---:|---:|
| math eager | 2.0938 | 17.255 | 22.794 |
| flash eager | 1.5555 | 17.255 | 20.523 |
| flash compile | 1.6053 | 17.255 | 20.398 |

flash对这次基线降低了时间与allocated峰值。
**compiled组合的中位数未比flash eager更快**；这不是所有形状/机器上的性能定论，
也不据这点差异宣称编译恒定变慢。它说明优化组合必须复测，不能预先相乘收益。
本例optimizer与Python控制仍eager，编译范围也不等于整个训练作业。[3]

第一次带正确性快照的训练步：math0.414秒、flash0.022秒、flash+compile6.793秒。
这些包含首次算子/编译初始化、前后向和CPU快照，不是纯编译时间；缓存状态也未清空。
短任务要计入首次成本，稳态表不能替代整个运行的总时间。

## 43.5 为什么没有填“大模型MFU”

这里未训练大模型，没有核实并采用对应精度dense peak分母，未统计完整模型有用FLOPs。
因此报告ms/step和显存，保留第38章的MFU统计纪律。
跑通一个BF16 block也不能证明长期稳定、收敛或任意batch/序列长度支持。

## 43.6 继续加入并行与FP8时怎样推进

第35章已实际执行TE FP8 Linear，第40章已实际执行双GPU Megatron TP。
这些是分别成立的实验，**本项目没有把它们组合起来训练**。
组合时先确认以下责任，再重复输出、梯度、更新、恢复与时间线检查：

| 增加机制 | 需要重新核对 |
|---|---|
| DP/梯度积累 | 全局目标分母、有效token权重与更新边界 |
| TP/PP/CP | 形状布局、通信自动微分、随机性与并行组 |
| FP8 | recipe、scale/amax、模型/硬件支持、编译兼容与恢复 |
| 重计算/offload | 函数重跑语义、活跃显存、传输依赖和吞吐 |
| 集群/异步checkpoint | 保存完成、完整状态、rank等待与恢复后的目标 |

先小规模同目标验证，再扩大负载和运行时间；最终比较达到同一质量目标的时间/成本。
这张表是扩展路线，不是未经执行的组合性能结果。

## 43.7 思考题

1. 为什么backend配置和profiler都需要核查？
2. flash更快而加入compile未继续变快，实验应该怎样报告？
3. 本次BytesIO恢复验证包含哪些边界，没有覆盖什么？

> 📖 **参考答案**：[Q1](../../qa/43-training-project-qa.md#q1) · [Q2](../../qa/43-training-project-qa.md#q2) · [Q3](../../qa/43-training-project-qa.md#q3)

## 43.8 一手资料

查阅日期：2026-10-12。

1. [PyTorch2.8 SDPA](https://docs.pytorch.org/docs/2.8/generated/torch.nn.functional.scaled_dot_product_attention.html)：backend、数值差异和输入限制。
2. [sdpa_kernel](https://docs.pytorch.org/docs/2.8/generated/torch.nn.attention.sdpa_kernel.html)：强制选择，与实际profile交叉核对。
3. [torch.compile](https://docs.pytorch.org/docs/2.8/generated/torch.compile.html)：编译模型范围与模式。
4. [Saving/Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)：状态快照；本例实际恢复范围已单列。

## 43.9 附录：代码与真实输出

本书目录运行 `python scripts/run_exercises.py 43`，需CUDA与本机支持的Flash SDPA。
首次compile耗时会随cache变化，无外部模型下载。

<!-- CODE:exercises/06-capstone/43_training_project.py START -->
```python
"""真实小attention block训练：BF16 math/flash/compile对照与优化路径恢复。

单GPU、随机向量MSE、SGD；不报告大模型MFU，不把分布式/FP8单项结果当组合收益。
"""
import io
import statistics
import time
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1=torch.nn.LayerNorm(128); self.qkv=torch.nn.Linear(128,384)
        self.projection=torch.nn.Linear(128,128); self.norm2=torch.nn.LayerNorm(128)
        self.ffn=torch.nn.Sequential(torch.nn.Linear(128,256),torch.nn.GELU(),torch.nn.Linear(256,128))
    def forward(self,x):
        b,s,d=x.shape
        q,k,v=self.qkv(self.norm1(x)).reshape(b,s,3,4,32).unbind(2)
        q,k,v=[z.transpose(1,2) for z in (q,k,v)]
        attention=torch.nn.functional.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0.0)
        h=x+self.projection(attention.transpose(1,2).reshape(b,s,d))
        return h+self.ffn(self.norm2(h))


def step(model,optimizer,x,target,backend,verify=False):
    optimizer.zero_grad(set_to_none=True)
    with sdpa_kernel(backend),torch.autocast('cuda',dtype=torch.bfloat16):
        output=model(x); loss=(output-target).square().mean()
    loss.backward()
    if verify:
        gradients=torch.cat([p.grad.flatten() for p in model.parameters()]).detach().cpu()
        assert torch.isfinite(gradients).all()
    optimizer.step()
    if verify:
        weights=torch.cat([p.detach().flatten() for p in model.parameters()]).cpu()
        return output.detach().cpu(),gradients,weights


def run(name,backend,compiled,truth=None):
    torch.manual_seed(43)
    raw=Block().cuda(); model=torch.compile(raw,fullgraph=True,dynamic=False) if compiled else raw
    optimizer=torch.optim.SGD(raw.parameters(),lr=1e-3,foreach=False)
    x=torch.randn(4,128,128,device='cuda'); target=torch.randn_like(x)
    torch.cuda.synchronize(); begin=time.perf_counter()
    checked=step(model,optimizer,x,target,backend,verify=True); torch.cuda.synchronize()
    first_seconds=time.perf_counter()-begin
    if truth is not None:
        errors=[((a.float()-b.float()).norm()/b.float().norm()).item() for a,b in zip(checked,truth)]
        assert all(error<0.02 for error in errors)
        print(f'{name} vs BF16 math: relL2 output/grad/updated weights={errors}')
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as profile:
        step(model,optimizer,x,target,backend); torch.cuda.synchronize()
    operators=sorted({event.key for event in profile.key_averages() if 'scaled_dot_product' in event.key})
    print(f'{name}: observed SDPA operators={operators}')
    for _ in range(8): step(model,optimizer,x,target,backend)
    times=[]; peaks=[]; starts=[]
    for _ in range(5):
        optimizer.zero_grad(set_to_none=True); torch.cuda.synchronize()
        starts.append(torch.cuda.memory_allocated()); torch.cuda.reset_peak_memory_stats()
        begin=time.perf_counter()
        for _ in range(20): step(model,optimizer,x,target,backend)
        torch.cuda.synchronize(); times.append((time.perf_counter()-begin)*1000/20)
        peaks.append(torch.cuda.max_memory_allocated())
    print(f'{name}: first checked train step seconds={first_seconds:.3f}, median wall ms/step={statistics.median(times):.4f}, '
          f'start_allocated_MiB={statistics.median(starts)/2**20:.3f}, peak_allocated_MiB={max(peaks)/2**20:.3f}')
    if compiled:
        buffer=io.BytesIO()
        torch.save({'model':raw.state_dict(),'optimizer':optimizer.state_dict(),
                    'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state()},buffer)
        blob=buffer.getvalue()
        for _ in range(2): step(model,optimizer,x,target,backend)
        expected={k:v.detach().cpu().clone() for k,v in raw.state_dict().items()}
        saved=torch.load(io.BytesIO(blob),map_location='cuda',weights_only=True)
        restored=Block().cuda(); restored.load_state_dict(saved['model'])
        restored_optimizer=torch.optim.SGD(restored.parameters(),lr=1e-3,foreach=False)
        restored_optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['cpu_rng'].cpu()); torch.cuda.set_rng_state(saved['cuda_rng'].cpu())
        restored_model=torch.compile(restored,fullgraph=True,dynamic=False)
        for _ in range(2): step(restored_model,restored_optimizer,x,target,backend)
        maximum=0.0
        for key,value in restored.state_dict().items():
            torch.testing.assert_close(value.cpu(),expected[key],rtol=1e-5,atol=1e-6)
            maximum=max(maximum,(value.cpu()-expected[key]).abs().max().item())
        print(f'optimized path BytesIO restore: next two fixed-batch SGD steps match; max weight error={maximum:.3e}')
    return checked


def main():
    if not torch.cuda.is_available(): raise RuntimeError('requires CUDA with Flash SDPA support')
    torch.backends.cuda.matmul.allow_tf32=False
    print(f'torch={torch.__version__}, GPU={torch.cuda.get_device_name(0)}; B=4 S=128 D=128 H=4; BF16 autocast')
    truth=run('math eager',SDPBackend.MATH,False)
    run('flash eager',SDPBackend.FLASH_ATTENTION,False,truth)
    run('flash compile',SDPBackend.FLASH_ATTENTION,True,truth)
    print('单GPU小block；无真实语言模型数据、质量、分布式/FP8组合、故障持久性或MFU结论。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/06-capstone/43_training_project.py END -->

<!-- OUTPUT:exercises/06-capstone/outputs/43_training_project.txt START -->
```text
torch=2.8.0a0+5228986c39.nv25.05, GPU=NVIDIA GeForce RTX 5090; B=4 S=128 D=128 H=4; BF16 autocast
math eager: observed SDPA operators=['aten::_scaled_dot_product_attention_math', 'aten::scaled_dot_product_attention']
math eager: first checked train step seconds=0.414, median wall ms/step=2.0938, start_allocated_MiB=17.255, peak_allocated_MiB=22.794
flash eager vs BF16 math: relL2 output/grad/updated weights=[0.0005669993697665632, 0.002263882430270314, 1.9211311652611585e-08]
flash eager: observed SDPA operators=['aten::_scaled_dot_product_flash_attention', 'aten::_scaled_dot_product_flash_attention_backward', 'aten::scaled_dot_product_attention']
flash eager: first checked train step seconds=0.022, median wall ms/step=1.5555, start_allocated_MiB=17.255, peak_allocated_MiB=20.523
flash compile vs BF16 math: relL2 output/grad/updated weights=[0.00061967340297997, 0.0023733845446258783, 1.9979557563942762e-08]
flash compile: observed SDPA operators=['aten::_scaled_dot_product_flash_attention', 'aten::_scaled_dot_product_flash_attention_backward']
flash compile: first checked train step seconds=6.793, median wall ms/step=1.6053, start_allocated_MiB=17.255, peak_allocated_MiB=20.398
optimized path BytesIO restore: next two fixed-batch SGD steps match; max weight error=0.000e+00
单GPU小block；无真实语言模型数据、质量、分布式/FP8组合、故障持久性或MFU结论。
```
<!-- OUTPUT:exercises/06-capstone/outputs/43_training_project.txt END -->
