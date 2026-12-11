# 第22章 · MFU与性能剖析

图像token增加时，即使每秒图片数下降，“每秒token数”也可能上升。先明确工作量和目标，才能解释训练性能；一个更大的吞吐数字不一定表示同一任务更快完成。

## 22.1 多模态算量要分段

把每个优化器步的主要模型算量拆成视觉塔、连接器、语言部分：各自用实际shape记账，最后相加。矩阵乘`[m,k] × [k,n]`按`2mkn`计，一次乘加记2 FLOPs；attention两个矩阵乘还需要query与key长度。动态分辨率、帧数和连接器压缩会同时改变多个shape。

纯文本常用的`6 × 参数量 × token数`是稠密可训练矩阵层的粗略估算，不能将全VLM参数量乘LLM序列长：视觉塔读另一条序列；冻结层没有权重梯度，是否仍需要输入梯度由图决定；attention还包含长度平方项，MoE需要按激活专家和路由记账。

本练习的视觉部分是patch=8的Conv2d，输出32维，经32→64连接器，接4个可学习文本位置，再经一个单头因果attention、64→128→64 MLP及64→16输出头。像素不求梯度：视觉conv训练只需前向及权重梯度；冻结后只需前向，并省去连接器的输入梯度。语言部分输入依然求梯度。

脚本的账本仅计算conv、线性、attention矩阵乘加；未计bias、tanh/GELU、softmax和优化器等。前向账本为`F_v+F_c+F_l`，本图的主要训练算量为`2F_v+3F_c+3F_l`，冻结视觉后为`F_v+2F_c+3F_l`。这是**该计算图**的推导，不能把每层固定乘3当作所有冻结方案的规则。

## 22.2 MFU需要可信的分子和分母

PaLM论文定义MFU[^mfu]时，将模型必需的前向与反向计算同重算区分；重算增加硬件工作，不应把它当成新增有用模型工作来提高MFU。

若约定每步模型必需算量为`F_step`，测得整步时间`t_step`，设备总理论峰值为`P_total`，可写`MFU = F_step / (t_step × P_total)`。对变长VLM，应将测量窗口内各步的算量相加，再除同一窗口的时间和峰值，不用一条“典型图像”替代整个分布。

报告前需明确：算量是否含attention、冻结路径、视觉分支；计数按真实token还是padding；时间是否含数据等待、通信、更新；峰值按什么dtype、硬件、稀疏性和时钟。稠密FP32任务不能随意除以宣传中的稀疏FP8峰值。硬件峰值与执行路径未核实时，先报告明确范围的工作率，不编一个MFU百分比。

## 22.3 真机：token/秒可能误导

RTX 5090，FP32、eager稠密attention、batch=2、SGD、随机小模型，数据已在GPU。先预热5步，再以5组各20步测host wall time，每组前后同步GPU，输出单步中位时间。各配置独立训练，不作语义质量对比。

| 边长 | 冻结视觉 | LLM长度/样本 | 步耗时 ms | 图片/秒 | LLM token/秒 | 主要模型 GFLOP/秒 |
|---|---|---:|---:|---:|---:|---:|
| 32 | 否 | 20 | 1.838 | 1087.9 | 21758.9 | 5.388 |
| 64 | 否 | 68 | 1.746 | 1145.5 | 77892.4 | 22.563 |
| 128 | 否 | 260 | 2.040 | 980.2 | 254854.5 | 111.812 |
| 128 | 是 | 260 | 1.897 | 1054.4 | 274153.1 | 115.856 |

每步都只监督4个答案位置；图片任务和序列长一起改变。128边长的token/秒更高，并没有使同样数量图片更快处理。32/64边长时算量差异明显而步时间相近，提示小模型可能受固定开销影响；这是待进一步profile验证的解释，不能单凭表格断言GPU已算满或某CPU调用就是唯一瓶颈。

最后一列是按受限账本除实测时间的工作率，不是硬件实际执行的全部FLOP，也没有除硬件峰值。本章不报MFU数字。

## 22.4 Profiler用于解释，计时用于比较

64边长配置的主要前向算量为13,656,064 FLOPs，真实PyTorch profiler记录的conv2d、mm、addmm、bmm计数也为13,656,064，脚本断言两者相等。它交叉验证了本模型的前向矩阵账本，**没有验证全部反向与硬件执行算量**。

PyTorch `with_flops`按部分算子的shape公式估算，不是通用硬件计数器。融合kernel或其他算子可能没有对应计数，不能看到FLOPs为0就认为没有计算。记录shape和自定义`vision/connector/language`范围，可以将热点映射回模块。

输出中的CPU范围与CUDA范围同名但类型不同；CPU范围附带的device时间与CUDA范围时间也不是同一字段语义。它们是inclusive统计，不能全部相加当整步wall time。profiler采集本身有开销，本章在独立段采集，没有混进上表计时。这里没有导出trace或复现通信瓶颈。

```mermaid
flowchart LR
    S[固定shape、监督量与质量协议] --> T[同步整步计时]
    T --> P[短窗口profile解释热点]
    P --> O[针对热点改一项]
    O --> V[复核梯度、质量及同口径计时]
    V --> S
```

实际训练还要把数据等待、H2D、跨rank等待和重算放进时间线。优化之后按相同数据/分辨率/监督量检查输出、梯度和评测，再比较步时间；提高batch、改变packing或截断序列时，任务覆盖和全局loss分母也要重新核对。

## 22.5 思考题

1. 多模态训练为什么不能直接用总参数量乘LLM token数估算全部算量？
2. checkpoint增加重算，为什么不应因此宣称MFU分子提高？
3. profiler前向计数与账本一致，为什么还不能宣布测得硬件MFU？

> 📖 **参考答案**：[Q1](../../qa/22-mfu-profiling-qa.md#q1) · [Q2](../../qa/22-mfu-profiling-qa.md#q2) · [Q3](../../qa/22-mfu-profiling-qa.md#q3)

## 22.6 参考资料

查阅日期：2026-10-13。

- [PaLM论文，§4.1与附录B](https://arxiv.org/pdf/2204.02311)：MFU定义、必需算量与重算；不引用榜单性能数字。
- [PyTorch 2.8 profiler](https://docs.pytorch.org/docs/2.8/profiler.html)：活动、shape与受限FLOPs估算。
- [PyTorch 2.8 CUDA语义](https://docs.pytorch.org/docs/2.8/notes/cuda.html)：异步执行与同步计时。实测运行构建详见日志。

[^mfu]: [MFU](../../glossary.md#mfu)。

## 附录：代码与真实输出

<!-- CODE:exercises/04-training-engineering/22_profiling.py START -->
```python
"""tiny VLM形状账本、真实GPU整步计时与profiler覆盖；不报硬件MFU。"""
import statistics
import time
import torch
from torch import nn
from torch.nn import functional as F
from torch.profiler import profile,record_function,ProfilerActivity


class Mini(nn.Module):
    def __init__(self,freeze):
        super().__init__()
        self.vision=nn.Conv2d(3,32,8,stride=8)
        self.connector=nn.Linear(32,64)
        self.text=nn.Parameter(torch.randn(1,4,64)*.02)
        self.qkv=nn.Linear(64,192); self.out=nn.Linear(64,64)
        self.ff1=nn.Linear(64,128); self.ff2=nn.Linear(128,64)
        self.head=nn.Linear(64,16)
        self.vision.requires_grad_(not freeze)

    def forward(self,pixels):
        with record_function('vision'):
            v=self.vision(pixels).flatten(2).transpose(1,2).tanh()
        with record_function('connector'):
            visual=self.connector(v)
        with record_function('language'):
            h=torch.cat([visual,self.text.expand(len(pixels),-1,-1)],1)
            q,k,v=self.qkv(h).chunk(3,-1); n=h.shape[1]
            mask=torch.ones(n,n,device=h.device,dtype=torch.bool).tril()
            a=(q@k.transpose(-1,-2)/8).masked_fill(~mask,float('-inf')).softmax(-1)
            h=h+self.out(a@v); h=h+self.ff2(F.gelu(self.ff1(h)))
            return self.head(h)


def budget(size,freeze):
    b=2; nv=(size//8)**2; s=nv+4; d=64
    vision=2*b*nv*32*(3*8*8)
    connector=2*b*nv*32*d
    language=2*b*s*(3*d*d+d*d+2*d*128+d*16)+4*b*s*s*d
    # 常量像素不求梯度，视觉conv训练仅算weight梯度；冻结还省connector输入梯度。
    training=vision*(1 if freeze else 2)+connector*(2 if freeze else 3)+3*language
    return nv,s,vision,connector,language,training


def trial(size,freeze):
    torch.manual_seed(22); model=Mini(freeze).cuda().train()
    pixels=torch.randn(2,3,size,size,device='cuda')
    optimizer=torch.optim.SGD((p for p in model.parameters() if p.requires_grad),lr=.001)
    def step():
        optimizer.zero_grad(set_to_none=True)
        logits=model(pixels)
        loss=F.cross_entropy(logits[:,-2:,:].reshape(-1,16),torch.tensor([3,4,3,4],device='cuda'))
        loss.backward(); optimizer.step()
        return loss.detach()
    for _ in range(5): step()
    durations=[]
    for _ in range(5):
        torch.cuda.synchronize(); begin=time.perf_counter()
        for _ in range(20): loss=step()
        torch.cuda.synchronize(); durations.append((time.perf_counter()-begin)/20)
    assert torch.isfinite(loss)
    nv,s,v,c,l,training=budget(size,freeze); median=statistics.median(durations)
    print(f'size={size}, frozen_vision={freeze}, raw_patches_per_image={nv}, language_tokens_per_sample={s}, targets_per_step=4')
    print(f'  ANALYTICAL major forward FLOPs vision={v}, connector={c}, language={l}, sum={v+c+l}; major train FLOPs={training}')
    print(f'  actual FP32 GPU full_step host_wall: warm5, 5groups*20steps median_ms={median*1000:.3f}, min_ms={min(durations)*1000:.3f}, max_ms={max(durations)*1000:.3f}, images_per_second={2/median:.1f}, language_tokens_per_second={2*s/median:.1f}, major_model_GFLOP_per_second={training/median/1e9:.3f}')
    if size==64 and not freeze:
        # profiler另跑一段，只用于观察，不混入上面的性能计时。
        with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],record_shapes=True,with_flops=True) as prof:
            with torch.no_grad(): model(pixels)
            torch.cuda.synchronize()
        events=prof.key_averages()
        major={'aten::conv2d','aten::mm','aten::addmm','aten::bmm'}
        counted=sum(event.flops for event in events if event.key in major)
        print(f'  actual profiler major forward counted_FLOPs={counted}, analytical={v+c+l}')
        assert counted==v+c+l
        for event in events:
            if event.key in ('vision','connector','language'):
                print(f'  profiler scope={event.key}, event_device={event.device_type}: CPU_total_us={event.cpu_time_total:.3f}, device_total_us={event.device_time_total:.3f}; inclusive, not additive wall time')
    print('  MFU未计算：没有选定并核实与实际dtype/稀疏性/时钟匹配的硬件峰值分母。')


def main():
    torch.set_num_threads(1); torch.backends.cuda.matmul.allow_tf32=False
    print(f'GPU={torch.cuda.get_device_name()}, torch={torch.__version__}; custom tiny random model, one attention head, eager dense, FP32, SGD')
    for size,freeze in [(32,False),(64,False),(128,False),(128,True)]: trial(size,freeze)
    print('FLOPs只计conv/线性/attention矩阵乘加，FMA=2，排除bias、激活、softmax、优化器、解码、H2D和通信；不代表完整VLM质量或端到端数据管线。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/04-training-engineering/22_profiling.py END -->

<!-- OUTPUT:exercises/04-training-engineering/outputs/22_profiling.txt START -->
```text
GPU=NVIDIA GeForce RTX 5090, torch=2.8.0a0+5228986c39.nv25.05; custom tiny random model, one attention head, eager dense, FP32, SGD
size=32, frozen_vision=False, raw_patches_per_image=16, language_tokens_per_sample=20, targets_per_step=4
  ANALYTICAL major forward FLOPs vision=393216, connector=131072, language=2908160, sum=3432448; major train FLOPs=9904128
  actual FP32 GPU full_step host_wall: warm5, 5groups*20steps median_ms=1.838, min_ms=1.763, max_ms=2.019, images_per_second=1087.9, language_tokens_per_second=21758.9, major_model_GFLOP_per_second=5.388
  MFU未计算：没有选定并核实与实际dtype/稀疏性/时钟匹配的硬件峰值分母。
size=64, frozen_vision=False, raw_patches_per_image=64, language_tokens_per_sample=68, targets_per_step=4
  ANALYTICAL major forward FLOPs vision=1572864, connector=524288, language=11558912, sum=13656064; major train FLOPs=39395328
  actual FP32 GPU full_step host_wall: warm5, 5groups*20steps median_ms=1.746, min_ms=1.740, max_ms=1.755, images_per_second=1145.5, language_tokens_per_second=77892.4, major_model_GFLOP_per_second=22.563
  actual profiler major forward counted_FLOPs=13656064, analytical=13656064
  profiler scope=vision, event_device=DeviceType.CPU: CPU_total_us=1995.220, device_total_us=22.464; inclusive, not additive wall time
  profiler scope=vision, event_device=DeviceType.CUDA: CPU_total_us=0.000, device_total_us=128.063; inclusive, not additive wall time
  profiler scope=connector, event_device=DeviceType.CPU: CPU_total_us=169.759, device_total_us=6.496; inclusive, not additive wall time
  profiler scope=connector, event_device=DeviceType.CUDA: CPU_total_us=0.000, device_total_us=83.008; inclusive, not additive wall time
  profiler scope=language, event_device=DeviceType.CPU: CPU_total_us=702.011, device_total_us=46.241; inclusive, not additive wall time
  profiler scope=language, event_device=DeviceType.CUDA: CPU_total_us=0.000, device_total_us=628.284; inclusive, not additive wall time
  MFU未计算：没有选定并核实与实际dtype/稀疏性/时钟匹配的硬件峰值分母。
size=128, frozen_vision=False, raw_patches_per_image=256, language_tokens_per_sample=260, targets_per_step=4
  ANALYTICAL major forward FLOPs vision=6291456, connector=2097152, language=69754880, sum=78143488; major train FLOPs=228139008
  actual FP32 GPU full_step host_wall: warm5, 5groups*20steps median_ms=2.040, min_ms=2.034, max_ms=2.066, images_per_second=980.2, language_tokens_per_second=254854.5, major_model_GFLOP_per_second=111.812
  MFU未计算：没有选定并核实与实际dtype/稀疏性/时钟匹配的硬件峰值分母。
size=128, frozen_vision=True, raw_patches_per_image=256, language_tokens_per_sample=260, targets_per_step=4
  ANALYTICAL major forward FLOPs vision=6291456, connector=2097152, language=69754880, sum=78143488; major train FLOPs=219750400
  actual FP32 GPU full_step host_wall: warm5, 5groups*20steps median_ms=1.897, min_ms=1.892, max_ms=1.903, images_per_second=1054.4, language_tokens_per_second=274153.1, major_model_GFLOP_per_second=115.856
  MFU未计算：没有选定并核实与实际dtype/稀疏性/时钟匹配的硬件峰值分母。
FLOPs只计conv/线性/attention矩阵乘加，FMA=2，排除bias、激活、softmax、优化器、解码、H2D和通信；不代表完整VLM质量或端到端数据管线。
```
<!-- OUTPUT:exercises/04-training-engineering/outputs/22_profiling.txt END -->
