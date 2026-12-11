# 第18章 · 变长视觉token：packing、bucketing与负载

文本长度可以在tokenize后确定。多模态还要把图像resize、裁剪、多视图、视频采样与连接器压缩算进去。按原始图片数量组batch，可能把几十个和几千个视觉token的样本混在一起。

## 18.1 先建立每条样本的长度账本

至少记录原始图像/帧数、视觉塔patch总量、进入LLM的视觉token、文本长度、有效监督token。前两个决定视觉开销，后两个决定语言开销；监督量另用于loss分母。对有固定query连接器的模型，视觉patch很多也不一定产生很长的LLM序列。

Bucketing[^bucket]把长度相近的样本放在同一batch。练习的人工总长度为`[24,264,48,144,28,268,52,148]`，batch=2；原顺序需要1648个padding后slots，排序组批需要992个，真实token共976个。利用率从59.22%到98.39%，这是**槽位统计**，没有测吞吐。生产中可在随机窗口内分桶，保持打乱和数据覆盖，并固定超长样本的处理策略。

## 18.2 Packing首先是语义问题

Packing[^packing]将多个样本放进同一个物理序列。独立SFT样本通常不应互相读取上下文，需要保留以下契约：

1. attention只允许读取本样本内部的合法前缀。
2. 位置编码遵守每个样本的模型契约。绝对位置表通常要重置；不能由此断言所有RoPE实现都必须同样重置。
3. 答案mask与next-token shift不跨样本边界。
4. 图片、网格、视觉特征、占位符的映射随样本重排一起移动；视频时间坐标不能变成普通递增文本位置。
5. loss归一化保留预先选定的token平均或样本平均目标。

```mermaid
flowchart LR
    A[样本A：图像与文本] --> P[拼接token及样本边界]
    B[样本B：图像与文本] --> P
    P --> M[段内因果attention]
    P --> I[位置与视觉映射]
    M --> L[有效答案损失总和]
    I --> L
    L --> N[按目标定义归一化]
```

CPU float64小attention使用绝对位置表，三段长度`[5,9,4]`，每段最后两位置监督。正确packing与单独前向的logits最大误差`4.441e-16`、参数梯度误差`1.110e-16`。漏掉跨样本mask，误差变成1.002556；本模型不重置绝对位置，误差2.729443。它们验证本实验的接口，不代表所有VLM结构的数值误差。

若全token监督，直接拼接后shift有17个目标，而逐段shift只有15个，额外两个正是“上一样本尾部预测下一样本开头”。答案mask经常碰巧遮掉首位置，但实现应明确验证边界。

## 18.3 逻辑隔离不保证跳过计算

本练习直接计算18×18的score，共324个元素；三段单独计算只有`5²+9²+4²=122`个。block mask虽然正确，却仍做了稠密矩阵乘法。

变长attention接口可以用累计段长等元数据让kernel按段执行。FlashAttention的varlen接口和Megatron Bridge的packed说明都明确携带边界；但模型、版本、并行、kernel和图捕获的兼容性要具体确认。本章未运行这些框架的变长kernel，没有packing加速实测。

## 18.4 DP均分样本可能极不均衡

上述长度交替分到两个模拟rank，每条成本暂用`length²`。负载是6368和184160；按成本降序贪心放到较轻rank，变成95440和95088。这里是**人工attention成本代理**，不是耗时；真实调度还要考虑视觉塔、线性层、解码和通信。应以实际步耗时校准预算，并确保各rank的集体通信顺序和步数兼容。

负载平衡还会改变每rank的有效答案数。假设普通DDP在两个rank之间平均梯度，rank分别有2和5个监督token，直接平均各自mean loss，等于给两个rank相同权重，未必等于全局token平均。

令本地损失和为`S_r`，本地有效数为`n_r`，全局数为`N`，world size为`D`。若目标是全局token平均，可令本地loss为`D × S_r / N`，DDP平均后即`Σ S_r / N`。等价地把本地mean乘`D × n_r / N`。若梯度累积跨多个微步，分母要覆盖同一优化器步的全部目标；自定义通信hook的归约方式也需重新核对。

标量MSE代数实验中，错误的mean-of-means梯度为−0.6，全局token平均为−1.028571，按计数加权后精确一致。本章没有真实分布式执行。若预期目标本就是按样本平均，则应设计对应权重，不能把token平均当作唯一正确目标。

## 18.5 思考题

1. 为什么图片数量相同不能保证视觉塔和LLM的工作量都相同？
2. 为什么正确block mask既不足以保证完整packing语义，也不足以保证加速？
3. 两rank答案长度不同，怎样保留全局token平均目标？

> 📖 **参考答案**：[Q1](../../qa/18-variable-tokens-qa.md#q1) · [Q2](../../qa/18-variable-tokens-qa.md#q2) · [Q3](../../qa/18-variable-tokens-qa.md#q3)

## 18.6 参考资料

查阅日期：2026-10-13。latest/main未固定提交，仅描述查阅时的接口与约束，不复制默认配置。

- [Megatron Bridge Packed Sequences](https://docs.nvidia.com/nemo/megatron-bridge/latest/training/packed-sequences.html)：边界、模型支持与packing/长上下文的区别。
- [FlashAttention接口源码](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/flash_attn_interface.py)：varlen接口的累计段长参数。
- [PyTorch 2.8 DDP](https://docs.pytorch.org/docs/2.8/generated/torch.nn.parallel.DistributedDataParallel.html)：梯度归约；本章权重公式是基于普通平均归约的推导。

[^bucket]: [Bucketing](../../glossary.md#bucketing)。
[^packing]: [Packing](../../glossary.md#sequence-packing)。

## 附录：代码与真实输出

<!-- CODE:exercises/04-training-engineering/18_packing.py START -->
```python
"""CPU float64：验证隔离packing的输出/梯度，统计padding和模拟DP预算。"""
import copy
import torch
from torch import nn
from torch.nn import functional as F


class TinyAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.position=nn.Embedding(32,12)
        self.qkv=nn.Linear(12,36)
        self.head=nn.Linear(12,17)

    def forward(self,x,position,allowed):
        h=x+self.position(position)
        q,k,v=self.qkv(h).chunk(3,-1)
        a=(q@k.T/12**.5).masked_fill(~allowed,float('-inf')).softmax(-1)
        return self.head(h+a@v)


def main():
    torch.set_num_threads(1); torch.manual_seed(18)
    model=TinyAttention().double(); separate=copy.deepcopy(model)
    lengths=[5,9,4]; inputs=[torch.randn(n,12,dtype=torch.float64) for n in lengths]
    # 每段前缀（含假定视觉位置）不监督，最后两位置为答案。
    labels=[]
    for n in lengths:
        y=torch.full((n,),-100); y[-2:]=torch.randint(0,17,(2,)); labels.append(y)
    ids=torch.cat([torch.full((n,),i) for i,n in enumerate(lengths)])
    pos=torch.cat([torch.arange(n) for n in lengths]); x=torch.cat(inputs); y=torch.cat(labels)
    causal=torch.ones(len(x),len(x),dtype=torch.bool).tril()
    allowed=causal & (ids[:,None]==ids[None,:])
    packed=model(x,pos,allowed)
    out=[separate(t,torch.arange(len(t)),torch.ones(len(t),len(t),dtype=torch.bool).tril()) for t in inputs]
    reference=torch.cat(out)
    loss=F.cross_entropy(packed[:-1],y[1:],ignore_index=-100,reduction='sum')/6
    ref_loss=sum(F.cross_entropy(o[:-1],t[1:],ignore_index=-100,reduction='sum') for o,t in zip(out,labels))/6
    loss.backward(); ref_loss.backward()
    err=(packed-reference).abs().max().item()
    grad=max((p.grad-r.grad).abs().max().item() for p,r in zip(model.parameters(),separate.parameters()))
    assert err<1e-12 and grad<1e-12 and abs(loss.item()-ref_loss.item())<1e-12
    leak=(model(x,pos,causal)-reference).abs().max().item()
    wrong_pos=(model(x,torch.arange(len(x)),allowed)-reference).abs().max().item()
    assert leak>1e-4 and wrong_pos>1e-4
    print(f'packing lengths={lengths}, effective_targets=6, logits_max_error={err:.3e}, gradient_max_error={grad:.3e}, loss={loss.item():.6f}')
    print(f'negative controls: cross_sample_attention_error={leak:.6f}, unreset_absolute_position_error={wrong_pos:.6f}')
    # 若全token监督，直接拼接后shift会多出跨段预测；必须屏蔽后段首位置。
    naive=len(x)-1; safe=sum(n-1 for n in lengths)
    print(f'all-token teaching case: naive_shift_targets={naive}, safe_with_boundaries={safe}, extra_boundary_targets={naive-safe}')
    print(f'dense packed score entries={len(x)**2}; separate sum(n^2)={sum(n*n for n in lengths)}; block mask alone does not skip dense matmul')

    # 人工视觉+文本token预算，只统计slots，不计时。
    totals=[16+8,256+8,32+16,128+16,16+12,256+12,32+20,128+20]
    def slots(order):
        return sum(2*max(order[i:i+2]) for i in range(0,len(order),2))
    plain=slots(totals); bucket=slots(sorted(totals)); useful=sum(totals)
    print(f'lengths={totals}, useful={useful}, original_padded_slots={plain}, bucketed_slots={bucket}, utilization={useful/plain:.4f}->{useful/bucket:.4f}')
    costs=[n*n for n in totals]
    round_robin=[sum(costs[r::2]) for r in range(2)]
    loads=[0,0]; assignment=[[],[]]
    for i in sorted(range(len(costs)),key=lambda i:costs[i],reverse=True):
        r=min(range(2),key=lambda k:loads[k]); loads[r]+=costs[i]; assignment[r].append(i)
    print(f'SIMULATED attention-cost DP: round_robin={round_robin}, greedy={loads}, greedy_indices={assignment}; proxy only, not latency')

    # 普通DDP平均梯度的代数模型；两rank监督量不同。
    targets=[torch.tensor([0.,0.],dtype=torch.float64),torch.ones(5,dtype=torch.float64)]
    def gradient(mode):
        p=torch.tensor(.2,dtype=torch.float64,requires_grad=True)
        sums=[((p-t)**2).sum() for t in targets]
        if mode=='global': z=sum(sums)/7
        elif mode=='wrong': z=sum(s/len(t) for s,t in zip(sums,targets))/2
        else: z=sum(s/len(t)*(2*len(t)/7) for s,t in zip(sums,targets))/2
        return torch.autograd.grad(z,p)[0].item()
    g=gradient('global'); wrong=gradient('wrong'); corrected=gradient('corrected')
    assert abs(g-corrected)<1e-12 and abs(g-wrong)>.1
    print(f'SIMULATED DDP average: target_counts=[2,5], global_token_mean_grad={g:.6f}, mean_of_local_means={wrong:.6f}, count_weighted_grad={corrected:.6f}')
    print('无真实图像编码/FlashAttention变长kernel/分布式执行/吞吐测量；随机attention只验证packing语义。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/04-training-engineering/18_packing.py END -->

<!-- OUTPUT:exercises/04-training-engineering/outputs/18_packing.txt START -->
```text
packing lengths=[5, 9, 4], effective_targets=6, logits_max_error=4.441e-16, gradient_max_error=1.110e-16, loss=3.561954
negative controls: cross_sample_attention_error=1.002556, unreset_absolute_position_error=2.729443
all-token teaching case: naive_shift_targets=17, safe_with_boundaries=15, extra_boundary_targets=2
dense packed score entries=324; separate sum(n^2)=122; block mask alone does not skip dense matmul
lengths=[24, 264, 48, 144, 28, 268, 52, 148], useful=976, original_padded_slots=1648, bucketed_slots=992, utilization=0.5922->0.9839
SIMULATED attention-cost DP: round_robin=[6368, 184160], greedy=[95440, 95088], greedy_indices=[[5, 3, 2, 0], [1, 7, 6, 4]]; proxy only, not latency
SIMULATED DDP average: target_counts=[2,5], global_token_mean_grad=-1.028571, mean_of_local_means=-0.600000, count_weighted_grad=-1.028571
无真实图像编码/FlashAttention变长kernel/分布式执行/吞吐测量；随机attention只验证packing语义。
```
<!-- OUTPUT:exercises/04-training-engineering/outputs/18_packing.txt END -->
