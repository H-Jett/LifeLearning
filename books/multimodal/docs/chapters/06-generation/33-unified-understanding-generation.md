# 第33章 · 理解与生成统一：共享哪些部分

一个会话能看图又能输出图，并不说明内部只用一个网络。讨论“统一”时先问共享的是界面、表示、骨干、参数还是训练目标，再检查解码与采样路径。

## 33.1 理解和重构需要不同信息

理解任务常需要语义、对象关系和文字细节；生成还需要可以恢复空间外观的表示。语义encoder的连续hidden不自动带有像素decoder，离散codebook也不自动拥有优秀理解能力。

共享Transformer并不要求两任务共用全部视觉编码。可以让不同输入适配到同一hidden空间，再用不同输出头和decoder。相反，共用一套token ID也未必共用损失与attention mask。

```mermaid
flowchart LR
    I[用于理解的图片] --> U[理解编码与适配]
    G[用于生成的视觉表示] --> A[生成表示与适配]
    T[文本输入] --> B[共享Transformer]
    U --> B
    A --> B
    B --> H[文本头]
    B --> V[视觉头与像素解码]
```

图是设计空间概览，不是将所有模型画成同一个结构。

## 33.2 原始Janus：分开视觉路径，共享AR骨干

Janus原论文将理解编码与生成编码分开：理解路径使用语义视觉encoder及adapter，生成路径使用可解码的离散视觉token表示及对应adapter；共享自回归Transformer，以不同头预测文本与图像ID。

这说明统一可以发生在骨干层，表示仍分工。原始Janus使用AR框架；不能把下面教学混合mask实验称为Janus复现。Janus-Pro等后来变体的训练数据、规模与模块配置另查，本章只描述原论文和作者实现的基本结构，不引用性能排名。

生成图像ID后仍需按codebook、空间顺序和decoder恢复图片。“Transformer输出了一串ID”不等于已经验证图像质量。

## 33.3 原始Show-o：文本AR与离散图像去噪

Show-o论文让单Transformer同时处理文本自回归和图像离散diffusion等任务。连续Gaussian epsilon预测不是所有扩散的唯一目标；离散图像ID可以按定义的腐化/遮盖过程学习恢复，目标和采样规则需按模型设计。

文本因果预测与图像去噪的可见范围不同。图像被遮位置可以读取同一图像块中的其他已知/遮盖状态，文本目标仍需避免读未来答案。attention mask、任务token、监督位置和生成循环都要一起定义；不能只把两类token拼起来，令所有位置互相读取干净答案。

Show-o系列后来版本有其他设计，本章不将原始论文描述推广到全部系列。作者仓库与原论文互相核对，实验没有加载或训练Show-o。

## 33.4 真机：一个共享模块，两种目标

CPU float64随机小模块：20个ID的embedding、一个attention层、文本头与图像头。人工序列为2个文本前缀、4个图像槽位、2个文本后缀；它没有真实视觉encoder/codebook。

本书自定义mask：前缀文本只读因果前缀；图像槽位可读文字前缀和整个图像块；后缀文本读合法历史。扰动图像位置3：前缀文本误差0，较早图像位置2的输出变化.205880；改成全因果mask后较早图像输出变化0。这验证不同可见范围，而非某官方mask逐位复现。

随后将图像位置3、5替换为人工MASK ID19：图像头在这两个位置预测原ID；文本头在位置6预测下一个文本ID5。两个目标分别为同位置重建与next-token预测，不能一起shift。

| 项目 | 实测 |
|---|---:|
| 文本有效目标数 | 1 |
| 遮盖图像有效目标数 | 2 |
| 文本loss | 2.308687 |
| 图像loss | 2.838570 |
| 共享梯度cosine | .112767 |

分别求两任务梯度，再求`L_text+.4*L_image`的梯度，与`g_text+.4*g_image`最大误差`4.163e−17`。这是实际反向验证，不表示随机模块已有理解或生成能力，也不表示两任务一定互相帮助。

## 33.5 共享参数可能有目标冲突

对同一个标量p，本例构造`L_A=(p-1)²`、`L_B=(p+1)²`。p=0时两梯度为−2和+2，总梯度为0，虽然两个任务单独都可改善。这只是确定性冲突反例，不宣称真实统一模型所有层都存在冲突。

实际训练需要报告数据配比、有效目标归一化、损失权重、阶段冻结和两侧独立评测。图像目标位置多，直接按位置求和可能改变它的相对权重；若采用按任务mean又乘权重，则目标不同。选择后固定口径并验收理解、生成、编辑等能力，不能仅报告总loss。

共享骨干节省多少部署成本，也要看不同任务的encoder、decoder、cache与采样工作；不能由“一个Transformer”推出所有资源减半。

## 33.6 原生图像输出应怎样理解

“原生”可能指图像作为模型输出模态，而不是应用在文本后调用外部工具。它仍可能经过latent、离散token、decoder和多步采样；这些模块并不因为界面统一而消失。

同一个产品界面可以由多种内部方案实现。没有公开技术证据，就不要推断闭源产品采用Janus、Show-o、某种VAE或特定采样器。本章只比较公开原论文与可见实现，不做此类猜测。

评测统一模型时，将看图回答、文字生成图片、参考图编辑、图文交错和多轮状态分别定义，再测任务质量与资源；某侧能力提升不证明另一侧也提升。用户最终看到的外部行为和内部架构证据需分开。

## 33.7 思考题

1. 共享Transformer是否要求理解与生成共用视觉编码器？
2. 为什么masked图像重建不能照搬文本next-token shift？
3. 总loss下降能否证明两种任务都改善？

> 📖 **参考答案**：[Q1](../../qa/33-unified-understanding-generation-qa.md#q1) · [Q2](../../qa/33-unified-understanding-generation-qa.md#q2) · [Q3](../../qa/33-unified-understanding-generation-qa.md#q3)

## 33.8 参考资料

查阅日期：2026-10-13。结构按原论文，作者main实现为查阅时状态。

- [Janus原论文v1](https://arxiv.org/html/2410.13848v1)与[作者模型实现](https://github.com/deepseek-ai/Janus/blob/main/janus/models/modeling_vlm.py)：分开的视觉路径与共享AR。
- [Show-o论文v6](https://arxiv.org/html/2408.12528v6)与[作者仓库](https://github.com/showlab/Show-o)：文本AR与离散视觉生成框架；未运行官方网络。

## 附录：代码与真实输出

<!-- CODE:exercises/06-generation/33_unified.py START -->
```python
"""CPU共享backbone的两种mask/损失与梯度组合；不是Janus/Show-o复现。"""
import copy
import torch
from torch import nn
from torch.nn import functional as F


class Shared(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding=nn.Embedding(20,16); self.qkv=nn.Linear(16,48)
        self.text_head=nn.Linear(16,8); self.image_head=nn.Linear(16,16)
    def forward(self,ids,mask):
        x=self.embedding(ids); q,k,v=self.qkv(x).chunk(3,-1)
        attention=(q@k.T/4).masked_fill(~mask,float('-inf')).softmax(-1)
        h=x+attention@v
        return self.text_head(h),self.image_head(h)


def main():
    torch.set_num_threads(1); torch.manual_seed(33); model=Shared().double()
    # text prefix2 + image slots4 + text suffix2；mask是本书自定义教学契约。
    ids=torch.tensor([1,2,12,13,14,15,4,5]); n=len(ids)
    mask=torch.ones(n,n,dtype=torch.bool).tril()
    mask[2:6,:6]=True
    changed=ids.clone(); changed[3]=11
    a=model(ids,mask)[0]; b=model(changed,mask)[0]
    prefix=(a[:2]-b[:2]).abs().max().item()
    early_image=(a[2]-b[2]).abs().max().item()
    assert prefix==0 and early_image>1e-6
    causal=torch.ones(n,n,dtype=torch.bool).tril()
    causal_change=(model(ids,causal)[0][2]-model(changed,causal)[0][2]).abs().max().item()
    assert causal_change==0
    print(f'mask future-image perturbation position3: preceding_text_error={prefix}, earlier_image_position2_change={early_image:.6f}, fully_causal_position2_change={causal_change}')
    corrupted=ids.clone(); slots=torch.tensor([3,5]); corrupted[slots]=19
    text_logits,image_logits=model(corrupted,mask)
    text_loss=F.cross_entropy(text_logits[6:7],ids[7:8])  # causal next-token目标
    image_loss=F.cross_entropy(image_logits[slots],ids[slots])  # masked位置同位置重建
    parameters=[model.embedding.weight,model.qkv.weight]
    text_grad=torch.autograd.grad(text_loss,parameters,retain_graph=True)
    image_grad=torch.autograd.grad(image_loss,parameters,retain_graph=True)
    combined=torch.autograd.grad(text_loss+.4*image_loss,parameters)
    error=max((g-t-.4*i).abs().max().item() for g,t,i in zip(combined,text_grad,image_grad))
    assert error<1e-12
    tvec=torch.cat([g.flatten() for g in text_grad]); ivec=torch.cat([g.flatten() for g in image_grad])
    cosine=F.cosine_similarity(tvec,ivec,dim=0).item()
    print(f'actual random shared model: text_next_token_targets=1, masked_image_targets=2, text_loss={text_loss.item():.6f}, image_loss={image_loss.item():.6f}, weighted_gradient_error={error:.3e}, shared_gradient_cosine={cosine:.6f}')
    # 同一参数的确定性目标反例：两个任务单独可优化，不代表同时都下降。
    p=torch.tensor(0.,dtype=torch.float64,requires_grad=True)
    left=(p-1)**2; right=(p+1)**2
    g_left=torch.autograd.grad(left,p,retain_graph=True)[0]
    g_right=torch.autograd.grad(right,p,retain_graph=True)[0]
    mixed=torch.autograd.grad(left+right,p)[0]
    assert mixed==0 and g_left*g_right<0
    print(f'constructed conflict: grad_taskA={g_left.item()}, grad_taskB={g_right.item()}, equally_weighted_total_grad={mixed.item()}')
    print('图像槽是人工离散ID，没有视觉编码器/codebook解码器；未生成图片或训练Janus/Show-o，不推测闭源原生图像产品结构。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/06-generation/33_unified.py END -->

<!-- OUTPUT:exercises/06-generation/outputs/33_unified.txt START -->
```text
mask future-image perturbation position3: preceding_text_error=0.0, earlier_image_position2_change=0.205880, fully_causal_position2_change=0.0
actual random shared model: text_next_token_targets=1, masked_image_targets=2, text_loss=2.308687, image_loss=2.838570, weighted_gradient_error=4.163e-17, shared_gradient_cosine=0.112767
constructed conflict: grad_taskA=-2.0, grad_taskB=2.0, equally_weighted_total_grad=0.0
图像槽是人工离散ID，没有视觉编码器/codebook解码器；未生成图片或训练Janus/Show-o，不推测闭源原生图像产品结构。
```
<!-- OUTPUT:exercises/06-generation/outputs/33_unified.txt END -->
