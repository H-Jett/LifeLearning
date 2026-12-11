# 第39章 · 面试专题

## 39.1 回答要有条件和验收

本章是作者选题，没有招聘样本统计，不声称这些题的真实出现频率。建议按四步回答：输入/任务条件 → 机制与公式 → 可执行检查 → 失效边界。不要只报模型名字、背没有版本的榜单或说“token越少一定越快”。

```mermaid
flowchart LR
 C[定义输入与任务] --> M[说明机制]
 M --> E[设计对照实验]
 E --> L[说明结论范围]
```

## 39.2 三类需要算清的数量题

**视觉位置**：先区分原图、resize/crop/tile后像素、patch网格、merge后语言位置。有CLS、额外缩略图、多图或视频时逐项列账。本章声明448×672已对齐、patch14、merge2，视觉位置384；这不是任一模型的默认分辨率。[Qwen2-VL固定processor源码](https://github.com/huggingface/transformers/blob/v4.55.2/src/transformers/models/qwen2_vl/image_processing_qwen2_vl.py)可核对实际resize/merge逻辑。

**KV预算**[^kv]：无共享、稠密同长batch时，字节=2×层数×batch×KV头数×head_dim×序列长度×元素字节。练习声明4层、batch3、2个KV头、维度16、BF16，视觉384＋文本100；分配真实tensor验证字节一致。GQA用KV头，不用Q头。页对齐、共享前缀、分辨率分桶、输出增长与allocator必须另算；不把KV预算当总显存。

**训练目标**：回答区label而非prompt监督，causal shift后计数。本章两个样本1/3个有效答案，共4个目标。直接loss梯度在prompt对应logit为0；prompt输入仍可经注意力收到梯度，两件事不要混为一谈。

## 39.3 六个回答入口

| 提问 | 首先说明 | 检验 |
|---|---|---|
| projector、Q-Former、cross-attention怎么选 | 宽度、长度、注入位置分别改变什么 | 输出形状、参数、梯度与消融 |
| 冻结视觉塔为何省显存 | 参数grad/optimizer state与必需激活区别 | 实际分配、更新范围、train/eval |
| 冻结LLM为何仍可训连接器 | 下游权重固定不阻断输入梯度 | 练习链式梯度反例 |
| 提高分辨率为何不总提高分数 | 细节、裁剪、数据分布、上下文成本 | OCR与全局语义分桶对照 |
| VLM幻觉如何评 | 题目证据、解析失败分母、拒答取舍 | 错图/空图/语言先验对照 |
| 模型接口怎样上线 | 指定版本、processor与引擎支持矩阵 | 真实混合输入与错误请求、SLO |

[LLaVA论文](https://arxiv.org/abs/2304.08485v2)与[固定HF实现](https://github.com/huggingface/transformers/blob/v4.55.2/src/transformers/models/llava/modeling_llava.py)支持编码器–连接器–语言接口描述；本章不引用它们的性能为本机数据。

## 39.4 从理解延伸到生成和音频

扩散题应说明训练目标、时间方向、噪声/数据预测参数化、solver与NFE，再谈少步误差；少NFE不直接保证墙钟更快或质量相同。CFG需给确切公式，w=1的含义不能套到另一种定义。视频问一致性时，要同时检查运动和warp后误差，静止视频可以获得很小的原始帧差。

语音题应分清文本首字、音频首包、可听声音、RTF和打断；codec codebook数量不等于语言序列长度。Omni题先列输入/输出矩阵，核实encoder、Talker与codec；“能看图”不推出“能画图”。

> 本章实际检查预算tensor、answer-only梯度与冻结链式梯度，无面试频率调查、语义模型benchmark或生产容量测量。一手资料查阅日期2026-10-13。
>
> 全书练习可直接阅读输出；项目骨架的TODO供读者完成，未填写时评分失败属于预期。将小实验迁移到业务模型时，重新记录权重、数据、processor、环境与完整验收范围。

[^kv]: [KV cache](../../glossary.md#kv-cache)。

## 39.5 思考题

1. 384个视觉位置怎么得到？
2. 冻结LLM后能否包整段no_grad？
3. 为什么prompt logit梯度为0不代表prompt输入无梯度？
4. 怎么证明缓存正确？
5. 一套回答怎样避免过度推断？

> 📖 **参考答案**：[Q1](../../qa/39-interview-qa.md#q1) · [Q2](../../qa/39-interview-qa.md#q2) · [Q3](../../qa/39-interview-qa.md#q3) · [Q4](../../qa/39-interview-qa.md#q4) · [Q5](../../qa/39-interview-qa.md#q5)

## 39.6 代码与实际输出

在本书目录运行 `python scripts/run_exercises.py 39`。

<!-- CODE:exercises/07-audio-omni/39_interview_checks.py START -->
```python
"""CPU面试数量题：声明配置、实际tensor、梯度反例。"""
import torch
from torch.nn import functional as F


def main():
    torch.set_num_threads(1); torch.manual_seed(39)
    h,w,patch,merge=448,672,14,2
    visual=(h//patch)*(w//patch)//merge**2
    length=visual+100; layers,kv_heads,head_dim,batch=4,2,16,3
    kv=torch.empty(2,layers,batch,kv_heads,length,head_dim,dtype=torch.bfloat16)
    expected=2*layers*batch*kv_heads*length*head_dim*2
    assert kv.numel()*kv.element_size()==expected
    print(f'declared merged-grid budget {h}x{w}, patch={patch}, merge={merge}, visual_tokens={visual}, text=100, batch={batch}, actual BF16 KV_tensor_bytes={expected}')
    logits=torch.randn(2,6,9,dtype=torch.float64,requires_grad=True)
    labels=torch.full((2,6),-100); labels[0,-1]=3; labels[1,-3:]=torch.tensor([4,5,6])
    loss=F.cross_entropy(logits[:,:-1].reshape(-1,9),labels[:,1:].reshape(-1),ignore_index=-100)
    grad=torch.autograd.grad(loss,logits)[0]
    assert grad[0,:4].abs().sum()==0 and grad[:,-1].abs().sum()==0
    print(f'actual shifted answer loss={loss.item():.6f}, valid_targets=4; prompt logits and last unshifted position have zero direct loss gradients')
    first=torch.nn.Linear(3,4).double(); second=torch.nn.Linear(4,2).double(); second.requires_grad_(False)
    x=torch.randn(2,3,dtype=torch.float64); out=second(first(x)); out.square().sum().backward()
    assert first.weight.grad.norm()>0 and second.weight.grad is None
    print(f'actual frozen downstream layer: upstream_gradient_norm={first.weight.grad.norm().item():.6f}, downstream_parameter_gradient=None')
    print('固定下游权重不阻断上游链式梯度；包住下游no_grad会切断它。预算忽略allocator/权重/激活/排队，不是显存容量承诺。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/07-audio-omni/39_interview_checks.py END -->

<!-- OUTPUT:exercises/07-audio-omni/outputs/39_interview_checks.txt START -->
```text
declared merged-grid budget 448x672, patch=14, merge=2, visual_tokens=384, text=100, batch=3, actual BF16 KV_tensor_bytes=743424
actual shifted answer loss=2.620305, valid_targets=4; prompt logits and last unshifted position have zero direct loss gradients
actual frozen downstream layer: upstream_gradient_norm=3.473082, downstream_parameter_gradient=None
固定下游权重不阻断上游链式梯度；包住下游no_grad会切断它。预算忽略allocator/权重/激活/排队，不是显存容量承诺。
```
<!-- OUTPUT:exercises/07-audio-omni/outputs/39_interview_checks.txt END -->
