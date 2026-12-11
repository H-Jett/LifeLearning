# 第17章 · 多模态显存预算

在文本训练中你会按参数量和序列长估算显存。VLM多了一个耦合：提高图像分辨率，既增加视觉塔的工作，也可能增加语言模型输入的长度。只算视觉参数会漏掉后半段。

## 17.1 先把常驻状态拆成三段

分别记录视觉塔、连接器、语言模型的参数数量与dtype，再加输出头等独立模块；共享权重按实际storage去重。本章小模型的输出头不共享，所以单列。

对全FP32、稠密AdamW、无分片的情形，每个**实际参与更新**的参数通常有4字节权重、4字节梯度、两个各4字节的moment；这里没有另设主权重副本。`16 × 参数数量`只是这种状态配置下的预算，还没有计入激活[^activation]、输入、临时张量和运行库开销。混合精度、优化器实现与分片会改变账本，不应直接套一个固定倍数。

冻结视觉参数仍要保存视觉权重。若输入像素不求梯度、视觉塔没有其他可训练组件，视觉前向可以不建反向图；随后连接器和LLM仍然要反向传播。冻结策略还须按第12章清理旧梯度并重建优化器。

```mermaid
flowchart LR
    I[像素与图像网格] --> V[视觉塔：权重与视觉激活]
    V --> C[连接器：权重、梯度、状态]
    C --> L[LLM：视觉加文本的长序列]
    L --> H[答案位置的监督损失]
```

## 17.2 激活随哪些量变化

固定patch边长时，原始patch数量约为`H × W / patch_size²`；是否还经过合并、裁剪、多视图，由实际模型决定。语言序列长度要数**连接器之后真正插入的token**。

普通hidden张量随`batch × sequence × hidden`增长。显式attention score张量随`batch × heads × sequence²`增长；因果mask不自动把稠密张量变成三角形storage。融合attention可以避免完整score矩阵常驻，checkpoint可以通过重算减少保存张量，但都不能消除长序列的全部成本。具体峰值取决于实现和张量生命周期，必须测整步。

即使只监督两个答案token，答案的梯度仍经过前面的视觉上下文。`labels=-100`控制损失位置，不会让前面的LLM token退出计算图。

## 17.3 真机：分辨率与冻结范围

实验使用随机tiny HF LLaVA：两层CLIP视觉塔、两层Llama、hidden=64、patch=8、batch=2，FP32、eager attention、AdamW `foreach=False`，关闭KV cache。每个配置先完整更新一次，建立优化器状态，再测一次前向、反向和更新。仅关闭matmul TF32选项；没有宣称所有后端均采用相同的乘法精度。

| 图像边长 | patch数 | LLM序列长 | 冻结视觉塔 | peak allocated MiB | peak reserved MiB |
|---|---:|---:|---|---:|---:|
| 32 | 16 | 20 | 否 | 19.311 | 24 |
| 64 | 64 | 68 | 否 | 20.517 | 26 |
| 128 | 256 | 260 | 否 | 36.481 | 52 |
| 128 | 256 | 260 | 是 | 32.086 | 52 |

这是RTX 5090上的**实测配置**，不是生产模型容量预测。128边长冻结后峰值降低，但长视觉序列仍进入LLM。各配置独立初始化与预热，不保证更新后的参数相同，随机loss不能作质量比较。改变分辨率还改变了视觉位置表大小，不能把所有差异归因于激活。

另一个容易漏掉的细节：128边长未冻结时，参数共746240字节，按全部可训练参数估算梯度也是746240字节，但实际梯度只有611840字节，Adam moments为1223680字节。固定LLaVA实现选视觉倒数第二层，最后视觉block等参数不在损失依赖路径上；`requires_grad=True`不保证这步一定产生梯度。Adam状态按实际梯度惰性建立。本章同时打印预算和实占，避免把这个差异藏进“模型开销”。

## 17.4 测量口径比一个数字更重要

PyTorch的allocated表示allocator中活跃张量所占内存，reserved还包含缓存分配块；两者都不同于设备驱动层面的全部占用。实验依次运行，上一配置释放对象后allocator可以保留缓存，所以冻结前后reserved同为52 MiB不表示张量占用没变。

测量时先预热并建立优化器状态，清空梯度，同步GPU、重置峰值，再跑整步并同步。这里开始时allocated约18 MiB，远大于不足1 MiB的模型参数，包含当前进程中其他活跃分配，不能解释为纯权重大小。打印起点、峰值和状态字节，保留这个边界。

实际容量规划还要固定微批大小、图像/视频长度分布、attention后端、dtype、冻结范围、checkpoint和并行配置，并为实际最长输入验证余量。本实验没有测AMP、offload、分布式或吞吐，不能据此宣布这些方案更快。

## 17.5 思考题

1. 只监督最后两个答案token，为什么增加图像token仍可能抬高训练峰值？
2. 为什么全部参数`requires_grad=True`，梯度和Adam moments仍可能小于按全部参数估算的量？
3. 冻结后reserved不变，应如何判断是否减少了活跃张量占用？

> 📖 **参考答案**：[Q1](../../qa/17-memory-budget-qa.md#q1) · [Q2](../../qa/17-memory-budget-qa.md#q2) · [Q3](../../qa/17-memory-budget-qa.md#q3)

## 17.6 参考资料

查阅日期：2026-10-13。框架行为按固定版本描述，运行版本详见输出。

- [PyTorch 2.8 CUDA语义](https://docs.pytorch.org/docs/2.8/notes/cuda.html)：allocated/reserved、异步执行与分配器。
- [PyTorch 2.8 Autograd机制](https://docs.pytorch.org/docs/2.8/notes/autograd.html)：反向所需张量与梯度模式。
- [Transformers 4.55.2 LLaVA源码](https://github.com/huggingface/transformers/blob/v4.55.2/src/transformers/models/llava/modeling_llava.py)：视觉特征选择与嵌入替换；本章实际运行该版本。

[^activation]: [激活内存](../../glossary.md#activation-memory)。

## 附录：代码与真实输出

<!-- CODE:exercises/04-training-engineering/17_memory_budget.py START -->
```python
"""GPU FP32 tiny HF LLaVA训练峰值；预算不等于生产VLM容量规划。"""
import torch
import transformers
from transformers import CLIPVisionConfig,LlamaConfig,LlavaConfig,LlavaForConditionalGeneration


def trial(size,freeze_vision):
    torch.manual_seed(17)
    vision=CLIPVisionConfig(image_size=size,patch_size=8,hidden_size=64,intermediate_size=128,
                           num_hidden_layers=2,num_attention_heads=4,attention_dropout=0.)
    text=LlamaConfig(vocab_size=64,hidden_size=64,intermediate_size=128,num_hidden_layers=2,
                     num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=512,
                     attention_dropout=0.,pad_token_id=0)
    cfg=LlavaConfig(vision_config=vision.to_dict(),text_config=text.to_dict(),image_token_index=63,
                    image_seq_length=(size//8)**2,vision_feature_layer=-2,vision_feature_select_strategy='default')
    cfg._attn_implementation='eager'
    model=LlavaForConditionalGeneration(cfg).cuda().train()
    model.vision_tower.requires_grad_(not freeze_vision)
    n=(size//8)**2; ids=torch.tensor([[1]+[63]*n+[7,8,9]]*2,device='cuda')
    labels=torch.full_like(ids,-100); labels[:,-2:]=ids[:,-2:]
    pixels=torch.randn(2,3,size,size,device='cuda'); attention=torch.ones_like(ids)
    optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=.001,foreach=False)
    def step():
        optimizer.zero_grad(set_to_none=True)
        loss=model(input_ids=ids,pixel_values=pixels,attention_mask=attention,labels=labels,use_cache=False).loss
        loss.backward(); optimizer.step()
        return loss.detach()
    step(); optimizer.zero_grad(set_to_none=True); torch.cuda.synchronize()
    param_bytes=sum(p.numel()*p.element_size() for p in model.parameters())
    grad_budget=sum(p.numel()*p.element_size() for p in model.parameters() if p.requires_grad)
    moment_bytes=sum(t.numel()*t.element_size() for state in optimizer.state.values()
                     for key,t in state.items() if key in ('exp_avg','exp_avg_sq'))
    torch.cuda.reset_peak_memory_stats()
    start=torch.cuda.memory_allocated(); loss=step(); torch.cuda.synchronize()
    peak=torch.cuda.max_memory_allocated(); reserved=torch.cuda.max_memory_reserved()
    assert torch.isfinite(loss) and peak>=start
    parts={name:sum(p.numel()*p.element_size() for p in getattr(model,name).parameters())
           for name in ('vision_tower','multi_modal_projector','language_model','lm_head')}
    actual_grad=sum(p.grad.numel()*p.grad.element_size() for p in model.parameters() if p.grad is not None)
    # 选倒数第二层特征会令最后视觉block无梯度；预算与实际需分开。
    assert actual_grad<=grad_budget
    print(f'size={size}, patches={n}, language_sequence={n+4}, freeze_vision={freeze_vision}: param_bytes={param_bytes}, grad_if_all_trainable_used={grad_budget}, actual_grad_bytes={actual_grad}, Adam_moment_bytes={moment_bytes}, part_bytes={parts}')
    print(f'  FP32 batch=2 full_step: start_allocated_MiB={start/2**20:.3f}, peak_allocated_MiB={peak/2**20:.3f}, peak_reserved_MiB={reserved/2**20:.3f}, loss={loss.item():.6f}; effective_targets=4')
    return peak-start


def main():
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required for actual memory measurement')
    torch.set_num_threads(1); torch.backends.cuda.matmul.allow_tf32=False
    print(f'GPU={torch.cuda.get_device_name()}, torch={torch.__version__}, transformers={transformers.__version__}; FP32, eager attention, random tiny models')
    for size,freeze in [(32,False),(64,False),(128,False),(128,True)]:
        trial(size,freeze)
    print('每次trial函数结束释放对象，但allocator reserved可保留前次缓存；allocated与reserved不得混用。')
    print('无AMP/checkpoint/offload/分布式，未测生产模型容量或吞吐；随机loss不代表语义质量。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/04-training-engineering/17_memory_budget.py END -->

<!-- OUTPUT:exercises/04-training-engineering/outputs/17_memory_budget.txt START -->
```text
GPU=NVIDIA GeForce RTX 5090, torch=2.8.0a0+5228986c39.nv25.05, transformers=4.55.2; FP32, eager attention, random tiny models
size=32, patches=16, language_sequence=20, freeze_vision=False: param_bytes=684800, grad_if_all_trainable_used=684800, actual_grad_bytes=550400, Adam_moment_bytes=1100800, part_bytes={'vision_tower': 322560, 'multi_modal_projector': 33280, 'language_model': 312576, 'lm_head': 16384}
  FP32 batch=2 full_step: start_allocated_MiB=17.996, peak_allocated_MiB=19.311, peak_reserved_MiB=24.000, loss=3.592991; effective_targets=4
size=64, patches=64, language_sequence=68, freeze_vision=False: param_bytes=697088, grad_if_all_trainable_used=697088, actual_grad_bytes=562688, Adam_moment_bytes=1125376, part_bytes={'vision_tower': 334848, 'multi_modal_projector': 33280, 'language_model': 312576, 'lm_head': 16384}
  FP32 batch=2 full_step: start_allocated_MiB=18.105, peak_allocated_MiB=20.517, peak_reserved_MiB=26.000, loss=3.744245; effective_targets=4
size=128, patches=256, language_sequence=260, freeze_vision=False: param_bytes=746240, grad_if_all_trainable_used=746240, actual_grad_bytes=611840, Adam_moment_bytes=1223680, part_bytes={'vision_tower': 384000, 'multi_modal_projector': 33280, 'language_model': 312576, 'lm_head': 16384}
  FP32 batch=2 full_step: start_allocated_MiB=18.537, peak_allocated_MiB=36.481, peak_reserved_MiB=52.000, loss=3.571587; effective_targets=4
size=128, patches=256, language_sequence=260, freeze_vision=True: param_bytes=746240, grad_if_all_trainable_used=362240, actual_grad_bytes=362240, Adam_moment_bytes=724480, part_bytes={'vision_tower': 384000, 'multi_modal_projector': 33280, 'language_model': 312576, 'lm_head': 16384}
  FP32 batch=2 full_step: start_allocated_MiB=18.055, peak_allocated_MiB=32.086, peak_reserved_MiB=52.000, loss=3.568719; effective_targets=4
每次trial函数结束释放对象，但allocator reserved可保留前次缓存；allocated与reserved不得混用。
无AMP/checkpoint/offload/分布式，未测生产模型容量或吞吐；随机loss不代表语义质量。
```
<!-- OUTPUT:exercises/04-training-engineering/outputs/17_memory_budget.txt END -->
