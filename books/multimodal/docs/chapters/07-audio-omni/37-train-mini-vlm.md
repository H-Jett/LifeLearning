# 第37章 · 从零训一个mini-VLM

## 37.1 从能验收的任务开始

本章从随机参数构造HF LLaVA接口的CLIP视觉塔、MLP连接器和Llama骨干。没有下载预训练权重，“CLIP”表示结构而非已学会图文语义。任务为32×32合成图片问答：红/绿/蓝方块在左/右侧，每图询问“颜色”和“哪一侧”。

[Visual Instruction Tuning](https://arxiv.org/abs/2304.08485v2)与[作者实现](https://github.com/haotian-liu/LLaVA)提供视觉编码器接语言模型、分阶段训练的原始路线。本章只使用架构思路，冻结随机塔、更新随机LLM的配方与原论文不同，结果不能替代真实指令模型评测。

## 37.2 数据、接口与目标

六种场景有独立位置抖动、背景噪声。训练120张图/240问题，留出60张图/120问题；seed独立，亮度0.9与0.75。每种场景都在两侧出现，因此检验扰动泛化，不检验未见属性组合泛化。同图两个问题保持同一集合。

词表人为定义：BOS=1，问题2/3，答案4–8，图像占位符15。patch8产生16个视觉位置；输入BOS＋16占位符＋问题＋答案，仅答案保留label。推理删掉答案，取问题末尾logit，排除答案泄漏。闭合词表不代表自然语言tokenizer。

```mermaid
flowchart LR
 P[受控像素] --> V[冻结随机CLIP]
 V --> C[训练连接器]
 Q[离散问题] --> L[训练Llama与输出头]
 C --> L --> A[一个答案ID]
```

[固定HF文档](https://huggingface.co/docs/transformers/v4.55.4/en/model_doc/llava)说明占位符与特征接口；本机4.55.2。视觉32宽2层，语言64宽2层，视觉−2层去CLS后接入。配置是教学设定，不是官方权重配置。

## 37.3 实际训练与结果

单RTX5090、FP32/eager、AdamW lr0.001、weight_decay0、batch24、clip_grad_norm1，800步有放回采样。冻结[^freeze]的视觉塔参数逐一比较完全不变；train时单独设视觉塔eval。优化连接器和语言参数，真实answer-only交叉熵如下。

![实际loss与20步均值](figures/ch37_training.png)

| 留出条件 | 训练后总准确率 | 颜色 | 位置 |
|---|---|---|---|
| 正常图像 | 1.000 | 1.000 | 1.000 |
| 滚动错配一个场景 | 0.250 | 0.500 | 0 |
| 空白图像 | 0.417 | 0.333 | 0.500 |

训练前正常集三项均0。第1/100/400/800步loss为2.883546/0.140854/0.002846/0.000753。错配滚动两行、保持同图两个问题，部分颜色未变，颜色准确率不是0。空白结果体现类别先验与问题约束，不代表识别能力。正常图片正确、视觉破坏后下降，支持本任务视觉依赖。

## 37.4 复现和迁移

先执行练习，再运行 `python exercises/07-audio-omni/plot_37_training.py`。权重与loss存入本书忽略目录 `.exercise-artifacts/`，供第38章使用；不入库，缺文件时重跑本章。

迁移到预训练模型需对应processor/tokenizer/template、按来源分组拆分、增加未见位置/形状/关系/拒答评测，保存checkpoint与评测版本。不能把这个留出集的准确率扩展为通用能力。

> 实际训通组合模型并验收视觉消融，未进行自然图片指令微调、多轮对话或开放文本生成。上述原始论文、作者仓库及固定HF文档查阅日期2026-10-13。

[^freeze]: [冻结策略](../../glossary.md#freezing-policy)，本章冻结随机视觉塔而训练连接器与语言部分。

## 37.5 思考题

1. 同图两个问题为什么必须一起拆分？
2. 评测为何删答案token？
3. 100%留出准确率证明什么？

> 📖 **参考答案**：[Q1](../../qa/37-train-mini-vlm-qa.md#q1) · [Q2](../../qa/37-train-mini-vlm-qa.md#q2) · [Q3](../../qa/37-train-mini-vlm-qa.md#q3)

## 37.6 代码与实际输出

在本书目录运行 `python scripts/run_exercises.py 37`。

<!-- CODE:exercises/07-audio-omni/37_train_vlm.py START -->
```python
"""实际训练随机tiny HF CLIP+Llama：两种问题、六种场景。"""
from pathlib import Path
import numpy as np
import torch
import transformers
from transformers import CLIPVisionConfig,LlamaConfig,LlavaConfig,LlavaForConditionalGeneration


def make_model():
    torch.manual_seed(37)
    v=CLIPVisionConfig(image_size=32,patch_size=8,hidden_size=32,intermediate_size=64,
                      num_hidden_layers=2,num_attention_heads=4,attention_dropout=0.)
    t=LlamaConfig(vocab_size=16,hidden_size=64,intermediate_size=128,num_hidden_layers=2,
                  num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=64,pad_token_id=0)
    cfg=LlavaConfig(vision_config=v.to_dict(),text_config=t.to_dict(),image_token_index=15,
                    image_seq_length=16,vision_feature_layer=-2,vision_feature_select_strategy='default')
    cfg._attn_implementation='eager'
    m=LlavaForConditionalGeneration(cfg); m.vision_tower.requires_grad_(False)
    return m


def data(seed,repeats,brightness):
    rng=torch.Generator().manual_seed(seed); pixels=[]; questions=[]; targets=[]
    for _ in range(repeats):
        for color in range(3):
            for side in range(2):
                # 同一图配两个问题；按场景而非问题拆分。背景/位置抖动为seed独立。
                image=.02*torch.rand(3,32,32,generator=rng)
                y=int(torch.randint(6,13,(1,),generator=rng)); x=2+18*side+int(torch.randint(0,3,(1,),generator=rng))
                image[color,y:y+10,x:x+10]=brightness
                for question in (2,3):
                    pixels.append(image*2-1); questions.append(question)
                    targets.append(4+color if question==2 else 7+side)
    ids=torch.tensor([[1]+[15]*16+[q,target] for q,target in zip(questions,targets)])
    labels=torch.full_like(ids,-100); labels[:,-1]=ids[:,-1]
    return {'input_ids':ids,'pixel_values':torch.stack(pixels),'labels':labels}


@torch.inference_mode()
def evaluate(model,batch,mode='normal'):
    pixels=batch['pixel_values']
    if mode=='swapped': pixels=pixels.roll(2,0)
    if mode=='blank': pixels=torch.full_like(pixels,-1)
    model.eval()
    logits=model(input_ids=batch['input_ids'][:,:-1],pixel_values=pixels,use_cache=False).logits[:,-1]
    correct=logits.argmax(-1)==batch['labels'][:,-1]
    return [correct.float().mean().item()]+[correct[batch['input_ids'][:,-2]==q].float().mean().item() for q in (2,3)]


def main():
    torch.set_num_threads(1); torch.backends.cuda.matmul.allow_tf32=False
    device='cuda' if torch.cuda.is_available() else 'cpu'; m=make_model().to(device)
    train={k:v.to(device) for k,v in data(371,20,.9).items()}
    heldout={k:v.to(device) for k,v in data(372,10,.75).items()}
    frozen={n:p.detach().clone() for n,p in m.vision_tower.named_parameters()}
    print(f'actual {device} FP32, transformers={transformers.__version__}, random tiny CLIP+Llama; train={len(train["labels"])}, heldout={len(heldout["labels"])} questions')
    print('accuracy [overall,color,side] before:',evaluate(m,heldout))
    optimizer=torch.optim.AdamW((p for p in m.parameters() if p.requires_grad),lr=.001,weight_decay=0.)
    rng=torch.Generator().manual_seed(373); history=[]
    for step in range(800):
        m.train(); m.vision_tower.eval(); index=torch.randint(len(train['labels']),(24,),generator=rng).to(device)
        batch={k:v[index] for k,v in train.items()}
        optimizer.zero_grad(set_to_none=True); loss=m(**batch,use_cache=False).loss
        loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.); optimizer.step()
        history.append(loss.item())
        if step in (0,99,399,799): print(f'actual step={step+1}, answer_only_loss={loss.item():.6f}')
    for n,p in m.vision_tower.named_parameters(): assert torch.equal(p,frozen[n])
    for mode in ('normal','swapped','blank'): print(f'heldout {mode}:',evaluate(m,heldout,mode))
    assert evaluate(m,heldout)[0]>.95
    base=Path(__file__).resolve().parents[2]; artifacts=base/'.exercise-artifacts'; artifacts.mkdir(exist_ok=True)
    torch.save({'state_dict':{k:v.detach().cpu() for k,v in m.state_dict().items()},'steps':800},artifacts/'mm37_model.pt')
    np.savez(artifacts/'mm37_history.npz',loss=np.array(history))
    print('frozen vision exact unchanged; saved ignored relative .exercise-artifacts/mm37_model.pt for chapter38')
    print('任务为受控图像属性问答，不是预训练CLIP、自然语言、真实图片或通用VLM能力。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/07-audio-omni/37_train_vlm.py END -->

<!-- OUTPUT:exercises/07-audio-omni/outputs/37_train_vlm.txt START -->
```text
actual cuda FP32, transformers=4.55.2, random tiny CLIP+Llama; train=240, heldout=120 questions
accuracy [overall,color,side] before: [0.0, 0.0, 0.0]
actual step=1, answer_only_loss=2.883546
actual step=100, answer_only_loss=0.140854
actual step=400, answer_only_loss=0.002846
actual step=800, answer_only_loss=0.000753
heldout normal: [1.0, 1.0, 1.0]
heldout swapped: [0.25, 0.5, 0.0]
heldout blank: [0.4166666865348816, 0.3333333432674408, 0.5]
frozen vision exact unchanged; saved ignored relative .exercise-artifacts/mm37_model.pt for chapter38
任务为受控图像属性问答，不是预训练CLIP、自然语言、真实图片或通用VLM能力。
```
<!-- OUTPUT:exercises/07-audio-omni/outputs/37_train_vlm.txt END -->
