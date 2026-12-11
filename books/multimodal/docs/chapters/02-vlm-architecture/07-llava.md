# 第 7 章 LLaVA系：简单接入与训练配方怎样配合

> 从文本世界类比：SFT仍预测assistant回答，但上下文中有一段从视觉塔来的连续向量，不由普通词表embedding产生。

## 7.1 先固定讨论的是哪一代

本章比较原始LLaVA与LLaVA-1.5，前向验证固定transformers4.55.2的LLaVA实现。[1][2][3]
不把OneVision、AnyRes或后续系列混为同一结构；动态分辨率在下一章展开。
原始路线使用CLIP视觉特征、linear projector与语言模型；1.5改进包含两层MLP、视觉分辨率和任务数据。[1][2]
“架构简单”描述模块连接，不能推出它不需要训练、数据筛选或评测。

## 7.2 一个图像标记最终怎样成为多个向量

图像占位符[^placeholder]在用户界面可以只有一个符号，但进入模型的展开后输入要容纳对应视觉向量。
processor、特征选层、CLS去留与projector必须约定一致。[3]

[^placeholder]: [图像占位符](../../glossary.md#image-placeholder)

```mermaid
flowchart LR
    I["图像pixel tensor"] --> V["视觉塔hidden states"] --> S["选层/去CLS"] --> P["MLP projector"]
    T["展开后的input IDs"] --> E["文本embedding"]
    P --> R["替换图像占位位置"]
    E --> R --> L["因果语言模型"] --> O["logits / answer loss"]
```

本章tiny模型image16²、patch8、视觉序列5=CLS+4patch。
选倒数第二个hidden state并去CLS，得到[1,4,32]，projector输出仍是[1,4,32]。
输入 `[BOS,IMG,IMG,IMG,IMG,question,answer1,answer2]` 长8，输出logits[1,8,64]。
ID只是自拟小词表符号，没有真实tokenizer语义。
手工运行视觉塔、选层、投影、替换和语言模型，与HF整体forward最大logit差为0。
4个视觉特征对应3个占位符时，固定HF接口明确拒绝；不能静默截断来“让它能跑”。

## 7.3 预测回答，不预测图像占位符

原论文将assistant回答及终止相关token作为自回归目标，其他上下文不贡献同样的目标项。[1]
在HF接口中可用labels=-100忽略相应位置；语言模型shift后，位置i的logit预测i+1。[3]
本章只保留最后两个回答ID作为目标，独立CE与模型loss一致，为4.074197，共2个有效目标。
这个数字来自随机权重，不代表描述质量或训练收敛。

| 序列位置 | 输入内容 | label |
|---|---|---|
| 0 | BOS | −100 |
| 1–4 | 视觉占位位置 | −100 |
| 5 | question | −100 |
| 6–7 | 两个answer IDs | 对应ID |

忽略某位置label不代表删除它的输入：图像与问题仍可影响回答的hidden state与梯度。
也不要额外提前shift labels再让模型内部shift一次。
真实多轮数据还需正确的template、角色和结束符；本章没有使用真实对话模板。

## 7.4 两阶段不是“两次随便训一下”

原始LLaVA第一阶段冻结视觉塔和LLM，只训练projector，以caption相关目标建立接入；
第二阶段继续冻结视觉塔，更新projector与LLM，使用指令数据。[1]
论文的“end-to-end”阶段名称不代表视觉塔也解冻。
作者1.5脚本另外给出其具体MLP配置与训练选项；实际运行要读选定版本脚本，不能凭阶段名字猜参数。[4][5]

本章在同一个随机tiny模型上串行进行两次单步SGD，仅验证更新范围：

| 策略 | 视觉塔最大参数变化 | projector变化 | language/head变化 |
|---|---:|---:|---:|
| projector only | 0 | 2.840e−2 | 0 |
| projector+language | 0 | 2.979e−3 | 1.353e−2 |

两步不是独立相同初始化的质量对比，不应拿梯度大小/变化幅度比较两阶段优劣。
冻结参数grad为None、实际值未变，比单看optimizer列表更直接。
后续训练章节会讨论学习率、参数组、数据与阶段验收，本章不复现论文训练规模。

## 7.5 指令数据教的是“按问题输出”

caption描述场景，VQA/指令还规定问题、回答形式与信息选择。
原始论文用caption与bounding boxes作为文本教师的输入，构造视觉相关指令；
不应误记为教师在该构造流程中直接读取图像。[1]
LLaVA-1.5论文讨论任务导向VQA与response formatting等改进。[2]
这些是作者报告，不是本章做过的消融实验，也不证明“换MLP”单独解释所有效果。

有答案不等于视觉上有证据：caption/box遗漏、合成教师错误和答案格式冲突仍需审查。
数据侧的问题将在第三部分展开。

## 7.6 接入成功之后还要验证什么

先核对占位符与视觉feature数量、顺序和有效区，再检查label mask/shift与参数更新。
如果这些都通过，再用指定任务评估原图/错图/无图、回答格式与grounding。
随机tiny前向只证明接口与梯度运作，不能回答“是否真的利用视觉”或“是否理解指令”。
本章没有下载预训练权重、训练caption、运行质量榜单或计算吞吐。

## 7.7 思考题

1. 一张图在界面上只有一个标记，为何本章模型输入需要4个视觉位置？
2. 图像label为−100，为何projector仍有梯度？
3. 原始论文第二阶段“end-to-end”是否更新视觉塔？实验怎样确认冻结？

> 📖 **参考答案**：[Q1](../../qa/07-llava-qa.md#q1) · [Q2](../../qa/07-llava-qa.md#q2) · [Q3](../../qa/07-llava-qa.md#q3)

## 7.8 一手资料

查阅日期：2026-10-12。架构/阶段以指定论文为准，HF接入与本机手工路径核对；作者脚本为查阅时main快照。

1. [Visual Instruction Tuning §3–4](https://arxiv.org/html/2304.08485v2)。
2. [Improved Baselines with Visual Instruction Tuning](https://arxiv.org/html/2310.03744v2)。
3. [transformers v4.55.2 LLaVA](https://github.com/huggingface/transformers/blob/v4.55.2/src/transformers/models/llava/modeling_llava.py)。
4. [LLaVA作者1.5 pretrain脚本](https://github.com/haotian-liu/LLaVA/blob/main/scripts/v1_5/pretrain.sh)。
5. [LLaVA作者1.5 finetune脚本](https://github.com/haotian-liu/LLaVA/blob/main/scripts/v1_5/finetune.sh)。

## 7.9 附录：代码与真实输出

本书目录运行 `python scripts/run_exercises.py 07`，随机小配置无需权重；CUDA优先、CPU可回退。

<!-- CODE:exercises/02-vlm-architecture/07_llava.py START -->
```python
"""随机tiny HF LLaVA：手工接入等价、answer-only loss、两种冻结策略。"""
import torch
import torch.nn.functional as F
import transformers
from transformers import CLIPVisionConfig,LlamaConfig,LlavaConfig,LlavaForConditionalGeneration


def main():
    torch.manual_seed(7); torch.set_num_threads(1)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    vision=CLIPVisionConfig(image_size=16,patch_size=8,hidden_size=32,intermediate_size=64,
                           num_hidden_layers=2,num_attention_heads=4,attention_dropout=0.)
    text=LlamaConfig(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
                     num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=128,
                     attention_dropout=0.,pad_token_id=0)
    config=LlavaConfig(vision_config=vision.to_dict(),text_config=text.to_dict(),
                       image_token_index=63,image_seq_length=4,vision_feature_layer=-2,
                       vision_feature_select_strategy='default')
    model=LlavaForConditionalGeneration(config).to(device).eval()
    ids=torch.tensor([[1,63,63,63,63,7,8,9]],device=device)
    attention=torch.ones_like(ids); labels=torch.full_like(ids,-100); labels[:,6:]=ids[:,6:]
    pixels=torch.randn(1,3,16,16,device=device)
    with torch.no_grad():
        output=model(input_ids=ids,pixel_values=pixels,attention_mask=attention,labels=labels,use_cache=False)
        tower=model.vision_tower(pixels,output_hidden_states=True)
        patches=tower.hidden_states[-2][:,1:]
        projected=model.multi_modal_projector(patches)
        embedded=model.get_input_embeddings()(ids).clone(); embedded[:,1:5]=projected
        hidden=model.language_model(inputs_embeds=embedded,attention_mask=attention,use_cache=False).last_hidden_state
        independent=model.lm_head(hidden)
        torch.testing.assert_close(output.logits,independent,rtol=1e-5,atol=1e-6)
        independent_loss=F.cross_entropy(independent[:,:-1].reshape(-1,64),labels[:,1:].reshape(-1),ignore_index=-100)
        torch.testing.assert_close(output.loss,independent_loss)
        print(f'device={device}, transformers={transformers.__version__}; random tiny CLIP+Llama, no weights downloaded')
        print(f'vision sequence={list(tower.last_hidden_state.shape)}, selected_patches={list(patches.shape)}, projected={list(projected.shape)}, logits={list(output.logits.shape)}')
        print(f'manual insertion logits max_error={(output.logits-independent).abs().max().item():.3e}; shifted answer-only CE={output.loss.item():.6f}; effective_targets={(labels[:,1:]!=-100).sum().item()}')
    for stage in ('projector_only','projector_plus_language'):
        model.requires_grad_(False); model.multi_modal_projector.requires_grad_(True)
        if stage=='projector_plus_language':
            model.language_model.requires_grad_(True); model.lm_head.requires_grad_(True)
        model.zero_grad(set_to_none=True)
        before={name:p.detach().clone() for name,p in model.named_parameters()}
        optimizer=torch.optim.SGD((p for p in model.parameters() if p.requires_grad),lr=.01)
        model(input_ids=ids,pixel_values=pixels,attention_mask=attention,labels=labels,use_cache=False).loss.backward()
        projection_norm=sum(p.grad.float().square().sum() for p in model.multi_modal_projector.parameters()).sqrt().item()
        assert projection_norm>0 and all(p.grad is None for p in model.vision_tower.parameters())
        has_language_grad=any(p.grad is not None for p in model.language_model.parameters())
        assert has_language_grad==(stage=='projector_plus_language')
        optimizer.step()
        changes={name:(p-before[name]).abs().max().item() for name,p in model.named_parameters()}
        visual_change=max(v for k,v in changes.items() if k.startswith('model.vision_tower.'))
        projection_change=max(v for k,v in changes.items() if k.startswith('model.multi_modal_projector.'))
        language_change=max(v for k,v in changes.items() if k.startswith('model.language_model.') or k.startswith('lm_head.'))
        assert visual_change==0 and projection_change>0
        assert (language_change>0)==(stage=='projector_plus_language')
        print(f'{stage}: projector_grad_norm={projection_norm:.6f}; update_max vision={visual_change:.3e}, projector={projection_change:.3e}, language/head={language_change:.3e}')
    bad=ids.clone(); bad[:,4]=6
    try: model(input_ids=bad,pixel_values=pixels,use_cache=False)
    except ValueError as error:
        assert 'Image features and image tokens do not match' in str(error)
        print('placeholder 3 vs features 4: explicit mismatch rejected PASS')
    else: raise AssertionError('mismatched placeholders accepted')
    print('只验证接入、mask和更新范围；不是预训练LLaVA、真实caption训练或指令理解质量复现。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/02-vlm-architecture/07_llava.py END -->

<!-- OUTPUT:exercises/02-vlm-architecture/outputs/07_llava.txt START -->
```text
device=cuda, transformers=4.55.2; random tiny CLIP+Llama, no weights downloaded
vision sequence=[1, 5, 32], selected_patches=[1, 4, 32], projected=[1, 4, 32], logits=[1, 8, 64]
manual insertion logits max_error=0.000e+00; shifted answer-only CE=4.074197; effective_targets=2
projector_only: projector_grad_norm=6.870706; update_max vision=0.000e+00, projector=2.840e-02, language/head=0.000e+00
projector_plus_language: projector_grad_norm=0.906312; update_max vision=0.000e+00, projector=2.979e-03, language/head=1.353e-02
placeholder 3 vs features 4: explicit mismatch rejected PASS
只验证接入、mask和更新范围；不是预训练LLaVA、真实caption训练或指令理解质量复现。
```
<!-- OUTPUT:exercises/02-vlm-architecture/outputs/07_llava.txt END -->
