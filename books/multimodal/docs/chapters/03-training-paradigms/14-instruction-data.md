# 第 14 章 指令数据构造：任务证据与监督位置一起验收

> 从文本世界类比：有question/answer JSON还不等于SFT样本正确；视觉任务还要保证答案依据在变换后的观察中存在。

## 14.1 从目标能力倒推数据

指令监督[^instruction]需要图/帧、问题、回答、证据与输出契约。
caption、OCR、图表和定位不能只换一个任务名字后使用同一类标签。

[^instruction]: [指令监督契约](../../glossary.md#instruction-contract)

| 能力 | 问题/回答类型 | 必须有的证据 |
|---|---|---|
| OCR | 抄写指定文字、字段 | 可见字符、顺序和标注粒度 |
| 图表 | 比较、求和、比例 | 轴/单位/legend与对应数据 |
| 定位 | 描述对应box/point | 对象身份、坐标空间与变换 |
| 多轮 | 追问与纠正 | 各轮可访问的图像及引用关系 |

TextVQA研究阅读与视觉推理，[1] ChartQA强调图表视觉/逻辑问答，[2][3] 
referring表达任务需要从语言定位对象。[4]
这些任务定义说明监督不同，不是把本章符号测试称为完整数据集质量评测。

## 14.2 可解析标签也要核对观察

合成图表可从绘图数据推导答案，OCR可从生成的字符得到文字目标，定位可从绘图几何得到box。
但还要检查字体/分辨率、遮挡、crop、单位及歧义：metadata正确不保证生成图像可读。
本章4/7→11仅从给定标量metadata生成受控答案，没有真的画/读图表。
BLUE也只是受控词表中的目标符号，没有OCR模型在本章识别文字。

如果使用外部教师合成数据，保留教师版本、prompt与证据来源；
自洽长解释不能单独证明视觉grounding，特别是caption不包含的问题细节。
不要强迫teacher对不存在/看不清的证据给确定答案。

## 14.3 坐标跟着图像变换

本章坐标采用连续pixel坐标、box=(x1,y1,x2,y2)，不是模型统一默认约定。
原图800×400，等比缩放0.56到448×224，再中心crop减去x偏移112：

```text
x' = scale*x - crop_x
y' = scale*y - crop_y
```

原box[240,100,400,220]→[22.4,56,112,123.2]，逆映射与原坐标对齐。
左边缘box[0,0,80,100]裁剪后完全不可见，clip后面积为0，原定位答案不能继续作为可见对象目标。
该实验仅验证几何，不运行图片、检测或定位模型。
若采用归一化0..1/0..1000等坐标，必须另外定义基于哪张图的宽高，不能先归一化原图再忘记crop。

```mermaid
flowchart LR
    A["原图/原box"] --> B["同一resize/crop/pad变换"] --> C["可见区域与新坐标"] --> D["任务答案仍有效？"]
    D -->|是| E["生成对应监督"]
    D -->|否| F["标记/重构问题，避免不可见目标"]
```

## 14.4 多轮：哪些位置真正计入loss

实际运行transformers4.55.2 `PreTrainedTokenizerFast.apply_chat_template`，
后端为本章自拟WhitespaceSplit词表，模板使用generation区间返回assistant mask。[5]
不是预训练VLM tokenizer，也未让processor展开真实图片；两个[IMG]位置是人为配置。

system/user/图像作为上下文，assistant答案及本章约定的结束符才作为目标：

| 轮次 | 内容 | 本章是否监督 |
|---|---|---|
| system | use visual evidence | 否 |
| user | [IMG] [IMG] read word | 否 |
| assistant | BLUE [END] | 是 |
| user | sum bars 4 7 | 否 |
| assistant | 11 [END] | 是 |

真实mask选出BLUE、[END]、11、[END]，共4个目标；shift后仍4个。
结束符是否作为目标由模型/template训练约定决定，不推广本章自拟[END]到全部VLM。
截断到前10个位置后没有回答目标，不能把空mean当正常训练loss。

## 14.5 generation的字符边界也会出错

本章负例只把generation区间末尾的空白放回区间内部。
该WhitespaceSplit tokenizer不给末尾空白token offset；
固定HF4.55.2实现对generation结束字符查不到token时，mask范围延伸至序列尾。[5]
实际负例目标数变11，连后面的[USER]与问题都被标为assistant。
将末尾空白放在generation区间外后，目标严格回到4个。

这是特定版本、模板与tokenizer的可复现反例，不声称所有模板会同样失败。
本章修正自拟模板，没有改第三方库。真实任务应打印选中的目标token，
分别验证多轮、特殊符号与截断，而非只看到API返回mask就认定正确。
升级/换tokenizer后重新跑边界用例。

## 14.6 结构化回答与任务混合

OCR需要字符/字段契约，图表答案需要单位/数值容差，定位需要box格式/坐标约定，多轮需要角色引用。
模型可以学会输出漂亮JSON却仍填错值，因此格式通过与证据正确要分别统计。
混合任务时记录每类有效样本/目标数和失败情况；长解释可能占更多loss权重，需明确按token或按样本归约。
本章没有提出通用采样比例，也没有评估合成数据是否提升某个VLM。

## 14.7 思考题

1. 图表metadata推导的11为何还不能证明图像QA样本正确？
2. 原box裁剪后不可见，为什么不能只把坐标clip到合法范围？
3. mask返回后怎样核对多轮监督边界与截断？

> 📖 **参考答案**：[Q1](../../qa/14-instruction-data-qa.md#q1) · [Q2](../../qa/14-instruction-data-qa.md#q2) · [Q3](../../qa/14-instruction-data-qa.md#q3)

## 14.8 一手资料

查阅日期：2026-10-13。任务定义引用原始资料；坐标为本章定义与解析实验，mask由固定源码和实际接口交叉核对。

1. [TextVQA原论文](https://arxiv.org/html/1904.08920v2)。
2. [ChartQA论文摘要与原文入口](https://arxiv.org/abs/2203.10244)。
3. [ChartQA作者仓库](https://github.com/vis-nlp/ChartQA)。
4. [Referring expressions原论文](https://arxiv.org/html/1608.00272v3)、[作者refer接口](https://github.com/lichengunc/refer)。
5. [transformers v4.55.2 tokenization_utils_base](https://github.com/huggingface/transformers/blob/v4.55.2/src/transformers/tokenization_utils_base.py)：generation mask与char_to_token边界。

## 14.9 附录：代码与真实输出

本书目录运行 `python scripts/run_exercises.py 14`，CPU、自拟词表与模板，无需权重/外部teacher。

<!-- CODE:exercises/03-training-paradigms/14_instruction_data.py START -->
```python
"""真实HF chat-template assistant mask（自拟词表）及坐标映射；无模型语义测评。"""
import torch
import transformers
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast


def map_box(box,scale,crop_x,crop_y):
    x1,y1,x2,y2=box
    return [(x1*scale-crop_x),(y1*scale-crop_y),(x2*scale-crop_x),(y2*scale-crop_y)]


def main():
    torch.set_num_threads(1)
    tokens=['[UNK]','[BOS]','[SYSTEM]','[USER]','[ASSISTANT]','[END]','[IMG]',
            'use','visual','evidence','read','word','BLUE','sum','bars','4','7','11',
            'locate','box','22.4','56','112','123.2']
    backend=Tokenizer(WordLevel({word:i for i,word in enumerate(tokens)},unk_token='[UNK]'))
    backend.pre_tokenizer=WhitespaceSplit()
    tokenizer=PreTrainedTokenizerFast(tokenizer_object=backend,unk_token='[UNK]',bos_token='[BOS]',eos_token='[END]')
    tokenizer.chat_template="""[BOS] {% for message in messages %}[{{ message['role']|upper }}] {% if message['role']=='assistant' %}{% generation %}{{ message['content'] }} [END]{% endgeneration %} {% else %}{{ message['content'] }} [END] {% endif %}{% endfor %}"""
    messages=[{'role':'system','content':'use visual evidence'},
              {'role':'user','content':'[IMG] [IMG] read word'},
              {'role':'assistant','content':'BLUE'},
              {'role':'user','content':'sum bars 4 7'},
              {'role':'assistant','content':'11'}]
    result=tokenizer.apply_chat_template(messages,tokenize=True,return_dict=True,return_assistant_tokens_mask=True)
    ids=torch.tensor(result['input_ids']); mask=torch.tensor(result['assistant_masks'],dtype=torch.bool)
    labels=ids.clone(); labels[~mask]=-100
    selected=tokenizer.convert_ids_to_tokens(ids[mask].tolist())
    assert selected==['BLUE','[END]','11','[END]'] and (ids==tokenizer.convert_tokens_to_ids('[IMG]')).sum()==2
    assert not (ids==tokenizer.unk_token_id).any()
    print(f'transformers={transformers.__version__}; actual PreTrainedTokenizerFast, toy whitespace vocabulary')
    print(f'expanded_tokens={tokenizer.convert_ids_to_tokens(ids.tolist())}')
    print(f'assistant_targets={selected}, count={mask.sum().item()}, after_shift={(labels[1:]!=-100).sum().item()}, image_placeholders=2')
    # 固定版本+toy whitespace tokenizer：generation内的结尾空白没有token offset。
    good_template=tokenizer.chat_template
    tokenizer.chat_template=good_template.replace('[END]{% endgeneration %}','[END] {% endgeneration %}')
    bad=tokenizer.apply_chat_template(messages,tokenize=True,return_dict=True,return_assistant_tokens_mask=True)
    bad_tokens=tokenizer.convert_ids_to_tokens([i for i,m in zip(bad['input_ids'],bad['assistant_masks']) if m])
    assert '[USER]' in bad_tokens and len(bad_tokens)>len(selected)
    print(f'negative template trailing whitespace inside generation: target_count={len(bad_tokens)}, includes_user_marker=True; char-offset boundary regression detected')
    tokenizer.chat_template=good_template
    # 截断会变成只剩问题，不假装仍有有效监督。
    short=labels[:10]; assert not (short[1:]!=-100).any()
    print('truncate to first 10 positions: effective_targets=0; must reject/handle explicitly, not compute empty mean')
    box=[240.,100.,400.,220.]; mapped=map_box(box,.56,112.,0.)
    restored=[(mapped[0]+112)/.56,mapped[1]/.56,(mapped[2]+112)/.56,mapped[3]/.56]
    torch.testing.assert_close(torch.tensor(restored),torch.tensor(box))
    assert all(0<=coordinate<=224 for coordinate in mapped)
    edge=map_box([0.,0.,80.,100.],.56,112.,0.)
    clipped=[max(0.,min(224.,c)) for c in edge]
    assert clipped[2]<=clipped[0]
    print(f'800x400 ->448x224 ->center crop224: original_box={box}, mapped_box={mapped}, inverse_max_error={max(abs(a-b) for a,b in zip(restored,box)):.3e}')
    print(f'left edge box after crop/clipping={clipped}; empty visible region=True, old grounding answer invalid')
    values=[4,7]; expected_sum=sum(values); assert expected_sum==11
    print(f'controlled chart metadata bars={values}, derived_answer={expected_sum}; labels from supplied metadata, not model reading an actual chart')
    print('BLUE/11为受控符号目标；未运行OCR/图表模型，未使用预训练VLM词表/processor，未调用外部教师。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/03-training-paradigms/14_instruction_data.py END -->

<!-- OUTPUT:exercises/03-training-paradigms/outputs/14_instruction_data.txt START -->
```text
transformers=4.55.2; actual PreTrainedTokenizerFast, toy whitespace vocabulary
expanded_tokens=['[BOS]', '[SYSTEM]', 'use', 'visual', 'evidence', '[END]', '[USER]', '[IMG]', '[IMG]', 'read', 'word', '[END]', '[ASSISTANT]', 'BLUE', '[END]', '[USER]', 'sum', 'bars', '4', '7', '[END]', '[ASSISTANT]', '11', '[END]']
assistant_targets=['BLUE', '[END]', '11', '[END]'], count=4, after_shift=4, image_placeholders=2
negative template trailing whitespace inside generation: target_count=11, includes_user_marker=True; char-offset boundary regression detected
truncate to first 10 positions: effective_targets=0; must reject/handle explicitly, not compute empty mean
800x400 ->448x224 ->center crop224: original_box=[240.0, 100.0, 400.0, 220.0], mapped_box=[22.400000000000006, 56.00000000000001, 112.00000000000003, 123.20000000000002], inverse_max_error=0.000e+00
left edge box after crop/clipping=[0.0, 0.0, 0.0, 56.00000000000001]; empty visible region=True, old grounding answer invalid
controlled chart metadata bars=[4, 7], derived_answer=11; labels from supplied metadata, not model reading an actual chart
BLUE/11为受控符号目标；未运行OCR/图表模型，未使用预训练VLM词表/processor，未调用外部教师。
```
<!-- OUTPUT:exercises/03-training-paradigms/outputs/14_instruction_data.txt END -->
