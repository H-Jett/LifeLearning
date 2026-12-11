# 第 15 章 偏好对齐与幻觉：偏好必须依赖视觉证据

> 从文本世界类比：更受欢迎的回答不自动更真实；多模态还要确认它真的依据当前图像，而不是只学措辞和先验。

## 15.1 先分清反馈是什么

视觉幻觉[^hallucination]包括把不可见/不存在的对象、数量、属性或关系说成事实；
标注时还需区分错误、图像本就模糊和问题证据不足。

[^hallucination]: [视觉幻觉](../../glossary.md#visual-hallucination)

偏好pair为同图同问题下的chosen/rejected回答，最好说明偏好原因：正确事实、细节、格式还是礼貌。
若评审者不看图，只按流畅程度排序，数据本身就不能可靠教出视觉grounding。
本章讨论原始DPO[^dpo]、RLHF导读与多模态反馈，未训练实际VLM。

[^dpo]: [DPO](../../glossary.md#dpo)

| 路线 | 主要训练信号 | 本章实际做了什么 |
|---|---|---|
| RM+RLHF | 比较训练reward，再优化policy | 论文导读，未跑RM/PPO |
| DPO | 固定reference与chosen/rejected log概率比 | CPU两个条件ID的符号训练 |
| mDPO / RLHF-V | 更多视觉条件或细粒度修正设计 | 原论文/作者实现导读，未完整复现 |

传统RLHF流程可见原始InstructGPT论文；DPO将特定偏好优化转成直接的分类式目标。[1][2]
名字含RLHF的视觉方法不保证其优化器一定是PPO，需看具体目标。

## 15.2 多模态DPO的条件应一致

设x=(image,question)，yw/yl为chosen/rejected，reference固定：

```text
ratio(y) = log policy(y|x) - log reference(y|x)
margin = beta * (ratio(yw) - ratio(yl))
loss = -log sigmoid(margin) = softplus(-margin)
```

公式对应原始DPO与多模态条件写法。[2][3]
policy/reference都使用相同图、问题、模板与回答边界，不应一边带图、一边无图。
自回归序列log概率按回答token求和，不把图像/提示位置当作生成答案的目标。
换成平均log概率会改变目标，不能静默当原始公式。

本章示例A有三个token概率0.8，sum logp=−0.669431，mean=−0.223144；B单token概率0.6，logp=−0.510826。
sum与mean下排名相反。这个演示没有加reference校正，只说明归约改变排序，不是一次DPO训练结论。
长度偏差如何处理可采用另外定义的方法，但应明确是哪个目标与实现。

## 15.3 条件依赖的最小实验

两个受控观察ID给出相反偏好：ID0偏好符号0，ID1偏好符号1。
conditioned policy用两行logits，image-blind policy共用一行；reference为固定均匀分布。
Adam120步、beta=.5，每步softplus结果都与BCE-with-logits独立对照。

| policy | 初始/最终loss | chosen概率 |
|---|---|---|
| 保留条件ID | 0.693147→0.012747 | 两项均0.999839 |
| 不保留条件ID | 0.693147→0.693147 | 两项均0.5 |

模型没有图片，两个ID也没有视觉语义；它验证矛盾偏好需要条件信息，不证明VLM学会grounding。
实际偏好集若回答质量可由问题/措辞猜出，去图仍可能改善偏好指标。
mDPO原论文研究这种忽略图像条件的问题，并加入图像偏好与reward anchor设计。[3][4]
这些是作者的研究结果，不是本章已复现的质量提升。

## 15.4 相对偏好提升不保证chosen绝对概率上升

构造reference概率[.4,.3,.3]，policy变[.35,.1,.55]，chosen为0、rejected为1。
chosen从.4降至.35，但rejected降得更多，beta-scaled margin为0.482540>0。
这是实际算术反例，不是本章optimizer某一步的输出。
因此margin、chosen likelihood与任务正确率应分别监控。
reference是固定模型，不代表任何域的ground-truth reward；beta与数据策略也需按目标验收。

## 15.5 细粒度修正比一句“较差”更具体

RLHF-V采用人类细粒度修正反馈，定位需纠正的片段并进行相应偏好学习。[5][6]
一个回答可能大部分正确，但数量或方位错误；整段排名难以区分该错与长度/风格。
构造数据时保留原回答、改动片段、支持证据与不确定性，避免把无证据细节当更优答案。
本章没有调用人类/AI评审服务，未标注真实图片或运行RLHF-V。

```mermaid
flowchart LR
    I["图像 + 问题"] --> R["候选回答"] --> C["核对事实/片段/格式"] --> P["带原因的偏好/修正"] --> O["优化"] --> E["独立视觉验收"]
    I --> C
```

## 15.6 少说“有”也可能只是退化

POPE将对象幻觉转成存在性问答评测，并讨论对象选择/语言偏差。[7]
本章6个教学问题含2个存在、4个不存在。
一个示例预测accuracy=2/3、precision=.5、recall=1；永远回答“没有”也accuracy=2/3，但recall=0。
不能只看总准确率或“肯定不存在的幻觉少了”就称模型更可靠。
还应检查存在对象的召回、细节正确性、拒答/不确定比例和其他任务保持。
这些是评测设计原则；本章小数值不是POPE/VLM实测成绩。

## 15.7 思考题

1. chosen/rejected与reference为什么要使用一致的图像与回答边界？
2. 正margin为什么不保证chosen概率上升或视觉事实更正确？
3. 永远回答“没有”怎样欺骗单一准确率指标？

> 📖 **参考答案**：[Q1](../../qa/15-preference-grounding-qa.md#q1) · [Q2](../../qa/15-preference-grounding-qa.md#q2) · [Q3](../../qa/15-preference-grounding-qa.md#q3)

## 15.8 一手资料

查阅日期：2026-10-13。偏好公式跨DPO/mDPO论文核对；多模态方法交叉查作者实现，实验仅为小条件模型。

1. [InstructGPT论文§3](https://arxiv.org/html/2203.02155v1)。
2. [DPO原论文](https://arxiv.org/html/2305.18290v2)。
3. [mDPO原论文](https://arxiv.org/html/2406.11839v2)。
4. [mDPO作者仓库](https://github.com/luka-group/mDPO)。
5. [RLHF-V原论文](https://arxiv.org/html/2312.00849v2)。
6. [RLHF-V作者仓库](https://github.com/RLHF-V/RLHF-V)。
7. [POPE原论文](https://arxiv.org/html/2305.10355v2)。

## 15.9 附录：代码与真实输出

本书目录运行 `python scripts/run_exercises.py 15`，仅CPU PyTorch，无需权重或偏好数据下载。

<!-- CODE:exercises/03-training-paradigms/15_preference_grounding.py START -->
```python
"""CPU DPO公式与条件依赖反例；两观察ID不是图片，不复现RLHF/VLM质量。"""
import torch
import torch.nn.functional as F


def train(conditional):
    logits=torch.nn.Parameter(torch.zeros(2 if conditional else 1,2,dtype=torch.float64))
    reference=torch.full((2,2),-torch.log(torch.tensor(2.,dtype=torch.float64))).detach()
    chosen=torch.tensor([0,1]); rejected=1-chosen; rows=torch.arange(2)
    optimizer=torch.optim.Adam([logits],lr=.1)
    first=None
    for _ in range(120):
        probabilities=F.log_softmax(logits if conditional else logits.expand(2,-1),-1)
        ratio=probabilities-reference
        margin=.5*(ratio[rows,chosen]-ratio[rows,rejected])
        loss=F.softplus(-margin).mean()
        independent=F.binary_cross_entropy_with_logits(margin,torch.ones_like(margin))
        torch.testing.assert_close(loss,independent,rtol=1e-12,atol=1e-12)
        if first is None: first=loss.item()
        optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
    final=F.softmax(logits if conditional else logits.expand(2,-1),-1).detach()
    correct=final[rows,chosen]
    if conditional: assert (correct>.99).all()
    else: torch.testing.assert_close(correct,torch.full_like(correct,.5))
    assert not reference.requires_grad
    print(f'conditional={conditional}, steps=120, beta=.5, loss_first={first:.6f}, loss_last={loss.item():.6f}, chosen_probabilities={correct.tolist()}, reference_frozen=True')


def main():
    torch.manual_seed(15); torch.set_num_threads(1)
    print(f'CPU preference mechanics, torch={torch.__version__}; two synthetic observation IDs with opposite preferred symbols')
    train(True); train(False)
    ref=torch.tensor([.4,.3,.3],dtype=torch.float64)
    policy=torch.tensor([.35,.1,.55],dtype=torch.float64)
    margin=.5*((policy[0]/ref[0]).log()-(policy[1]/ref[1]).log())
    assert policy[0]<ref[0] and margin>0
    print(f'constructed relative preference: chosen_prob .4->.35, rejected .3->.1, beta-scaled_margin={margin.item():.6f}>0; positive margin does not guarantee chosen absolute probability rises')
    a=torch.log(torch.tensor([.8,.8,.8],dtype=torch.float64))
    b=torch.log(torch.tensor([.6],dtype=torch.float64))
    assert a.sum()<b.sum() and a.mean()>b.mean()
    print(f'sequence A token_probs=.8,.8,.8: sum_logp={a.sum().item():.6f}, mean_logp={a.mean().item():.6f}; B token_prob=.6: sum_logp={b.sum().item():.6f}; ranking flips with mean; no DPO reference correction in this illustration')
    truth=torch.tensor([1,0,1,0,0,0],dtype=torch.bool)
    predictions=torch.tensor([1,1,1,0,1,0],dtype=torch.bool)
    tp=(truth&predictions).sum().item(); fp=((~truth)&predictions).sum().item()
    recall=tp/truth.sum().item(); precision=tp/(tp+fp)
    accuracy=(truth==predictions).double().mean().item()
    all_no=(~truth).double().mean().item()
    print(f'toy object questions: accuracy={accuracy:.6f}, precision={precision:.6f}, recall={recall:.6f}; always_no accuracy={all_no:.6f}, recall=0')
    print('偏好优化仅拟合两个条件ID的符号，不证明grounding或消除幻觉；未跑奖励模型、PPO、mDPO或RLHF-V。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/03-training-paradigms/15_preference_grounding.py END -->

<!-- OUTPUT:exercises/03-training-paradigms/outputs/15_preference_grounding.txt START -->
```text
CPU preference mechanics, torch=2.8.0a0+5228986c39.nv25.05; two synthetic observation IDs with opposite preferred symbols
conditional=True, steps=120, beta=.5, loss_first=0.693147, loss_last=0.012747, chosen_probabilities=[0.999838921755123, 0.999838921755123], reference_frozen=True
conditional=False, steps=120, beta=.5, loss_first=0.693147, loss_last=0.693147, chosen_probabilities=[0.5, 0.5], reference_frozen=True
constructed relative preference: chosen_prob .4->.35, rejected .3->.1, beta-scaled_margin=0.482540>0; positive margin does not guarantee chosen absolute probability rises
sequence A token_probs=.8,.8,.8: sum_logp=-0.669431, mean_logp=-0.223144; B token_prob=.6: sum_logp=-0.510826; ranking flips with mean; no DPO reference correction in this illustration
toy object questions: accuracy=0.666667, precision=0.500000, recall=1.000000; always_no accuracy=0.666667, recall=0
偏好优化仅拟合两个条件ID的符号，不证明grounding或消除幻觉；未跑奖励模型、PPO、mDPO或RLHF-V。
```
<!-- OUTPUT:exercises/03-training-paradigms/outputs/15_preference_grounding.txt END -->
