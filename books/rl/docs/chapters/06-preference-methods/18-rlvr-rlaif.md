# 第18章 · 可验证奖励与RLAIF

## 18.1 奖励来源与更新算法分开

RLVR用可验证协议提供信号[^vr]，可接PPO、GRPO等更新；RLAIF用AI反馈提供偏好或评价，也可接不同训练方式。两者不是替代所有算法的同一个新loss。GRPO是否有critic、DPO是否在线、奖励是否来自规则，分别回答不同问题。

[R1 v1报告](https://arxiv.org/html/2501.12948v1)描述数学正确性/格式等规则奖励的具体配方；不把报告成绩当本机复现。代码测试通过、数学答案等值是明确判定，但最终答案正确不证明整段推理正确，有限测试不证明程序对全部输入正确。

## 18.2 verifier也有自己的验收集

CPU练习定义很窄的协议：只接受完整字符串的整数或分母非零的有理数，长度≤32，允许首尾空白与整数前导零；用Fraction精确比较2+3=5。拒绝小数、解释文字、多答案、NaN、零分母、超长输入，不执行任意表达式。

| 本次14个固定用例 | 错误接受 | 错误拒绝 |
|---|---:|---:|
| 严格协议checker | 0 | 0 |
| 字符串含“5”就通过 | 7 | 2 |

“10/2”“100/20”是合法等值却不含5；“15”“5/0”“5 or 7”含5却不符合协议。**“5.0”数值正确但协议拒绝**：应将解析失败、数值错误分开记录，不能称严格checker覆盖任意正确数学答案。本例gold按声明协议人工列出，没有全域正确性证明。

[数学verifier论文](https://arxiv.org/abs/2110.14168v2)研究学习的打分器选答案，与本章精确规则不同；[HumanEval原论文](https://arxiv.org/abs/2107.03374v2)提供代码功能测试评测实例。执行真实候选代码还需隔离、资源限制和独立隐藏用例，本练习没有执行候选程序。

## 18.3 稀疏奖励的组内信号

CPU采50000组、G8的独立二元奖励模拟：

| 单回答成功率p | 成败混合组比例 | 独立解析概率 |
|---|---:|---:|
| .01 | .080140 | .077255 |
| .5 | .992440 | .992188 |
| .99 | .076940 | .077255 |

全错与全对均无outcome相对差异；接近中间难度能产生更多比较信号，但不能因此把训练分布筛成只剩中等题然后仍报告原全量指标。记录有效组、重采样次数、总生成token与被跳过prompt。

## 18.4 AI反馈扩大了什么，也继承什么

以[Constitutional AI原报告](https://arxiv.org/html/2212.08073v1)为例：原则引导批评与修订，再使用AI比较反馈参与奖励学习和RL。这是该报告方法描述，不能推出AI judge客观无误或无需人类校验。本章未调用AI模型。

AI评价要固定judge、prompt、原则、候选顺序与解码设置；测试换序、同内容不同长度、不同措辞、拒答与不确定类别，保留人工核验集。AI容易评的风格不一定等于事实正确；若训练和最终评测都用同judge，会共享盲点。

\`\`\`mermaid
flowchart LR
 C[候选回答] --> V[规则或AI evaluator]
 V --> A[独立解析与误判验收]
 A --> R[奖励协议版本]
 R --> U[策略优化]
 U --> E[另一套独立质量回归]
\`\`\`

查阅2026-10-13。实际只运行受控checker和二元奖励模拟，没有训练RLVR、运行数学/代码benchmark或测AI judge准确率。

[^vr]: [可验证奖励](../../glossary.md#verifiable-reward)。

## 18.5 思考题

1. 最终答案正确是否证明推理正确？
2. 为什么5.0被拒绝不能直接叫数值错误？
3. RLAIF和GRPO是不是互斥？

> 📖 **参考答案**：[Q1](../../qa/18-rlvr-rlaif-qa.md#q1) · [Q2](../../qa/18-rlvr-rlaif-qa.md#q2) · [Q3](../../qa/18-rlvr-rlaif-qa.md#q3)

## 18.6 代码与实际输出

在本书目录运行 `python scripts/run_exercises.py 18`。

<!-- CODE:exercises/06-preference-methods/18_rlvr.py START -->
```python
"""CPU受控答案协议：严格整数/有理数checker与宽松substring反例。"""
from fractions import Fraction
import re
import numpy as np


def verify(text,target):
    text=text.strip()
    if not text or len(text)>32: return False
    match=re.fullmatch(r'(-?\d+)(?:/(\d+))?',text)
    if match is None: return False
    denominator=int(match.group(2) or '1')
    if denominator==0: return False
    return Fraction(int(match.group(1)),denominator)==target


def main():
    cases=[('5',True),('10/2',True),(' 5 ',True),('15',False),('5 or 7',False),
           ('answer: 5',False),('NaN',False),('5/0',False),('100/20',True),
           ('0005',True),('-5',False),('5.0',False),('',False),('5'*100,False)]
    target=Fraction(2+3); strict=np.array([verify(text,target) for text,_ in cases])
    gold=np.array([label for _,label in cases]); loose=np.array(['5' in text for text,_ in cases])
    assert np.array_equal(strict,gold)
    print(f'actual CPU declared integer/rational protocol cases={len(cases)}, valid_correct={gold.sum()}, strict_false_accepts={(strict&~gold).sum()}, strict_false_rejects={(~strict&gold).sum()}, substring_false_accepts={(loose&~gold).sum()}, substring_false_rejects={(~loose&gold).sum()}')
    print('cases:',[(text if len(text)<32 else '<over-limit>',verify(text,target)) for text,_ in cases])
    rng=np.random.default_rng(18); groups=50000; size=8
    for p in (.01,.5,.99):
        rewards=rng.random((groups,size))<p
        informative=(rewards.any(1)&(~rewards).any(1)).mean()
        exact=1-p**size-(1-p)**size
        print(f'actual binary reward simulation p={p},G8: informative_group_fraction={informative:.6f}, analytical={exact:.6f}')
        assert abs(informative-exact)<.01
    print('没有执行候选代码、调用AI judge或训练RLVR；数学oracle仅覆盖整数/有理数等值，不检查推理过程。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/06-preference-methods/18_rlvr.py END -->

<!-- OUTPUT:exercises/06-preference-methods/outputs/18_rlvr.txt START -->
```text
actual CPU declared integer/rational protocol cases=14, valid_correct=5, strict_false_accepts=0, strict_false_rejects=0, substring_false_accepts=7, substring_false_rejects=2
cases: [('5', True), ('10/2', True), (' 5 ', True), ('15', False), ('5 or 7', False), ('answer: 5', False), ('NaN', False), ('5/0', False), ('100/20', True), ('0005', True), ('-5', False), ('5.0', False), ('', False), ('<over-limit>', False)]
actual binary reward simulation p=0.01,G8: informative_group_fraction=0.080140, analytical=0.077255
actual binary reward simulation p=0.5,G8: informative_group_fraction=0.992440, analytical=0.992188
actual binary reward simulation p=0.99,G8: informative_group_fraction=0.076940, analytical=0.077255
没有执行候选代码、调用AI judge或训练RLVR；数学oracle仅覆盖整数/有理数等值，不检查推理过程。
```
<!-- OUTPUT:exercises/06-preference-methods/outputs/18_rlvr.txt END -->
