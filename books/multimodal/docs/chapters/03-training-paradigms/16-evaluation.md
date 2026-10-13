# 第 16 章 评测体系：分数要附带协议

> 从文本世界类比：同一组回答经过不同抽取、归一化和分母处理，分数会改变；视觉任务还要固定图像/视图与来源划分。

## 16.1 选任务，而不是只选一个总榜

评测协议[^evaluation]包括样本/split、图像处理、prompt、生成设置、答案抽取、评分与失败规则。

[^evaluation]: [评测协议](../../glossary.md#evaluation-protocol)

| 基准（本章引用范围） | 主要测什么 | 核对点 |
|---|---|---|
| MMMU | 多学科知识与多模态推理 | 学科/图片类型、split、多图组织 |
| MathVista | 视觉情境中的数学推理 | 答案类型、抽取/单位/数值处理 |
| DocVQA单文档QA | 文档中的问答 | 文本证据、字符/空格与ANLS |
| MMBench | 多维多模态理解 | 选择题抽取、选项变化、版本/语言 |

任务定义见原论文与官方入口。[1]–[6]
本章不列“当前SOTA”或跨榜单平均排名；不同版本/split/语言分数不能直接拼成公平比较。
四个基准也不覆盖全部业务，视频、定位、长文档、幻觉与服务质量需另定义验收。

## 16.2 记录一条可复现协议

固定checkpoint/revision、processor/库版本、分辨率/视图预算、图像顺序、template、prompt与解码。
保留原始回答，再保存抽取结果、失败类型与最终score；不能只留下一个总数。
评审模型参与抽取/判分时，还需记录其版本、prompt与对照检查，不能默默换judge。
采用官方脚本复现官方结果；自拟指标明确标成自拟，不给相同名字伪装兼容。

```mermaid
flowchart LR
    D["固定样本与视觉输入"] --> M["固定模型/生成配置"] --> R["原始回答"] --> P["抽取与格式状态"] --> S["任务指标"] --> A["分组/切片/不确定性"]
    R --> L["保留可回溯证据"]
    P --> L
    S --> L
```

## 16.3 抽取失败要进入分母

本章自拟选择题规格只接受`Answer: B`这种完整形式。
`Answer: B because A is wrong`被判格式失败，而不是从含A/B的字符串猜一个选项。
这只是自拟严格协议，不是MMMU/MMBench官方parser的完整实现。

6条教学score为[1,0,.8,1,1,0]，混合均值0.633333；
若默默丢掉格式失败的0，分母6变5，均值虚涨到0.76。
统计超时/无输出/解析失败时同样明确分母与状态，别让失败样本自动消失。
混合均值仅展示这个漏洞，不能拿它对比四个官方基准。

## 16.4 指标背后的语义

DocVQA官方2020单文档QA使用ANLS，并说明答案不区分大小写、空格敏感。[5]
本章实现**ANLS-like教学指标**：strip+casefold后编辑距离除以max长度，距离<.5时得1−distance，否则0。
它不是官方评测器，strip、空串、多参考答案与字符细节都可能不同；复现榜单请用选定官方协议。

| 例子 | 本章评分 |
|---|---|
| AB12S vs AB123 | exact=0，ANLS-like=.8 |
| ab vs ac | normalized distance=.5，按本章规则得0 |
| 50% vs 0.5 | 自拟ratio归一化下相等 |
| NaN | 自拟数值parser拒绝 |

ratio处理没有验证单位通用性；把百分号归一成比例是一项本章明示约定。
货币、日期、区间、负号、小数精度、列表顺序各需任务契约，不能全部“去标点后算相等”。
模糊字符分数可容忍近似OCR，但不代表业务关键编号错一位也可接受。

## 16.5 多条问题来自同一图，样本不独立

一个来源图片的多道题可能一起对/错；将它们当大量独立观察，会夸大有效样本量。
本章模拟16个来源组、每组2行完全相关，8组得1、8组得0，总均值.5。
NumPy固定seed16、5,000次percentile bootstrap：

| 重采样单位 | 2.5%–97.5%区间 |
|---|---|
| 独立行 | [0.34375,0.65625] |
| 来源组 | [0.25,0.75] |

分组区间更宽是这次模拟的结果，不是任何数据都必然如此的定理。
bootstrap方法导读参考官方SciPy说明；本章自己用NumPy做percentile，未调用SciPy默认BCa。[7]
区间依赖样本、重采样单位和方法，也不能证明无偏或无污染。
比较两个模型时在相同样本上做配对差异，保留来源组结构，比独立比较两个总均值更合适。
该配对模型评测未在本章执行。

## 16.6 评测污染与视觉依赖

训练/验收不仅按行分开，还检查同图、派生crop、同文档/视频及题目变体；第13章给了组split反例。
模型预训练来源未完全公开时，“没在本次SFT里出现”不能证明完整训练过程中没见过。
污染检查应保留查重方法、版本和未覆盖范围。
也可设计图替换/无图、选项置换或新来源holdout，检查模型是否真的利用视觉证据；
这些是诊断，不单独构成“已证明无污染/真正理解”的证书。
MMBench原论文的评测设计也关注选择题的稳健性，执行时按其具体协议。[6]

## 16.7 报告时怎样陈述结论

先说指定任务、split、样本数/来源组数和协议，再给总指标、失败状态与切片。
速度/显存另记录输入预算和计时边界，不能只写“更快且不掉点”。
本章prediction均为自拟字符串/模拟数组，没有下载四个基准或执行VLM，因此没有真实榜单成绩。
这一部分结束后，第四部分将把训练任务推进到变长负载、显存和吞吐工程。

## 16.8 思考题

1. 为什么解析失败不应从评测分母默默移除？
2. ANLS-like与ratio规范化为何必须给出具体规则？
3. 同图两道题与两张独立图在重采样时有何差别？

> 📖 **参考答案**：[Q1](../../qa/16-evaluation-qa.md#q1) · [Q2](../../qa/16-evaluation-qa.md#q2) · [Q3](../../qa/16-evaluation-qa.md#q3)

## 16.9 一手资料

查阅日期：2026-10-13。任务定义核对论文/官方资源；自拟parser/指标/模拟区间只用于教学，不宣称官方兼容。

1. [MMMU原论文](https://arxiv.org/html/2311.16502v3)。
2. [MMMU官方仓库](https://github.com/MMMU-Benchmark/MMMU)。
3. [MathVista原论文](https://arxiv.org/html/2310.02255v3)。
4. [MathVista作者仓库](https://github.com/lupantech/MathVista)。
5. [DocVQA官方2020任务与指标](https://www.docvqa.org/challenges/2020)、[论文入口](https://arxiv.org/abs/2007.00398)。
6. [MMBench原论文](https://arxiv.org/html/2307.06281v3)。
7. [SciPy官方bootstrap说明](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html)：重采样/percentile与其他方法，本章不使用其默认参数。

## 16.10 附录：代码与真实输出

本书目录运行 `python scripts/run_exercises.py 16`，CPU NumPy，无需权重、benchmark或评审API。

<!-- CODE:exercises/03-training-paradigms/16_evaluation.py START -->
```python
"""自拟评测协议与模拟bootstrap；无真实VLM/benchmark分数。"""
from decimal import Decimal,InvalidOperation
import re
import numpy as np


def choice(response):
    match=re.fullmatch(r'\s*Answer:\s*([ABCD])\s*',response,flags=re.IGNORECASE)
    return match.group(1).upper() if match else None


def number(response):
    value=response.strip(); percent=value.endswith('%')
    try: answer=Decimal(value[:-1] if percent else value)
    except InvalidOperation: return None
    if not answer.is_finite(): return None
    return answer/100 if percent else answer


def edit_distance(a,b):
    previous=list(range(len(b)+1))
    for i,ca in enumerate(a,1):
        current=[i]
        for j,cb in enumerate(b,1):
            current.append(min(current[-1]+1,previous[j]+1,previous[j-1]+(ca!=cb)))
        previous=current
    return previous[-1]


def anls_like(prediction,truth):
    a=prediction.strip().casefold(); b=truth.strip().casefold()
    distance=edit_distance(a,b)/max(len(a),len(b),1)
    return 1-distance if distance<.5 else 0.


def main():
    assert choice('Answer: B')=='B' and choice('Answer: B because A is wrong') is None
    assert number('50%')==number('0.5') and number('NaN') is None
    assert abs(anls_like('AB12S','AB123')-.8)<1e-12
    assert anls_like('ab','cd')==0 and anls_like('ab','ac')==0
    print('custom choice protocol: Answer: B -> B; appended rationale -> invalid; no guessing from substring')
    print('custom ratio protocol: 50% == 0.5; NaN rejected; OCR exact AB12S/AB123=0, ANLS-like=.8; normalized edit distance exactly .5 ->0')
    tasks=[('choice',choice('Answer: B')=='B'),('choice',choice('Answer: B because A is wrong')=='B'),
           ('OCR',anls_like('AB12S','AB123')),('OCR',anls_like('blue','blue')),
           ('ratio',number('50%')==Decimal('.5')),('ratio',number('0.7')==Decimal('.5'))]
    values=np.array([float(score) for _,score in tasks])
    print(f'toy scores={values.tolist()}, all_rows_mean={values.mean():.6f}; mixed metrics not comparable to official leaderboard')
    missing=np.array([False,True,False,False,False,False])
    assert values[missing].sum()==0
    print(f'format-invalid kept as failures: denominator={len(values)}, score={values.mean():.6f}; silently dropping invalid denominator={(~missing).sum()}, inflated_score={values[~missing].mean():.6f}')
    # 同一组两条记录完全相关，16组一半得1一半得0。
    group_scores=np.array([1.]*8+[0.]*8); rows=np.repeat(group_scores,2)
    rng=np.random.default_rng(16); repeats=5000
    independent=rows[rng.integers(0,len(rows),size=(repeats,len(rows)))].mean(1)
    grouped=group_scores[rng.integers(0,len(group_scores),size=(repeats,len(group_scores)))].mean(1)
    row_interval=np.quantile(independent,[.025,.975]); group_interval=np.quantile(grouped,[.025,.975])
    assert group_interval[1]-group_interval[0]>row_interval[1]-row_interval[0]
    print(f'simulation rows=32, source_groups=16, mean={rows.mean():.3f}, percentile bootstrap repeats={repeats}; row_interval={row_interval.tolist()}, group_interval={group_interval.tolist()}')
    print('所有prediction/score为自拟或模拟；未下载MMMU/MathVista/DocVQA/MMBench，未调用评审模型，未证明无评测污染。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/03-training-paradigms/16_evaluation.py END -->

<!-- OUTPUT:exercises/03-training-paradigms/outputs/16_evaluation.txt START -->
```text
custom choice protocol: Answer: B -> B; appended rationale -> invalid; no guessing from substring
custom ratio protocol: 50% == 0.5; NaN rejected; OCR exact AB12S/AB123=0, ANLS-like=.8; normalized edit distance exactly .5 ->0
toy scores=[1.0, 0.0, 0.8, 1.0, 1.0, 0.0], all_rows_mean=0.633333; mixed metrics not comparable to official leaderboard
format-invalid kept as failures: denominator=6, score=0.633333; silently dropping invalid denominator=5, inflated_score=0.760000
simulation rows=32, source_groups=16, mean=0.500, percentile bootstrap repeats=5000; row_interval=[0.34375, 0.65625], group_interval=[0.25, 0.75]
所有prediction/score为自拟或模拟；未下载MMMU/MathVista/DocVQA/MMBench，未调用评审模型，未证明无评测污染。
```
<!-- OUTPUT:exercises/03-training-paradigms/outputs/16_evaluation.txt END -->
