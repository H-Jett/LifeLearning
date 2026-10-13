# 第21章 · 评测与回归

## 21.1 训练成功要有独立回归

reward曲线、DPO margin或PPO loss不等于能力。固定权重、tokenizer/template、数据版本、采样参数、长度预算、judge/checker与解析协议，再对训练前后同prompt比较。训练seed、推理采样随机性、任务抽样、judge偏差是不同不确定性来源。

“对齐税”描述某些能力在特定对齐训练后下降，需要具体能力/数据证据，不是每种对齐必然交税。整体均值提高可能掩盖数学、代码、拒答等分组下降。用同judge训练并评测会共享盲点。

[HELM v2](https://arxiv.org/abs/2211.09110v2)倡导多场景、多指标统一协议；[RL统计评测论文v4](https://arxiv.org/abs/2108.13264v4)指出只报少量运行均值的不足。本章不复现其benchmark成绩。

## 21.2 失败分母不能消失

声明6条请求，训练前2对、2错、2解析失败；训练后2对、1错、3解析失败。全量准确率均2/6=.333333；只除可解析样本则.5→.666667，看起来改善却只是失败更多。

| 指标 | before | after |
|---|---:|---:|
| 全量正确率 | .333333 | .333333 |
| 可解析样本条件正确率 | .500000 | .666667 |
| 解析失败 | 2/6 | 3/6 |

条件分数可辅助诊断，但应同时报告全量分数和解析覆盖。超时、执行错误、拒答、空回答如何计入任务质量要预先定义，不能看完结果才改。

## 21.3 pass@k和best-of-N回答不同问题

pass@k[^pass]是k候选至少一个正确的oracle事件。对每prompt采n个、其中c正确，常用估计：
$$\widehat{pass@k}=1-\frac{\binom{n-c}{k}}{\binom nk},\quad 1\le k\le n.$$
$n-c<k$时结果1。按prompt先算再平均，不把全部候选合并当单题；生成需固定条件、适当独立采样，重复答案的相关性和测试覆盖另记录。

CPU用n10、c3、k2精确枚举45个子集，与公式均.533333。[HumanEval原论文](https://arxiv.org/abs/2107.03374v2)及[作者估计器源码](https://github.com/openai/human-eval/blob/master/human_eval/evaluation.py)支持此协议，本章没有执行HumanEval程序。

另声明四候选质量[1,0,0,1]、proxy=[.2,.9,.8,.1]，至少一个对，但proxy选中错答案。实际best-of-N必须评选中项，不得用pass@N代替排序器质量。N增大还增加成本，应固定token/时间预算比较。

## 21.4 配对、分组与区间

CPU在声明的6prompt×4response fixture计算：before.375、after.5，配对差.125。按prompt簇重采样10000次的95%百分位区间为[−.041667,.250000]；同一prompt四回答一起抽，保持前后配对，不把24条回答当独立prompt。只有6簇，区间很粗，不包含训练seed或judge系统误差；本次包含0，不能声称已证明提升。

\`\`\`mermaid
flowchart LR
 V[固定模型和协议] --> P[相同prompt前后生成]
 P --> C[独立checker与失败账本]
 C --> G[分组配对指标]
 G --> B[置信区间和成本]
 B --> D[按预定回归要求判断]
\`\`\`

真正上线回归应覆盖通用能力、目标任务、解析/拒答、长度、性能与成本，并预先定义容忍阈值。保存实际回答和逐条判定便于复核，分数不符时定位输入与checker，不只反复调整训练超参。

> 全书到此：章节展示实际实验，四个项目保留读者骨架与独立评分。表格/受控模型验证机制，迁移预训练LLM时重新核实数据、实现与完整评测；未跑的benchmark不称复现。查阅2026-10-13。

[^pass]: [pass@k](../../glossary.md#pass-at-k)。

## 21.5 思考题

1. 解析覆盖下降为何会抬高条件准确率？
2. pass@N是否代表best-of-N能选对？
3. prompt簇bootstrap区间包括哪些不确定性？

> 📖 **参考答案**：[Q1](../../qa/21-evaluation-qa.md#q1) · [Q2](../../qa/21-evaluation-qa.md#q2) · [Q3](../../qa/21-evaluation-qa.md#q3)

## 21.6 代码与实际输出

在本书目录运行 `python scripts/run_exercises.py 21`。

<!-- CODE:exercises/07-engineering/21_evaluation.py START -->
```python
"""CPU受控评测fixture：分母、pass@k精确枚举和prompt配对bootstrap。"""
import itertools
import math
import numpy as np


def pass_at_k(n,c,k):
    if not 0<=c<=n or not 1<=k<=n: raise ValueError('invalid n/c/k')
    return 1. if n-c<k else 1-math.comb(n-c,k)/math.comb(n,k)


def main():
    n,c,k=10,3,2
    enumerated=np.mean([any(i<c for i in subset) for subset in itertools.combinations(range(n),k)])
    estimator=pass_at_k(n,c,k); assert abs(estimator-enumerated)<1e-12
    print(f'exact candidate subset enumeration n={n},correct={c},k={k}: pass@k={estimator:.6f}, enumeration={enumerated:.6f}')
    for count in (0,10): assert pass_at_k(10,count,2)==bool(count)
    before=[True,True,False,None,False,None]; after=[True,True,False,None,None,None]
    for name,values in [('before',before),('after',after)]:
        success=sum(x is True for x in values); valid=sum(x is not None for x in values)
        print(f'declared parsing fixture {name}: correct={success}, all_requests={len(values)}, parsed={valid}, fair_accuracy={success/len(values):.6f}, conditional_only_accuracy={success/valid:.6f}')
    baseline=np.array([[1,1,0,0],[1,0,0,0],[1,1,1,0],[0,0,0,0],[1,1,0,0],[1,0,0,0]],dtype=float)
    candidate=np.array([[1,1,1,0],[1,1,0,0],[1,1,1,0],[1,0,0,0],[1,0,0,0],[1,1,0,0]],dtype=float)
    delta=(candidate-baseline).mean(1); rng=np.random.default_rng(21)
    indices=rng.integers(6,size=(10000,6)); bootstrap=delta[indices].mean(1)
    lo,hi=np.quantile(bootstrap,[.025,.975])
    print(f'actual CPU calculation on declared6-prompt x4-response fixture: before={baseline.mean():.6f}, after={candidate.mean():.6f}, paired_delta={delta.mean():.6f}, prompt_cluster_bootstrap95=[{lo:.6f},{hi:.6f}], replicates=10000')
    quality=np.array([1,0,0,1]); proxy=np.array([.2,.9,.8,.1])
    print(f'declared best-of4: oracle_any_success={quality.max()}, proxy_selected_quality={quality[proxy.argmax()]}; pass@k oracle event is not selected-answer quality')
    print('不是真实模型benchmark；CI只有6个prompt且条件固定，不包含训练seed/judge系统误差，也未执行候选代码。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/07-engineering/21_evaluation.py END -->

<!-- OUTPUT:exercises/07-engineering/outputs/21_evaluation.txt START -->
```text
exact candidate subset enumeration n=10,correct=3,k=2: pass@k=0.533333, enumeration=0.533333
declared parsing fixture before: correct=2, all_requests=6, parsed=4, fair_accuracy=0.333333, conditional_only_accuracy=0.500000
declared parsing fixture after: correct=2, all_requests=6, parsed=3, fair_accuracy=0.333333, conditional_only_accuracy=0.666667
actual CPU calculation on declared6-prompt x4-response fixture: before=0.375000, after=0.500000, paired_delta=0.125000, prompt_cluster_bootstrap95=[-0.041667,0.250000], replicates=10000
declared best-of4: oracle_any_success=1, proxy_selected_quality=0; pass@k oracle event is not selected-answer quality
不是真实模型benchmark；CI只有6个prompt且条件固定，不包含训练seed/judge系统误差，也未执行候选代码。
```
<!-- OUTPUT:exercises/07-engineering/outputs/21_evaluation.txt END -->
