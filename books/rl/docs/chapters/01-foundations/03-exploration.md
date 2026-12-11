# 第3章 · 探索与利用

## 3.1 没试过的动作没有可靠标签

监督学习有给定标签；bandit只观察自己选中的动作奖励。三种动作平均收益0.2/0.5/0.8，第一次幸运中奖不代表第一种最好。探索[^explore]既可能暂时损失回报，又提供改进未来选择的信息；随机token采样不自动等于有效的任务探索。

增量样本均值为$Q_{n+1}(a)=Q_n(a)+(R-Q_n(a))/(n+1)$。非平稳环境常采用常数步长追踪，但会遗忘旧证据，不能照搬独立同分布的置信界。

## 3.2 三个探索旋钮

$\epsilon$-greedy以$1-\epsilon$选当前最大估计，以$\epsilon$均匀随机选所有动作（也可能选中最大动作）。固定$\epsilon$会持续探索；递减太快可能错过最优动作。乐观初始化让未充分试过的动作看起来更好，产生暂时探索；本实验用每臂一个值1的伪观测，**不保证永远探索**。

UCB1对[0,1]范围的独立、平稳臂使用$Q(a)+\sqrt{2\log t/N(a)}$，未访问先各拉一次；第二项随访问数缩小。其理论条件由[原始论文](https://homes.di.unimi.it/~cesabian/Pubblicazioni/ml-02.pdf)给出，不能直接赋予非平稳任务、任意神经网络不确定度或语言模型采样。教材第2章说明$\epsilon$与乐观初始化的取舍，查阅2026-10-13：[Sutton–Barto作者草稿](https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf)。

## 3.3 真实多seed实验

CPU，100个独立seed，各1000次选择。各算法共享每一步每臂的潜在Bernoulli奖励以配对比较；agent仅看到选中臂。评测器用真实均值计算pseudo-regret[^regret] $\sum_t(\mu_*-\mu_{A_t})$，这些均值不供agent决策。

![实际累计pseudo-regret](figures/ch03_bandits.png)

| 方法 | 平均终局pseudo-regret | seed间SE | 实得累计奖励均值 |
|---|---:|---:|---:|
| 零初始化贪心 | 600 | 0 | 202.50 |
| epsilon=0.1 | 47.706 | 1.810 | 751.64 |
| 乐观伪观测 | 32.562 | 8.904 | 766.37 |
| UCB1 | 38.445 | 0.644 | 760.50 |

纯贪心因argmax确定性平局总先选arm0；奖励非负，零初始化其它臂永不超过它，因此卡住。换随机平局会改变结果，这不是所有greedy实现都得600。乐观法本次均值更低但seed间波动大，不能用一个均值宣称普遍胜过UCB。SE是独立运行均值的标准误，不是每臂置信区间。

## 3.4 实务中的问题

探索预算要配合环境成本。高风险动作不能只因未见就尝试；这里只研究已定义的玩具动作。评测要报告训练期间回报、固定评测策略、seed分布及目标环境变化。语言任务还要区分温度、多样性和实际成功率，只有随机程度没有任务信号不够。

本章验证平稳有限bandit的机制，没有延迟奖励、状态转移、非平稳变化或LLM训练。后续值方法会把“试哪个动作”与“怎么估计长期收益”结合。

[^explore]: [探索与利用](../../glossary.md#exploration)。
[^regret]: [遗憾](../../glossary.md#regret)。

## 3.5 思考题

1. epsilon随机分支是否排除最优估计动作？
2. 乐观初始化能保证长期探索吗？
3. 为什么报告多seed的SE？

> 📖 **参考答案**：[Q1](../../qa/03-exploration-qa.md#q1) · [Q2](../../qa/03-exploration-qa.md#q2) · [Q3](../../qa/03-exploration-qa.md#q3)

## 3.6 代码与实际输出

在本书目录运行 `python scripts/run_exercises.py 3`。

<!-- CODE:exercises/01-foundations/03_bandits.py START -->
```python
"""CPU独立seed的Bernoulli bandit；共享潜在奖励作配对比较。"""
from pathlib import Path
import numpy as np


def trial(seed,name):
    rng=np.random.default_rng(seed); means=np.array([.2,.5,.8])
    potential=rng.random((1000,3))<means; q=np.ones(3) if name=='optimistic' else np.zeros(3)
    n=np.ones(3) if name=='optimistic' else np.zeros(3); regret=[]; total=0
    choices=np.random.default_rng(seed+10000)
    for t in range(1000):
        if name=='ucb' and np.any(n==0): action=int(np.flatnonzero(n==0)[0])
        elif name=='ucb': action=int(np.argmax(q+np.sqrt(2*np.log(t+1)/n)))
        elif name=='epsilon' and choices.random()<.1: action=int(choices.integers(3))
        else: action=int(np.argmax(q))
        reward=float(potential[t,action]); total+=reward
        n[action]+=1; q[action]+=(reward-q[action])/n[action]
        regret.append(.8-means[action])
    return np.cumsum(regret),total


def main():
    curves={}; print('actual CPU stationary 3-arm Bernoulli: means=[.2,.5,.8], 100 independent seeds x1000 pulls')
    for name in ('greedy','epsilon','optimistic','ucb'):
        trials=[trial(seed,name) for seed in range(100)]
        final=np.array([x[0][-1] for x in trials]); curves[name]=np.mean([x[0] for x in trials],axis=0)
        print(f'{name}: pseudo_regret_mean={final.mean():.3f}, across_seed_SE={final.std(ddof=1)/10:.3f}, realized_reward_mean={np.mean([x[1] for x in trials]):.3f}')
    assert abs(curves['greedy'][-1]-600)<1e-8
    target=Path(__file__).resolve().parents[2]/'.exercise-artifacts'; target.mkdir(exist_ok=True)
    np.savez(target/'rl03_bandits.npz',**curves)
    print('pseudo-regret用已知均值评估而非用于agent；argmax确定性打破平局使零初始化纯贪心卡在arm0。无非平稳或LLM复现。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/01-foundations/03_bandits.py END -->

<!-- OUTPUT:exercises/01-foundations/outputs/03_bandits.txt START -->
```text
actual CPU stationary 3-arm Bernoulli: means=[.2,.5,.8], 100 independent seeds x1000 pulls
greedy: pseudo_regret_mean=600.000, across_seed_SE=0.000, realized_reward_mean=202.500
epsilon: pseudo_regret_mean=47.706, across_seed_SE=1.810, realized_reward_mean=751.640
optimistic: pseudo_regret_mean=32.562, across_seed_SE=8.904, realized_reward_mean=766.370
ucb: pseudo_regret_mean=38.445, across_seed_SE=0.644, realized_reward_mean=760.500
pseudo-regret用已知均值评估而非用于agent；argmax确定性打破平局使零初始化纯贪心卡在arm0。无非平稳或LLM复现。
```
<!-- OUTPUT:exercises/01-foundations/outputs/03_bandits.txt END -->
