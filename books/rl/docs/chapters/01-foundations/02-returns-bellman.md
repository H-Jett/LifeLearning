# 第2章 · 回报、价值与贝尔曼方程

## 2.1 从一条路径到条件期望

第1章的$G_t$是一条路径的回报，价值[^value]则对未来所有可能路径取期望。给定策略$\pi$，$V^\pi(s)=\mathbb E_\pi[G_t\mid S_t=s]$；$Q^\pi(s,a)$还固定当前动作，之后跟随$\pi$。高价值不代表每次都赢，它取决于策略、奖励与折扣，换策略后要重新解释。

## 2.2 递归省掉无限展开

由$G_t=R_{t+1}+\gamma G_{t+1}$，固定策略的贝尔曼方程[^bellman]是：

$$V^\pi(s)=\sum_a\pi(a\mid s)\sum_{s',r}p(s',r\mid s,a)[r+\gamma V^\pi(s')].$$

$p$是下一状态与奖励联合分布。动作价值把外层动作平均去掉；$V^\pi(s)=\sum_a\pi(a\mid s)Q^\pi(s,a)$。最优方程将动作平均换成$\max_a$，目标从“这个策略有多好”变为“最好能有多好”，不是同一个评估。

有限状态下写$V=r_\pi+\gamma P_\pi V$，即可解$(I-\gamma P_\pi)V=r_\pi$。有界奖励、$\gamma<1$时折扣算子是压缩映射，迭代有唯一固定点；$\gamma=1$不能原样套持续任务结论。有终止任务可将terminal价值设0，剩余时间影响目标时需把时间纳入状态。

## 2.3 解析、迭代、采样三路对照

CPU实验声明两状态持续链：$P_\pi=[[.25,.75],[.4,.6]]$，奖励$[1,-.2]$，$\gamma=.9$。线性方程与400次迭代对齐，价值为[2.863436,1.806167]，残差0。独立路径采样每个起点20000条、160步，均值2.864330/1.799504，SE约0.0072，截取尾界$0.9^{160}/(1-0.9)=4.773e-7$。有限样本波动和确定性尾界应分开报告。

| 第1章两条路径 | $Q$ |
|---|---:|
| cash | 1 |
| invest后finish | $-.2+.9\times2=1.6$ |
| 两动作等概率的$V(start)$ | 1.3 |

把invest路径采样到第一步就截断，不等于任务终止；若知道work价值2，应补$-.2+.9\times2$，误设尾值0得到−.2。MC完整路径和bootstrap估计不同，后续章节会处理估计误差。

## 2.4 怎样检查价值代码

检查奖励索引、terminal尾值、$P$每行是否和为1、策略平均是否误写最大值、折扣是否每步只乘一次。残差小证明解满足给定方程，不证明方程里的模型正确；需要独立路径或环境对照。

参考：[Spinning Up价值与Bellman定义](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html)；[Sutton–Barto作者教材草稿，第3章](https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf)（此链接为2014–2015草稿，不称2018终版）。查阅2026-10-13。本章固定策略，没有执行控制学习。

[^value]: [价值函数](../../glossary.md#value)。
[^bellman]: [贝尔曼方程](../../glossary.md#bellman)。

## 2.5 思考题

1. 固定策略方程为何不能直接用max替代平均？
2. 为什么gamma=1时不能直接套逆矩阵公式？
3. 截断时一律设尾价值0会怎样？

> 📖 **参考答案**：[Q1](../../qa/02-returns-bellman-qa.md#q1) · [Q2](../../qa/02-returns-bellman-qa.md#q2) · [Q3](../../qa/02-returns-bellman-qa.md#q3)

## 2.6 代码与实际输出

在本书目录运行 `python scripts/run_exercises.py 2`。

<!-- CODE:exercises/01-foundations/02_bellman.py START -->
```python
"""CPU解析线性方程、迭代与独立MC路径；固定策略不是控制。"""
import numpy as np


def main():
    p=np.array([[.25,.75],[.4,.6]]); r=np.array([1.,-.2]); gamma=.9
    exact=np.linalg.solve(np.eye(2)-gamma*p,r); v=np.zeros(2)
    for _ in range(400): v=r+gamma*p@v
    residual=np.max(np.abs(v-(r+gamma*p@v)))
    assert np.max(np.abs(v-exact))<1e-12
    print(f'actual CPU fixed-policy continuing chain: V={exact}, iterative_residual={residual:.3e}')
    rng=np.random.default_rng(2); samples=20000; horizon=160
    for initial in (0,1):
        state=np.full(samples,initial); returns=np.zeros(samples); discount=1.
        for _ in range(horizon):
            returns+=discount*r[state]
            state=(rng.random(samples)>=p[state,0]).astype(int); discount*=gamma
        se=returns.std(ddof=1)/np.sqrt(samples)
        print(f'actual MC start={initial}, n={samples}, horizon={horizon}, mean={returns.mean():.6f}, SE={se:.6f}, exact={exact[initial]:.6f}, tail_bound={gamma**horizon/(1-gamma):.3e}')
        assert abs(returns.mean()-exact[initial])<5*se+gamma**horizon/(1-gamma)
    print(f'declared episodic example: V(work)=2, cash_Q=1, invest_Q=-.2+.9*2=1.6, equal-policy_V=1.3; truncated bootstrap=1.6 vs wrong_zero_tail=-.2')
    print('未学习策略；持续链gamma<1，独立MC以160步截取，明确尾部界。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/01-foundations/02_bellman.py END -->

<!-- OUTPUT:exercises/01-foundations/outputs/02_bellman.txt START -->
```text
actual CPU fixed-policy continuing chain: V=[2.86343612 1.8061674 ], iterative_residual=0.000e+00
actual MC start=0, n=20000, horizon=160, mean=2.864330, SE=0.007232, exact=2.863436, tail_bound=4.773e-07
actual MC start=1, n=20000, horizon=160, mean=1.799504, SE=0.007320, exact=1.806167, tail_bound=4.773e-07
declared episodic example: V(work)=2, cash_Q=1, invest_Q=-.2+.9*2=1.6, equal-policy_V=1.3; truncated bootstrap=1.6 vs wrong_zero_tail=-.2
未学习策略；持续链gamma<1，独立MC以160步截取，明确尾部界。
```
<!-- OUTPUT:exercises/01-foundations/outputs/02_bellman.txt END -->
