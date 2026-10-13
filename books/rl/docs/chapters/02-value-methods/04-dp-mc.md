# 第4章 · 动态规划与蒙特卡洛

## 4.1 已知模型才可直接做DP

第2章贝尔曼方程定义价值；动态规划在已知转移与奖励时用它求值。固定策略评估反复计算$V_{k+1}=r_\pi+\gamma P_\pi V_k$，随后按$Q^\pi$改进动作。策略迭代交替评估与贪心改进，价值迭代则每次直接取动作最大值。有限状态、有界奖励、折扣小于1是标准控制结论的条件，不自动涵盖带函数逼近的学习。

\`\`\`mermaid
flowchart LR
 P[给定策略] --> E[模型评估价值]
 E --> G[按动作价值贪心改进]
 G --> P
\`\`\`

## 4.2 模型未知就从完整路径取目标

MC[^mc]不需要转移表，只需episode实际奖励，结束后向后计算$G_t=R_{t+1}+\gamma G_{t+1}$。first-visit每条episode对一个状态只取第一次访问回报；every-visit取所有访问，同一路径中的多个目标相关，不能当独立样本计算普通SE。

MC等待结局才更新，没有价值自举，但长路径回报可能方差高。若外部时间限制截断，本章的完整路径估计已不适用，不能把末尾零值装成自然终止。对于$\gamma=1$，还需确保终止与期望回报存在。

## 4.3 实际吸收链：评估与控制分开

状态0–4，0和4为终止，初态1，动作左/右，进入4奖励1，其它转移−0.05，折扣0.9。CPU用独立线性方程评估均匀策略，得到状态1/2/3价值0.056828/0.237395/0.581828。策略迭代2次评估后稳定，三个动作均向右，最优价值0.715/0.85/1。

这说明同一个环境的$V^\pi$和$V^*$差很多；不能拿MC对均匀策略的输出与最优值对齐，误判为bug。

| first-visit MC，20000条自然终止路径 | 访问episode数 | 均值 | SE |
|---|---:|---:|---:|
| 状态1 | 20000 | 0.051856 | 0.002099 |
| 状态2 | 9996 | 0.226437 | 0.004383 |
| 状态3 | 6640 | 0.566955 | 0.006207 |

高状态访问少、统计噪声大；三者本次均在精确值5SE范围内。每个状态使用首次访问后完整奖励，不能从路径末尾选第一次扫描到的访问，否则变成last-visit。

## 4.4 用哪一种结果排查

DP小模型的解可作为独立真源，MC让环境路径验证转移表与奖励索引。记录策略、每个状态样本数、terminal值和折扣。模型正确性不由残差保证；如果模拟器与表都共享同一错误，应加入手工路径解析（本章向右三步$-.05+.9(-.05)+.9^2=0.715$）。

参考：[Stanford CS234官方笔记：DP、MC与TD](https://web.stanford.edu/class/archive/cs/cs234/cs234.1224/CS234Win2019/slides/lnotes3.pdf)，并与[Sutton–Barto作者草稿第4/5章](https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf)定义核对；查阅2026-10-13。本章是自包含有限链，未复现大型控制任务。

[^mc]: [蒙特卡洛估计](../../glossary.md#monte-carlo)。

## 4.5 思考题

1. 为什么MC结果比最优价值低？
2. first-visit的目标应该从哪里开始？
3. DP残差小能否证明环境模型正确？

> 📖 **参考答案**：[Q1](../../qa/04-dp-mc-qa.md#q1) · [Q2](../../qa/04-dp-mc-qa.md#q2) · [Q3](../../qa/04-dp-mc-qa.md#q3)

## 4.6 代码与实际输出

在本书目录运行 `python scripts/run_exercises.py 4`。

<!-- CODE:exercises/02-value-methods/04_dp_mc.py START -->
```python
"""CPU有限吸收链：策略迭代与first-visit MC；独立线性方程。"""
import numpy as np


def transition(s,a):
    next_state=s+(-1 if a==0 else 1)
    return next_state,1. if next_state==4 else -.05


def evaluate(policy):
    p=np.zeros((3,3)); r=np.zeros(3)
    for s in range(1,4):
        for a in (0,1):
            ns,reward=transition(s,a); r[s-1]+=policy[s-1,a]*reward
            if ns not in (0,4): p[s-1,ns-1]+=policy[s-1,a]
    return np.r_[0,np.linalg.solve(np.eye(3)-.9*p,r),0]


def main():
    policy=np.full((3,2),.5); fixed=evaluate(policy)
    for step in range(5):
        v=evaluate(policy); new=np.zeros_like(policy)
        for s in range(1,4):
            q=[transition(s,a)[1]+.9*v[transition(s,a)[0]] for a in (0,1)]
            new[s-1,np.argmax(q)]=1.
        if np.array_equal(new,policy): break
        policy=new
    best=evaluate(policy); assert np.max(abs(best[1:4]-[.715,.85,1]))<1e-12
    print(f'actual CPU equal-policy V={fixed}; policy_iteration stable_after={step+1} evaluations, actions={policy.argmax(1)}, optimal_V={best}')
    rng=np.random.default_rng(4); estimates=[[] for _ in range(5)]
    for _ in range(20000):
        s=1; states=[]; rewards=[]
        while s not in (0,4):
            states.append(s); s,r=transition(s,int(rng.integers(2))); rewards.append(r)
        g=0.; returns=np.zeros(len(states))
        for t in reversed(range(len(states))): g=rewards[t]+.9*g; returns[t]=g
        for state in set(states): estimates[state].append(returns[states.index(state)])
    for s in range(1,4):
        values=np.array(estimates[s]); se=values.std(ddof=1)/np.sqrt(len(values))
        print(f'actual first-visit MC state={s}: visits={len(values)}, mean={values.mean():.6f}, SE={se:.6f}, exact={fixed[s]:.6f}')
        assert abs(values.mean()-fixed[s])<5*se
    print('DP知道模型，MC只用采样奖励；全部episode自然吸收结束，无截断当终止。未运行Gym/Atari。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/02-value-methods/04_dp_mc.py END -->

<!-- OUTPUT:exercises/02-value-methods/outputs/04_dp_mc.txt START -->
```text
actual CPU equal-policy V=[0.         0.05682773 0.23739496 0.58182773 0.        ]; policy_iteration stable_after=2 evaluations, actions=[1 1 1], optimal_V=[0.    0.715 0.85  1.    0.   ]
actual first-visit MC state=1: visits=20000, mean=0.051856, SE=0.002099, exact=0.056828
actual first-visit MC state=2: visits=9996, mean=0.226437, SE=0.004383, exact=0.237395
actual first-visit MC state=3: visits=6640, mean=0.566955, SE=0.006207, exact=0.581828
DP知道模型，MC只用采样奖励；全部episode自然吸收结束，无截断当终止。未运行Gym/Atari。
```
<!-- OUTPUT:exercises/02-value-methods/outputs/04_dp_mc.txt END -->
