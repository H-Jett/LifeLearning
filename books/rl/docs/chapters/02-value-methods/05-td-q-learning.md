# 第5章 · 时序差分与Q-learning

## 5.1 只走一步也能更新

MC等结局，TD(0)则用$r+\gamma V(S_{t+1})$作为目标，自举[^boot]当前估计。定义$\delta_t=R_{t+1}+\gamma V(S_{t+1})-V(S_t)$，更新$V(S_t)\leftarrow V(S_t)+\alpha\delta_t$。早期下一价值错，目标也会错；不能因为更新频繁就称无偏真回报。

训练对象要说清：TD prediction评估固定策略；TD control同时改动作选择。自举、on/off-policy和是否知道模型是不同维度，不能只用一个“采样”标签概括。

## 5.2 Sarsa和Q-learning的分界

Sarsa使用行为策略实际选出的下一动作$A_{t+1}$，目标$r+\gamma Q(S_{t+1},A_{t+1})$；Q-learning使用$\max_a Q(S_{t+1},a)$，学习贪心目标，行为却可用$\epsilon$-greedy探索。这就是本例的off-policy[^policy]：更新目标与生成数据的动作规则不同。

$$Q(s,a)\leftarrow Q(s,a)+\alpha\left[r+\gamma(1-\mathrm{terminated})\max_{a'}Q(s',a')-Q(s,a)\right].$$

terminal不自举；外部truncation仍需真实final observation的下一价值，不能拿reset后新episode的观察。若时间上限是任务本身结束，应建模为终止并包含剩余时间。

## 5.3 实际表格学习与独立答案

沿用第4章确定性吸收链，12000条episode随机从状态1–3开始，epsilon0.2，访问计数$N^{-0.6}$作步长。CPU实际结果：

| 状态 | 左Q | 右Q | greedy |
|---|---:|---:|---|
| 1 | −0.0500 | 0.7150 | 右 |
| 2 | 0.5935 | 0.8500 | 右 |
| 3 | 0.7150 | 1.0000 | 右 |

独立最优路径解析式对齐，日志六位小数最大误差0，最少动作访问500。没有从模型表直接更新Q，模型只用于解析验收。例子很小、确定性且访问足，不能当作大网络收敛证明。

声明$r=.3,\gamma=.9,Q(s')=[2,5]$：Q-learning目标4.8；若Sarsa下一动作0，目标2.1；若真正terminal，目标.3；若外部截断，仍4.8。把“是否结束采样”当自举mask会抹掉长期价值。

## 5.4 收敛承诺的条件

[Watkins–Dayan原论文](https://www.gatsby.ucl.ac.uk/~dayan/papers/cjch.pdf)给出表格条件下的收敛证明，需要状态动作反复采样及适当递减步长（每对$\sum\alpha=\infty,\sum\alpha^2<\infty$）、有界奖励等条件。本例有限访问不是对无限访问的证明。神经网络、固定学习率、数据分布漂移不自动满足该定理。

[Stanford官方DP/MC/TD笔记](https://web.stanford.edu/class/archive/cs/cs234/cs234.1224/CS234Win2019/slides/lnotes3.pdf)用于核对TD目标；[Gymnasium时间限制文档](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)核对两个结束信号。查阅2026-10-13。未调用Gym API或运行真实控制benchmark。

[^boot]: [自举](../../glossary.md#bootstrap)。
[^policy]: [on/off-policy](../../glossary.md#on-off-policy)。

## 5.5 思考题

1. Q-learning行为是epsilon-greedy，为何仍off-policy？
2. terminal和truncation的目标为何不同？
3. 本章误差几乎0能否证明DQN收敛？

> 📖 **参考答案**：[Q1](../../qa/05-td-q-learning-qa.md#q1) · [Q2](../../qa/05-td-q-learning-qa.md#q2) · [Q3](../../qa/05-td-q-learning-qa.md#q3)

## 5.6 代码与实际输出

在本书目录运行 `python scripts/run_exercises.py 5`。

<!-- CODE:exercises/02-value-methods/05_td_q.py START -->
```python
"""CPU表格Q-learning实际更新、解析最优值及Sarsa/终止目标对照。"""
import numpy as np


def main():
    rng=np.random.default_rng(5); q=np.zeros((5,2)); gamma=.9
    counts=np.zeros_like(q)
    for episode in range(12000):
        s=int(rng.integers(1,4))
        while s not in (0,4):
            a=int(rng.integers(2)) if rng.random()<.2 else int(q[s].argmax())
            ns=s+(-1 if a==0 else 1); reward=1. if ns==4 else -.05
            terminal=ns in (0,4); counts[s,a]+=1
            alpha=1/counts[s,a]**.6
            target=reward+(0 if terminal else gamma*q[ns].max())
            q[s,a]+=alpha*(target-q[s,a]); s=ns
    v=np.array([0,.715,.85,1,0])
    exact=np.array([[(-.05 if s-1!=4 else 1)+gamma*v[s-1],(1 if s+1==4 else -.05)+gamma*v[s+1]] for s in (1,2,3)])
    error=np.max(abs(q[1:4]-exact))
    assert error<.015
    print(f'actual CPU Q-learning12000 episodes, epsilon=.2, visit_count^-0.6; Q={q[1:4]}, min_visits={counts[1:4].min():.0f}, vs_exact_max_error={error:.6f}, greedy={q[1:4].argmax(1)}')
    next_q=np.array([2.,5.]); reward=.3
    print(f'declared next_Q={next_q}: Q-learning_target={reward+gamma*next_q.max():.3f}, Sarsa_if_next_action0={reward+gamma*next_q[0]:.3f}')
    print(f'termination_target={reward:.3f}; external_truncation_target={reward+gamma*5:.3f}; wrong_zero_tail={reward:.3f}')
    print('实际学的是表格确定性链；不证明函数逼近/固定学习率普遍收敛。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/02-value-methods/05_td_q.py END -->

<!-- OUTPUT:exercises/02-value-methods/outputs/05_td_q.txt START -->
```text
actual CPU Q-learning12000 episodes, epsilon=.2, visit_count^-0.6; Q=[[-0.05    0.715 ]
 [ 0.5935  0.85  ]
 [ 0.715   1.    ]], min_visits=500, vs_exact_max_error=0.000000, greedy=[1 1 1]
declared next_Q=[2. 5.]: Q-learning_target=4.800, Sarsa_if_next_action0=2.100
termination_target=0.300; external_truncation_target=4.800; wrong_zero_tail=0.300
实际学的是表格确定性链；不证明函数逼近/固定学习率普遍收敛。
```
<!-- OUTPUT:exercises/02-value-methods/outputs/05_td_q.txt END -->
