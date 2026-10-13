# 第8章 · 基线与方差

## 8.1 为什么能减掉一个数

回报大并不一定表示某动作比别的动作好。基线[^base]提供比较水平；优势$A^\pi=Q^\pi-V^\pi$按状态比较动作。但“减基线降低方差”需要条件，不能把任何中心化都称无偏。

在固定状态下，$b(s)$不依赖当前动作，且作为权重停止梯度，则：

$$\mathbb E_{a\sim\pi}[\nabla\log\pi(a\mid s)b(s)]
=b(s)\nabla\sum_a\pi(a\mid s)=0.$$

它说明**期望不变**，不说明任意$b$方差都降低。学习的critic与actor共享参数时，actor权重也要detach；否则会多出对$b$求导的项。[Spinning Up基线推导](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html)核对无偏条件。

## 8.2 一个价值基线反而更差的例子

本章CPU精确枚举单步Bernoulli策略，$p=\pi(1)=0.8$，奖励等于动作0/1，对logit的score为$a-p$，真梯度$p(1-p)=0.16$。

| 基线 | 期望梯度 | 单样本方差 |
|---|---:|---:|
| 0 | 0.16 | 0.0064 |
| $V=p=0.8$ | 0.16 | 0.0576 |
| $b_*=1-p=0.2$ | 0.16 | 0 |

最小方差标量基线按score平方加权，$b_*=\mathbb E[\|z\|^2R]/\mathbb E[\|z\|^2]$，$z=\nabla\log\pi$。本例两个动作对应的估计都变成0.16，故方差0。Value是平均回报，不自动等于这个带权平均；高维或路径相关时更复杂。[Greensmith等2001论文](https://proceedings.neurips.cc/paper/2001/hash/584b98aac2dddf59ee2cf19ca4ccb75e-Abstract.html)说明最优基线与普通价值基线的区别；这里独立玩具枚举，不复现其POMDP实验。

## 8.3 两种看似合理的错误

若基线依赖当前动作，取$b(a)=R(a)$，所有权重0，期望梯度从0.16变0，学习停止。仅因为实现里叫baseline不满足证明条件。

若用当前batch包含自身奖励的均值，基线也间接依赖当前动作。两个独立样本精确枚举得到均值基线梯度0.08，即真值一半；leave-one-out用另一个样本作基线则0.16。一般独立同分布单步设置下，自身batch均值带来$(1-1/B)$因子；episode相关、不同prompt不能未经推导照搬。

## 8.4 优势归一化不是另一个无偏定理

减均值与除标准差要区分。随机batch标准差改变梯度尺度与权重，不能用“score期望0”证明除法无偏；方差0时还要防NaN。按prompt分组、按token或按轨迹归一也会改变不同长度样本的贡献。

检查程序时优先打印原奖励、基线、优势、有效样本数及detach状态，再看最终loss。评估方差用独立批次和同一个固定策略，不能将训练中策略变化误认为估计噪声。查阅2026-10-13；本章实际运行精确枚举，没有神经critic训练。

[^base]: [基线](../../glossary.md#baseline)。

## 8.5 思考题

1. 价值基线为什么不是最小方差的通用解？
2. 当前batch均值为什么有偏差？
3. 除优势标准差为什么不能由基线证明推出无偏？

> 📖 **参考答案**：[Q1](../../qa/08-baselines-qa.md#q1) · [Q2](../../qa/08-baselines-qa.md#q2) · [Q3](../../qa/08-baselines-qa.md#q3)

## 8.6 代码与实际输出

在本书目录运行 `python scripts/run_exercises.py 8`。

<!-- CODE:exercises/03-policy-gradient/08_baselines.py START -->
```python
"""CPU精确枚举：基线保留期望但不保证降低方差；同batch均值偏差。"""
import itertools
import numpy as np


def main():
    p=.8; actions=np.array([0.,1.]); prob=np.array([1-p,p]); score=actions-p
    expected=p*(1-p)
    for name,b in [('none',0.),('value',p),('optimal_scalar',1-p)]:
        g=score*(actions-b); mean=prob@g; var=prob@(g-mean)**2
        assert abs(mean-expected)<1e-12
        print(f'exact Bernoulli p=.8 {name}: baseline={b:.3f}, mean_gradient={mean:.6f}, single_sample_variance={var:.6f}')
    bad=score*(actions-actions); print(f'action-dependent baseline=reward: mean_gradient={prob@bad:.6f} vs true={expected:.6f}')
    mean_estimate=0.; loo_estimate=0.
    for a in itertools.product([0.,1.],repeat=2):
        values=np.array(a); probability=np.prod(np.where(values==1,p,1-p))
        mean_estimate+=probability*np.mean((values-p)*(values-values.mean()))
        loo_estimate+=probability*np.mean((values-p)*(values-values[::-1]))
    assert abs(mean_estimate-expected/2)<1e-12 and abs(loo_estimate-expected)<1e-12
    print(f'exact batch2: own-batch mean baseline gradient={mean_estimate:.6f}; leave-one-out baseline gradient={loo_estimate:.6f}')
    print('解析式枚举而非LLM训练。价值基线可增方差，本例最小方差基线0.2，而V=0.8。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/03-policy-gradient/08_baselines.py END -->

<!-- OUTPUT:exercises/03-policy-gradient/outputs/08_baselines.txt START -->
```text
exact Bernoulli p=.8 none: baseline=0.000, mean_gradient=0.160000, single_sample_variance=0.006400
exact Bernoulli p=.8 value: baseline=0.800, mean_gradient=0.160000, single_sample_variance=0.057600
exact Bernoulli p=.8 optimal_scalar: baseline=0.200, mean_gradient=0.160000, single_sample_variance=0.000000
action-dependent baseline=reward: mean_gradient=0.000000 vs true=0.160000
exact batch2: own-batch mean baseline gradient=0.080000; leave-one-out baseline gradient=0.160000
解析式枚举而非LLM训练。价值基线可增方差，本例最小方差基线0.2，而V=0.8。
```
<!-- OUTPUT:exercises/03-policy-gradient/outputs/08_baselines.txt END -->
