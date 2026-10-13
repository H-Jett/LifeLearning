# 第9章 · Actor-Critic

## 9.1 critic不是动作标签

Actor-Critic[^ac]中actor给动作分布，critic给“从这个状态预计拿多少”。一步TD误差$\delta=r+\gamma V_\phi(s')-V_\phi(s)$可作为优势估计；若$V_\phi=V^\pi$且转移正确，条件期望等于$A^\pi(s,a)$。近似critic不准确时，bootstrap优势可能有偏，不能用第8章纯状态基线证明消除所有误差。

actor最小化$-\log\pi_\theta(a\mid s)\operatorname{stopgrad}(\hat A)$；critic拟合停止梯度的回报目标。共享骨干时，critic loss仍会更新共享参数；仅detach优势不等于两路完全隔离。本章用独立表格参数，便于核验。

## 9.2 同步与异步不是同一个维度

A3C论文描述异步actor-learners；A2C通常汇总同一轮多个环境的rollout后同步更新。同步不意味着动作argmax，仍可随机采样。[A3C报告v2](https://arxiv.org/abs/1602.01783v2)与[SB3 2.7.0 A2C说明](https://stable-baselines3.readthedocs.io/en/v2.7.0/modules/a2c.html)用于核对命名；框架的n-step、优化器、归一化等需固定配置。

\`\`\`mermaid
flowchart LR
 P[actor采样] --> D[状态与奖励]
 D --> V[critic预测]
 V --> A[停止梯度的优势]
 A --> U[actor更新]
 D --> T[停止梯度的TD目标] --> C[critic回归]
\`\`\`

## 9.3 实际两步TD学习

状态为start、first_action0、first_action1，第二步结束。两步都选1奖励1，否则0，gamma1。CPU每轮64个episode、800轮，actor表格3×2 logits、critic三标量；分别Adam lr0.02/0.03。第一步目标$V(s_1)$、第二步目标末尾奖励，均停止梯度；actor按每条路径求和再按64取均值。

成功概率由$\pi(1\mid start)\pi(1\mid first\_action1)$独立计算，0.25→0.997396。最后一批样本奖励1不是精确期望1。学到critic [1.004338,0,1.000689]，当前策略真值[0.997396,0,0.998499]，最大误差0.006941。

| 更新 | batch平均奖励 | critic MSE |
|---|---:|---:|
| 1 | 0.281250 | 0.140625 |
| 100 | 0.984375 | 0.009081 |
| 800 | 1.000000 | 0.000006 |

critic原始参数不受[0,1]约束，因此能短暂超过真实最大回报1；目标随策略变化、稀有失败采样少，最后batch loss小仍不代表所有状态价值精确。强行clip价值会改变优化，应先排查而非掩盖误差。

## 9.4 该监控什么

同时记录策略回报、entropy、优势尺度、critic拟合误差、每个状态覆盖。解释方差前先固定策略；解释bias时分清MC基线与TD目标中下一价值误差。n-step回报在采样末尾bootstrap，跨episode需切断；第12章讨论GAE的两种mask。

参考还包括[Spinning Up VPG的actor/critic伪代码](https://spinningup.openai.com/en/latest/algorithms/vpg.html)，查阅2026-10-13。实验是同步batch的自定一步TD Actor-Critic，不是完整SB3 A2C、异步A3C或论文成绩复现。

[^ac]: [Actor-Critic](../../glossary.md#actor-critic)。本章由两套独立参数组成。

## 9.5 思考题

1. critic近似误差为什么会影响actor？
2. 为什么最后batch奖励1但精确成功率小于1？
3. A2C同步是否表示动作确定？

> 📖 **参考答案**：[Q1](../../qa/09-actor-critic-qa.md#q1) · [Q2](../../qa/09-actor-critic-qa.md#q2) · [Q3](../../qa/09-actor-critic-qa.md#q3)

## 9.6 代码与实际输出

在本书目录运行 `python scripts/run_exercises.py 9`。

<!-- CODE:exercises/03-policy-gradient/09_actor_critic.py START -->
```python
"""CPU同步batch、两步表格Actor-Critic，真实TD更新。"""
import torch


def main():
    torch.set_num_threads(1); torch.manual_seed(9)
    actor=torch.nn.Parameter(torch.zeros(3,2)); critic=torch.nn.Parameter(torch.zeros(3))
    actor_opt=torch.optim.Adam([actor],lr=.02); critic_opt=torch.optim.Adam([critic],lr=.03)
    def exact(): return (actor.softmax(-1)[0,1]*actor.softmax(-1)[2,1]).item()
    before=exact()
    for step in range(800):
        initial=torch.zeros(64,dtype=torch.long)
        d0=torch.distributions.Categorical(logits=actor[initial]); a0=d0.sample(); next_state=a0+1
        d1=torch.distributions.Categorical(logits=actor[next_state]); a1=d1.sample()
        reward=((a0==1)&(a1==1)).float()
        v0=critic[initial]; v1=critic[next_state]
        targets=torch.stack([v1.detach(),reward],1)
        values=torch.stack([v0,v1],1)
        advantages=(targets-values).detach()
        logp=torch.stack([d0.log_prob(a0),d1.log_prob(a1)],1)
        actor_loss=-(logp*advantages).sum(1).mean()
        critic_loss=(targets-values).square().mean()
        actor_opt.zero_grad(); actor_loss.backward(); actor_opt.step()
        critic_opt.zero_grad(); critic_loss.backward(); critic_opt.step()
        if step in (0,99,799): print(f'actual update={step+1}, sample_reward={reward.mean().item():.6f}, critic_MSE={critic_loss.item():.6f}')
    after=exact(); assert after>.98
    probabilities=actor.softmax(-1).detach()
    true_v=torch.tensor([after,0.,probabilities[2,1]])
    print(f'actual CPU synchronous Actor-Critic:800 updates,64 episodes/update,1-step TD,gamma1; exact_success before={before:.6f}, after={after:.6f}, learned_V={critic.detach().tolist()}, true_current_V={true_v.tolist()}, max_value_error={(critic.detach()-true_v).abs().max().item():.6f}')
    print('三种决策状态为start/first_action0/first_action1，第二步后terminal；没有共享网络、异步worker、Gym或A3C成绩复现。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/03-policy-gradient/09_actor_critic.py END -->

<!-- OUTPUT:exercises/03-policy-gradient/outputs/09_actor_critic.txt START -->
```text
actual update=1, sample_reward=0.281250, critic_MSE=0.140625
actual update=100, sample_reward=0.984375, critic_MSE=0.009081
actual update=800, sample_reward=1.000000, critic_MSE=0.000006
actual CPU synchronous Actor-Critic:800 updates,64 episodes/update,1-step TD,gamma1; exact_success before=0.250000, after=0.997396, learned_V=[1.0043376684188843, 0.0, 1.000688910484314], true_current_V=[0.9973962306976318, 0.0, 0.9984991550445557], max_value_error=0.006941
三种决策状态为start/first_action0/first_action1，第二步后terminal；没有共享网络、异步worker、Gym或A3C成绩复现。
```
<!-- OUTPUT:exercises/03-policy-gradient/outputs/09_actor_critic.txt END -->
