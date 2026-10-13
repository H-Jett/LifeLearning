# 第11章 · PPO

## 11.1 保留old策略作比较

PPO采一批old策略数据，固定old log概率和优势，再做多个minibatch/epoch更新。每步比率$\rho=\exp(\log\pi_\theta-\log\pi_{\rm old})$要取**相同状态、相同动作**；不能用当前argmax动作的概率替换已采样动作。old指本轮采样策略，不是第15章长期冻结reference。

经典PPO-Clip[^ppo]最大化：
$$L^{clip}=\mathbb E_{\rm old}[\min(\rho\hat A,\operatorname{clip}(\rho,1-\epsilon,1+\epsilon)\hat A)].$$
代码用负号最小化。优势>0时，不再奖励比率超过上界的继续增加；优势<0时，不再奖励比率低于下界的继续减少。**另一方向仍有梯度**，不是把所有比率硬限制在区间内。

## 11.2 用导数检查裁剪分支

CPU float64实际计算epsilon0.2，ratios=[.5,.9,1.1,1.5]：

| 优势 | 对rho的目标导数 |
|---|---|
| +1 | [1,1,1,0] |
| −1 | [0,−1,−1,−1] |

负优势、rho1.5仍会受惩罚，正优势、rho0.5仍被鼓励上升。若先clip全部rho再乘优势，会错误地让这两项梯度消失。边界的不可微点由实现选择子梯度，本例避开恰好0.8/1.2。

## 11.3 clip不是信赖域证明

声明三动作old=[.001,.499,.5]、new=[.4,.499,.101]，若样本只覆盖动作1，其比率恰为1，但完整分布KL明显非零（见输出）。未采样动作可以剧烈变化；共享参数、minibatch更新、critic共享骨干还可改变其它状态。

因此常见工程补充是监控KL、clip fraction、entropy与回报，并按明确阈值提前停止更新。阈值是实现选择，不是裁剪公式保证。PPO常用于RLHF，但不是唯一或始终默认的方法，后续还会介绍DPO/GRPO。

## 11.4 实际小任务更新与范围

单状态Bernoulli动作奖励等于动作，初始p0.5，每轮重新采256条、4epoch、30轮、SGD0.5。优势使用这个小任务可解析的old价值，不训练critic或GAE。实际结果在输出中，独立精确期望奖励提升到>0.9。

\`\`\`mermaid
flowchart LR
 O[old采样并存logp] --> A[固定优势]
 A --> M[多个epoch裁剪更新]
 M --> K[监控KL与质量]
 K --> N[重新采样下一轮]
\`\`\`

目标归一化、value clipping、entropy bonus、优势标准化和提前停更需分别记录；不能把某库默认值说成PPO定义。参考：[PPO论文](https://arxiv.org/abs/1707.06347)、[Spinning Up PPO说明](https://spinningup.openai.com/en/latest/algorithms/ppo.html)，查阅2026-10-13。本章实际检查梯度并训练自定bandit，不复现完整PPO控制或LLM性能。

[^ppo]: [PPO裁剪](../../glossary.md#ppo-clip)。

## 11.5 思考题

1. 负优势rho1.5为何仍有梯度？
2. old和reference是同一个模型吗？
3. clip fraction低是否说明完整KL小？

> 📖 **参考答案**：[Q1](../../qa/11-ppo-qa.md#q1) · [Q2](../../qa/11-ppo-qa.md#q2) · [Q3](../../qa/11-ppo-qa.md#q3)

## 11.6 代码与实际输出

在本书目录运行 `python scripts/run_exercises.py 11`。

<!-- CODE:exercises/04-policy-optimization/11_ppo.py START -->
```python
"""CPU裁剪值/梯度、未采样动作KL反例与真实小PPO更新。"""
import torch


def main():
    torch.set_num_threads(1); torch.manual_seed(11); dtype=torch.float64
    ratios=torch.tensor([.5,.9,1.1,1.5]*2,dtype=dtype,requires_grad=True)
    advantage=torch.tensor([1.]*4+[-1.]*4,dtype=dtype)
    values=torch.minimum(ratios*advantage,ratios.clamp(.8,1.2)*advantage)
    grad=torch.autograd.grad(values.sum(),ratios)[0]
    assert grad.tolist()==[1.,1.,1.,0.,0.,-1.,-1.,-1.]
    print('actual clip objective values=',values.detach().tolist(),'; derivative wrt ratio=',grad.tolist())
    old=torch.tensor([.001,.499,.5],dtype=dtype); new=torch.tensor([.4,.499,.101],dtype=dtype)
    print(f'negative sample-only check: action1 ratio={new[1]/old[1]:.3f}, full_old_new_KL={(old*(old.log()-new.log())).sum().item():.6f}')
    theta=torch.nn.Parameter(torch.zeros((),dtype=dtype)); opt=torch.optim.SGD([theta],lr=.5)
    for iteration in range(30):
        with torch.no_grad():
            old_theta=theta.detach().clone(); old_dist=torch.distributions.Bernoulli(logits=old_theta)
            actions=old_dist.sample((256,)); old_logp=old_dist.log_prob(actions)
            advantages=actions-old_theta.sigmoid()
        for _ in range(4):
            current=torch.distributions.Bernoulli(logits=theta)
            ratio=(current.log_prob(actions)-old_logp).exp()
            loss=-torch.minimum(ratio*advantages,ratio.clamp(.8,1.2)*advantages).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    expected=theta.sigmoid().item(); assert expected>.9
    print(f'actual CPU PPO-style bandit:30 fresh batches x4 epochs,batch256,SGD.5,clip.2; exact_expected_reward .5->{expected:.6f}')
    print('无critic/GAE，多epoch内old_logp固定；clip不硬约束概率比率、所有状态KL或回报改善。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/04-policy-optimization/11_ppo.py END -->

<!-- OUTPUT:exercises/04-policy-optimization/outputs/11_ppo.txt START -->
```text
actual clip objective values= [0.5, 0.9, 1.1, 1.2, -0.8, -0.9, -1.1, -1.5] ; derivative wrt ratio= [1.0, 1.0, 1.0, 0.0, 0.0, -1.0, -1.0, -1.0]
negative sample-only check: action1 ratio=1.000, full_old_new_KL=0.793752
actual CPU PPO-style bandit:30 fresh batches x4 epochs,batch256,SGD.5,clip.2; exact_expected_reward .5->0.982591
无critic/GAE，多epoch内old_logp固定；clip不硬约束概率比率、所有状态KL或回报改善。
```
<!-- OUTPUT:exercises/04-policy-optimization/outputs/11_ppo.txt END -->
