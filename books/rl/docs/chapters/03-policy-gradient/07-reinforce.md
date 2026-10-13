# 第7章 · 策略梯度与REINFORCE

## 7.1 分类器也能按回报更新

策略像分类器输出动作概率，却没有正确动作标签。REINFORCE用采样动作的回报给log概率加权：高回报动作的概率上升，低于基线的动作可下降。随机动作值本身不需可导，环境也不必提供梯度。

设有限H步、$\gamma=1$，$J(\theta)=\mathbb E_{\tau\sim p_\theta}[R(\tau)]$，$R$为整条路径奖励和。环境与初态不依赖$\theta$、允许交换导数和期望时，策略梯度[^pg]为：

$$\nabla J=\mathbb E\left[R(\tau)\sum_{t=0}^{H-1}\nabla_\theta\log\pi_\theta(A_t\mid S_t)\right].$$

轨迹概率是初态概率×每步策略概率×转移概率，取log后只有策略项求导。reward-to-go可丢掉当前动作之前的奖励，因为动作不能改变过去且score条件期望为0。与[Spinning Up推导](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html)及[1999策略梯度论文](https://proceedings.neurips.cc/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html)核对。

## 7.2 精确枚举验证采样梯度

CPU实验两个时间参数，动作0/1，完整状态含时间与历史，策略只读取时间。两步均选1才在末尾奖励1，其余0。$\pi_t(1)=\sigma(\theta_t)$，于是独立解析目标$J=p_0p_1$。

初始化theta=[0.2,−0.4]，精确$J=0.220655$，真实梯度[0.099331,0.132104]。采样50000条路径，score估计[0.098757,0.131340]，最大误差0.000763。对比的是相同参数下的期望梯度和随机估计，不能要求每个batch完全等于真梯度。

\`\`\`mermaid
flowchart LR
 D[两个Bernoulli分布] --> A[采样两动作] --> R[末尾奖励]
 A --> L[动作log概率]
 R --> W[停止梯度的权重] --> O[负加权log概率]
 L --> O --> G[反向更新参数]
\`\`\`

## 7.3 真正执行学习

每次重新采样256条，SGD lr0.3，共200次更新；无critic和baseline。精确成功概率从0.220655升到0.957525，两步选择1概率为0.978785/0.978279。成功率由两者乘积计算，不能把训练采样中一次100%当期望成功率。

代码最小化$-\operatorname{mean}[\sum_t\log\pi_\theta(A_t\mid S_t)R]$。动作来自采样、奖励不求导；loss可正可负，其数值不是回报，训练后必须重新评估策略。原始[Williams 1992 REINFORCE论文](https://link.springer.com/article/10.1007/BF00992696)提出统计梯度更新；本机只复现这个自定小环境。

## 7.4 三个常见误用

第一，采样后把动作argmax当“标签”，忽略回报，变成复制自己。第二，同一批老数据反复用原始REINFORCE更新，参数改变后样本不再来自当前策略，估计失去原有条件。第三，折扣目标写成$J=\mathbb E[\sum_t\gamma^tR_{t+1}]$时，严格reward-to-go估计包含$\gamma^tG_t$；不能把本章$\gamma=1$公式无说明移植。

不同实现按轨迹或token归一会改变权重，特别是变长episode；说明优化的是哪个目标。项目1采用固定两步，因此除batch数的约定明确。查阅2026-10-13，未复现连续控制或LLM训练。

[^pg]: [策略梯度](../../glossary.md#policy-gradient)。

## 7.5 思考题

1. 动作不可导怎么还能学习？
2. 为什么一次batch梯度不等于解析梯度？
3. REINFORCE loss下降能否证明策略变好？

> 📖 **参考答案**：[Q1](../../qa/07-reinforce-qa.md#q1) · [Q2](../../qa/07-reinforce-qa.md#q2) · [Q3](../../qa/07-reinforce-qa.md#q3)

## 7.6 代码与实际输出

在本书目录运行 `python scripts/run_exercises.py 7`。

<!-- CODE:exercises/03-policy-gradient/07_reinforce.py START -->
```python
"""CPU真实REINFORCE更新；两步延迟奖励，精确枚举梯度对照。"""
import torch


def main():
    torch.set_num_threads(1); torch.manual_seed(7)
    theta=torch.tensor([.2,-.4],dtype=torch.float64,requires_grad=True)
    p=theta.sigmoid(); exact=p.prod(); true_grad=torch.autograd.grad(exact,theta)[0]
    samples=50000
    actions=torch.bernoulli(p.detach().expand(samples,2))
    reward=(actions==1).all(1).double()
    logp=torch.distributions.Bernoulli(logits=theta).log_prob(actions).sum(1)
    estimate=torch.autograd.grad((logp*reward).mean(),theta)[0]
    print(f'actual exact J={exact.item():.6f}, grad={true_grad.detach().tolist()}, sample REINFORCE grad={estimate.tolist()}, max_error={(estimate-true_grad).abs().max().item():.6f}, n={samples}')
    assert (estimate-true_grad).abs().max()<.005
    opt=torch.optim.SGD([theta],lr=.3); before=theta.sigmoid().prod().item()
    for _ in range(200):
        distribution=torch.distributions.Bernoulli(logits=theta)
        actions=distribution.sample((256,)); reward=(actions==1).all(1).double()
        loss=-(distribution.log_prob(actions).sum(1)*reward).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    after=theta.sigmoid().prod().item(); assert after>.95
    print(f'actual CPU 200 REINFORCE updates,batch256,SGD.3, gamma1: exact expected reward before={before:.6f}, after={after:.6f}, action1_probabilities={theta.sigmoid().detach().tolist()}')
    print('state=(time,history)，策略只使用time；奖励仅两步均选1时为1，无baseline或critic、无控制benchmark。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/03-policy-gradient/07_reinforce.py END -->

<!-- OUTPUT:exercises/03-policy-gradient/outputs/07_reinforce.txt START -->
```text
actual exact J=0.220655, grad=[0.09933145495594292, 0.1321035262283419], sample REINFORCE grad=[0.09875741766958859, 0.13134009887546969], max_error=0.000763, n=50000
actual CPU 200 REINFORCE updates,batch256,SGD.3, gamma1: exact expected reward before=0.220655, after=0.957525, action1_probabilities=[0.9787854243231765, 0.9782785486267975]
state=(time,history)，策略只使用time；奖励仅两步均选1时为1，无baseline或critic、无控制benchmark。
```
<!-- OUTPUT:exercises/03-policy-gradient/outputs/07_reinforce.txt END -->
