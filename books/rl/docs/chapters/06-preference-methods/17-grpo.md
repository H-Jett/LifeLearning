# 第17章 · GRPO与组内相对优势

## 17.1 省的是critic，不是反馈

GRPO[^grpo]为每个prompt采$G$个回答，用组内奖励作比较，省掉学习价值函数的独立critic。奖励仍需规则或模型；[DeepSeekMath报告v3](https://arxiv.org/html/2402.03300v3)提出GRPO并讨论outcome/process监督，[R1报告v1](https://arxiv.org/html/2501.12948v1)采用规则奖励等具体配方。不能把一个报告的信号选择称为所有GRPO都免奖励模型。

本章定义outcome优势$A_i=(R_i-\bar R)/(\operatorname{std}_{pop}(R)+10^{-8})$，回答内每个有效token使用同一$A_i$。population std是实验约定，sample std会改变幅度。batch/prompt标准化、标准差floor和是否标准化都应记录；第8章解释了自身组均值与随机标准差不能自动继承无偏证明。

## 17.2 组内没有差异就没有这部分梯度

实际CPU，奖励[0,0,1,1]得到优势约[−1,−1,1,1]；[1,1,1,1]得到全0。全部失败也同理。增加epsilon只防除零，不创造相对学习信号；若另有KL项仍可能更新，不能说整步必然零梯度。

若独立二元成功概率p，组内同时包含成败的概率为$1-p^G-(1-p)^G$。极难或极易任务均可能大量零信号组。动态筛选任务或重采样改变分布与成本，必须统计筛选前后prompt、奖励、有效组比例。

CPU实际两prompt各8个Bernoulli候选，目标分别动作0/1，100轮新组、SGD0.3、每组一步裁剪更新、betaKL0，无critic。精确成功概率0.5→0.967395/0.964498。它验证分组更新，不复现DeepSeek权重、推理能力或多epochoff-policy修正。

## 17.3 长度归一化改变谁贡献更多

经典按回答平均的目标可写：
$$J=\frac1G\sum_i\frac1{|y_i|}\sum_t[\min(\rho_{it}A_i,\operatorname{clip}(\rho_{it},1-\epsilon,1+\epsilon)A_i)-\beta d_{it}].$$
old采样比率与reference KL仍是两套账本。按回答先除长度，与按所有有效token总数取均值不同。

实验两个回答长度1/4、优势+1/−1，对各自共享log比率参数求导：按回答均值为[−.5,.5]；全token均值为[−.2,.8]，长回答权重更大。[DAPO论文](https://arxiv.org/abs/2503.14476)与[TRL GRPO说明](https://huggingface.co/docs/trl/grpo_trainer)介绍相关归一化变体；不能只报GRPO名字就声称同一个目标。这里未训练DAPO或调用TRL，文档为查阅快照。

## 17.4 KL估计的采样条件

令$q=\pi_{ref}(a\mid s)/\pi_\theta(a\mid s)$，$d=q-\log q-1\ge0$。在$a\sim\pi_\theta$、支持条件满足时，$\mathbb E[d]=D_{KL}(\pi_\theta\|\pi_{ref})$。单token非负估计不等于完整分布KL，也不自动提供对期望目标无偏的梯度。

CPU枚举current=[.2,.8]、reference=[.5,.5]，$\mathbb E[d]=0.192745$与精确KL一致。若样本来自old且已做多epoch更新，需核对分布差异和实现修正，不能继续原样称当前分布的期望。

\`\`\`mermaid
flowchart LR
 P[同prompt一组候选] --> R[规则或模型奖励]
 R --> A[组内优势与零方差统计]
 A --> U[裁剪目标及明确长度归一]
 F[reference概率] --> U
 U --> E[重新采样与独立评测]
\`\`\`

查阅2026-10-13。本例没有真实LLM、语义奖励或多epoch重要性纠偏实验；项目4会验收tiny语言模型的一次实际更新。

[^grpo]: [GRPO](../../glossary.md#grpo)。

## 17.5 思考题

1. GRPO还需要奖励模型吗？
2. 全错组应该把优势强行设为负数吗？
3. 按token与按回答归一等价吗？

> 📖 **参考答案**：[Q1](../../qa/17-grpo-qa.md#q1) · [Q2](../../qa/17-grpo-qa.md#q2) · [Q3](../../qa/17-grpo-qa.md#q3)

## 17.6 代码与实际输出

在本书目录运行 `python scripts/run_exercises.py 17`。

<!-- CODE:exercises/06-preference-methods/17_grpo.py START -->
```python
"""CPU真实组内策略更新、零方差与长度归一化/非负KL估计对照。"""
import torch


def group_advantages(rewards):
    return (rewards-rewards.mean(-1,keepdim=True))/(rewards.std(-1,unbiased=False,keepdim=True)+1e-8)


def main():
    torch.set_num_threads(1); torch.manual_seed(17); dtype=torch.float64
    declared=torch.tensor([[0.,0.,1.,1.],[1.,1.,1.,1.]],dtype=dtype)
    print('actual population-std group advantages:',group_advantages(declared).tolist())
    assert group_advantages(declared)[1].abs().sum()==0
    theta=torch.nn.Parameter(torch.zeros(2,dtype=dtype)); optimizer=torch.optim.SGD([theta],lr=.3)
    targets=torch.tensor([0.,1.],dtype=dtype)[:,None]
    for _ in range(100):
        dist=torch.distributions.Bernoulli(logits=theta[:,None].expand(2,8))
        actions=dist.sample(); old=dist.log_prob(actions).detach()
        rewards=(actions==targets).double(); advantage=group_advantages(rewards)
        ratio=(dist.log_prob(actions)-old).exp()
        loss=-torch.minimum(ratio*advantage,ratio.clamp(.8,1.2)*advantage).mean()
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    success=torch.stack([1-theta[0].sigmoid(),theta[1].sigmoid()])
    assert success.min()>.9
    print(f'actual CPU 100 fresh group updates,prompts2,G8,SGD.3,betaKL0,no critic: exact_success .5->{success.detach().tolist()}')
    mask=torch.tensor([[1.,0.,0.,0.],[1.,1.,1.,1.]],dtype=dtype)
    a=torch.tensor([1.,-1.],dtype=dtype)[:,None]; parameter=torch.zeros(2,dtype=dtype,requires_grad=True)
    contribution=parameter[:,None].exp()*a*mask
    sequence=-((contribution.sum(-1)/mask.sum(-1)).mean())
    token=-contribution.sum()/mask.sum()
    seqgrad=torch.autograd.grad(sequence,parameter,retain_graph=True)[0]
    tokgrad=torch.autograd.grad(token,parameter)[0]
    print(f'actual length1/4 objective gradients: sequence_mean={seqgrad.tolist()}, global_token_mean={tokgrad.tolist()}')
    p=torch.tensor([.2,.8],dtype=dtype); ref=torch.tensor([.5,.5],dtype=dtype)
    ratio=ref/p; k3=ratio-ratio.log()-1; exact=(p*(p.log()-ref.log())).sum()
    estimate=(p*k3).sum(); assert abs(estimate-exact)<1e-12
    print(f'exact current-distribution expectation: nonnegative_k3={k3.tolist()}, E[k3]={estimate:.6f}, new_reference_KL={exact:.6f}')
    print('组std是本例population约定；一次新数据更新不检验off-policy多epoch修正，无DeepSeek/TRL/LLM性能复现。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/06-preference-methods/17_grpo.py END -->

<!-- OUTPUT:exercises/06-preference-methods/outputs/17_grpo.txt START -->
```text
actual population-std group advantages: [[-0.9999999800000003, -0.9999999800000003, 0.9999999800000003, 0.9999999800000003], [0.0, 0.0, 0.0, 0.0]]
actual CPU 100 fresh group updates,prompts2,G8,SGD.3,betaKL0,no critic: exact_success .5->[0.9673954192361399, 0.9644981830703984]
actual length1/4 objective gradients: sequence_mean=[-0.5, 0.5], global_token_mean=[-0.2, 0.8]
exact current-distribution expectation: nonnegative_k3=[0.5837092681258449, 0.09500362924573569], E[k3]=0.192745, new_reference_KL=0.192745
组std是本例population约定；一次新数据更新不检验off-policy多epoch修正，无DeepSeek/TRL/LLM性能复现。
```
<!-- OUTPUT:exercises/06-preference-methods/outputs/17_grpo.txt END -->
