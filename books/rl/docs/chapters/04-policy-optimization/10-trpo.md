# 第10章 · 信赖域与TRPO

## 10.1 参数步长不等于分布步长

相同参数范数变化可能对应不同动作分布变化。信赖域[^tr]用KL描述新旧策略差异，但KL不是对称距离，必须给方向、状态分布及阈值。TRPO用old策略采样数据、比率$\rho=\pi_\theta(a\mid s)/\pi_{\rm old}(a\mid s)$乘old优势建立surrogate，限制更新。

本章约定$D_{\rm KL}(\pi_{\rm old}\|\pi_\theta)$、old访问状态平均：
$$\max_\theta\,\mathbb E_{\rm old}[\rho\hat A],\qquad
\mathbb E_{s\sim d_{\rm old}}[D_{\rm KL}(\pi_{\rm old}\|\pi_\theta)]\le\delta.$$

论文的理论性能界与实用平均KL近似不同，不能把理论单调保证直接套到有限样本、近似critic与回溯实现。[TRPO v5](https://arxiv.org/abs/1502.05477v5)与[Spinning Up说明](https://spinningup.openai.com/en/latest/algorithms/trpo.html)核对局部优化机制；文档公式的KL方向可能不同，使用时按代码确认。

## 10.2 局部自然梯度为什么出现

在old参数附近，目标一阶为$g^\top\Delta\theta$，KL二阶约为$\frac12\Delta\theta^\top F\Delta\theta$。$F$是此点KL Hessian，与适当条件下的Fisher一致。解出的方向为$F^{-1}g$，再缩放满足二次预算。

大模型不显式构造整个F，可用Hessian-vector product与共轭梯度近似，阻尼改善数值条件。**二次近似满足预算不代表真实KL一定满足**，还需在实际目标和KL上回溯；未找到合格步则保留old参数。

## 10.3 实际两维精确实验

单状态三动作bandit，reward=[0,1,2]，两个自由logit、第三固定0，避免softmax平移自由度使矩阵奇异。CPU float64用自动微分求Hessian，阻尼1e−5、预算0.01，线性方程解方向。

\`\`\`mermaid
flowchart LR
 G[目标梯度g] --> H[求解F方向]
 H --> N[按二次预算缩放]
 N --> K[检查真实KL和收益]
 K --> B[不合格则减半回溯]
\`\`\`

实际数字见输出：二次预算0.01，检查真实KL后接受合格候选，精确期望奖励提升。另做50倍普通梯度步，展示KL明显超出预算。这里只有一个状态，所以surrogate等于精确奖励差；多步环境的状态分布变化并未复现。

## 10.4 怎样解释一次失败

先查old概率是否固定、优势是否detach、Hessian方向、阻尼、KL方向与每状态聚合，然后查CG残差、回溯次数和收益预测误差。优势或概率支持不正确，求解器再精确也无用。平均KL小还可能掩盖少数状态剧烈变化，应按状态或任务分组检查。

本章没有大网络CG、真实rollout性能或控制benchmark，只验证局部二次约束与实际回溯。查阅2026-10-13。

[^tr]: [信赖域](../../glossary.md#trust-region)。

## 10.5 思考题

1. 二次KL等于预算为何仍要回溯？
2. KL方向可以省略吗？
3. 本例奖励提升能否证明实用TRPO单调？

> 📖 **参考答案**：[Q1](../../qa/10-trpo-qa.md#q1) · [Q2](../../qa/10-trpo-qa.md#q2) · [Q3](../../qa/10-trpo-qa.md#q3)

## 10.6 代码与实际输出

在本书目录运行 `python scripts/run_exercises.py 10`。

<!-- CODE:exercises/04-policy-optimization/10_trpo.py START -->
```python
"""CPU精确categorical带KL约束的一次局部自然梯度与回溯。"""
import torch


def main():
    torch.set_num_threads(1); dtype=torch.float64
    old=torch.tensor([.3,-.2],dtype=dtype); reward=torch.tensor([0.,1.,2.],dtype=dtype)
    def probs(theta): return torch.cat([theta,theta.new_zeros(1)]).softmax(0)
    p0=probs(old); baseline=(p0*reward).sum(); advantage=reward-baseline
    def surrogate(theta): return (probs(theta)*advantage).sum()
    def kl(theta):
        p=probs(theta); return (p0*(p0.log()-p.log())).sum()
    g=torch.func.grad(surrogate)(old); h=torch.func.hessian(kl)(old)
    direction=torch.linalg.solve(h+1e-5*torch.eye(2,dtype=dtype),g)
    delta=.01; full=direction*torch.sqrt(2*delta/(direction@h@direction))
    print(f'actual CPU local quadratic={.5*(full@h@full).item():.6f}, exact_old_new_KL={kl(old+full).item():.6f}, budget={delta}')
    for i in range(10):
        fraction=.5**i; candidate=old+fraction*full
        if kl(candidate)<=delta and surrogate(candidate)>0: break
    else: raise AssertionError('no accepted step')
    print(f'actual accepted backtrack_fraction={fraction:.3f}, KL={kl(candidate).item():.6f}, exact_expected_reward before={baseline.item():.6f}, after={(probs(candidate)*reward).sum().item():.6f}')
    assert kl(candidate)<=delta and surrogate(candidate)>0
    far=old+50*g
    print(f'negative control large unconstrained gradient step: KL={kl(far).item():.6f}, probs={probs(far).tolist()}')
    print('只解单状态bandit的2维局部问题，显式Hessian/solve；没有大网络CG、状态分布变化或TRPO控制性能复现。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/04-policy-optimization/10_trpo.py END -->

<!-- OUTPUT:exercises/04-policy-optimization/outputs/10_trpo.txt START -->
```text
actual CPU local quadratic=0.010000, exact_old_new_KL=0.010073, budget=0.01
actual accepted backtrack_fraction=0.500, KL=0.002511, exact_expected_reward before=0.889585, after=0.950349
negative control large unconstrained gradient step: KL=8.034225, probs=[1.8054880210940159e-09, 0.7732055016295768, 0.2267944965649352]
只解单状态bandit的2维局部问题，显式Hessian/solve；没有大网络CG、状态分布变化或TRPO控制性能复现。
```
<!-- OUTPUT:exercises/04-policy-optimization/outputs/10_trpo.txt END -->
