# 第19章 · 训练稳定性

## 19.1 先区别三种坏消息

数值坏：NaN/inf、错误分母、概率口径不一致；行为坏：奖励涨而独立质量跌；探索坏：有效候选减少、组内全同、策略熵[^entropy]快速下降。它们可能同时出现，修复手段却不同。小学习率不修正checker错误，更大entropy不等于更多正确答案。

| 症状 | 先验证 | 改动后验收 |
|---|---|---|
| KL跳大 | old/ref版本、温度、mask、参数变化 | 固定batch概率与真实KL |
| reward涨质量跌 | 长度/格式混杂、checker漏洞 | 新候选独立质量 |
| 熵低、组内全同 | 采样、题难度、有效组比例 | 成败覆盖与成功率 |
| critic loss小价值错 | 目标、边界、覆盖 | 独立回报与分组误差 |

## 19.2 实际优化错误代理

CPU三候选，reference=[.8,.1,.1]，proxy=[1,1.2,2]，独立真质量=[1,.5,0]，刻意错设代理。Adam0.05优化200步的期望proxy减beta×KL，不是PPO/GRPO。

![实际代理、质量、KL和熵轨迹](figures/ch19_stability.png)

| beta | proxy起点→末 | 真质量起点→末 | 末KL | 末熵 |
|---|---|---|---:|---:|
| 0 | 1.12→1.994482 | .85→.005148 | 2.254701 | .038462 |
| .2 | 1.12→1.935582 | .85→.059374 | 1.910773 | .285825 |
| 2 | 1.12→1.173868 | .85→.795301 | .014251 | .741402 |

KL限制偏移，不修正错误proxy；beta2更靠近reference但真质量仍降。熵取决于目标和reference，“熵下降”不普遍代表失败，“熵上升”也不证明正确探索。[奖励过优化论文](https://arxiv.org/abs/2210.10760)提供背景，本章未复现其大模型曲线。

## 19.3 数值检查必须早于step

实际exp(logratio20)在FP16非有限、FP32有限。关键log概率差与exp可用FP32，但更大的差值在FP32也会溢出；不能忽略概率版本偏移。PPO裁剪是目标分支，不应硬夹所有ratio掩盖错误。

本例构造非有限loss，在backward/step前拒绝，参数未改。[PyTorch2.8 clip_grad_norm_文档](https://docs.pytorch.org/docs/2.8/generated/torch.nn.utils.clip_grad_norm_.html)的error_if_nonfinite可检测非有限范数；裁剪有限梯度幅度不等于修复inf/NaN、奖励或目标错误。

## 19.4 恢复需要独立证据

定位最早异常的batch，保留相对路径的数据/配置版本、有效token数、概率和奖励分布。先做固定batch单步回归，再重新采样检验完整质量分布。调整beta、epoch、clip或采样时一次改一项，不能只看被筛出来的成功组。

[DAPO v1报告](https://arxiv.org/html/2503.14476v1)讨论熵、动态采样和长度相关问题，其改动针对具体配方，不是普遍急救药。本章只运行人口目标优化与数值反例，没有大型RL训练。查阅2026-10-13。

[^entropy]: [策略熵](../../glossary.md#policy-entropy)。

## 19.5 思考题

1. KL小能保证真质量高吗？
2. 梯度裁剪能修复非有限loss吗？
3. 低熵为什么不总是坍缩？

> 📖 **参考答案**：[Q1](../../qa/19-stability-qa.md#q1) · [Q2](../../qa/19-stability-qa.md#q2) · [Q3](../../qa/19-stability-qa.md#q3)

## 19.6 代码与实际输出

在本书目录运行 `python scripts/run_exercises.py 19`。

<!-- CODE:exercises/07-engineering/19_stability.py START -->
```python
"""CPU真实代理目标优化轨迹：奖励/KL/熵与独立质量分离。"""
from pathlib import Path
import numpy as np
import torch


def main():
    torch.set_num_threads(1); dtype=torch.float64
    reference=torch.tensor([.8,.1,.1],dtype=dtype)
    proxy=torch.tensor([1.,1.2,2.],dtype=dtype); true=torch.tensor([1.,.5,0.],dtype=dtype)
    curves={}
    for beta in (0.,.2,2.):
        theta=torch.nn.Parameter(reference.log().clone()); opt=torch.optim.Adam([theta],lr=.05); rows=[]
        for _ in range(200):
            logp=theta.log_softmax(0); p=logp.exp(); kl=(p*(logp-reference.log())).sum()
            score=(p*proxy).sum(); quality=(p*true).sum(); entropy=-(p*logp).sum()
            rows.append([score.item(),quality.item(),kl.item(),entropy.item()])
            loss=-score+beta*kl; opt.zero_grad(); loss.backward(); opt.step()
        curves['beta_'+str(beta)]=np.array(rows)
        print(f'actual CPU population reward optimization beta={beta}: proxy {rows[0][0]:.6f}->{rows[-1][0]:.6f}, independent_quality {rows[0][1]:.6f}->{rows[-1][1]:.6f}, KL={rows[-1][2]:.6f}, entropy={rows[-1][3]:.6f}')
    assert curves['beta_0.0'][-1,1]<.05 and curves['beta_0.0'][-1,0]>1.95
    half=torch.tensor([20.],dtype=torch.float16).exp(); full=torch.tensor([20.],dtype=torch.float32).exp()
    print(f'actual exp(logratio20): FP16_finite={torch.isfinite(half).item()}, FP32_finite={torch.isfinite(full).item()}')
    parameter=torch.nn.Parameter(torch.tensor(1.)); before=parameter.detach().clone()
    nonfinite=parameter*float('inf')
    if torch.isfinite(nonfinite): raise AssertionError('expected nonfinite')
    assert torch.equal(parameter,before)
    print('nonfinite loss检查在backward/step前拒绝，本例参数未更新；不把裁剪梯度当修复inf。')
    target=Path(__file__).resolve().parents[2]/'.exercise-artifacts'; target.mkdir(exist_ok=True)
    np.savez(target/'rl19_stability.npz',**curves)
    print('本例枚举三候选目标，不是PPO/GRPO实训；奖励代理人为错设，KL限制偏移但不修正错误代理。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/07-engineering/19_stability.py END -->

<!-- OUTPUT:exercises/07-engineering/outputs/19_stability.txt START -->
```text
actual CPU population reward optimization beta=0.0: proxy 1.120000->1.994482, independent_quality 0.850000->0.005148, KL=2.254701, entropy=0.038462
actual CPU population reward optimization beta=0.2: proxy 1.120000->1.935582, independent_quality 0.850000->0.059374, KL=1.910773, entropy=0.285825
actual CPU population reward optimization beta=2.0: proxy 1.120000->1.173868, independent_quality 0.850000->0.795301, KL=0.014251, entropy=0.741402
actual exp(logratio20): FP16_finite=False, FP32_finite=True
nonfinite loss检查在backward/step前拒绝，本例参数未更新；不把裁剪梯度当修复inf。
本例枚举三候选目标，不是PPO/GRPO实训；奖励代理人为错设，KL限制偏移但不修正错误代理。
```
<!-- OUTPUT:exercises/07-engineering/outputs/19_stability.txt END -->
