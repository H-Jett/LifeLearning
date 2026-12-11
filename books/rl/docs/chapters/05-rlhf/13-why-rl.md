# 第13章 · 为什么LLM需要RL

## 13.1 示范与评价回答不同问题

SFT最大化示范答案的log概率：学习“这些输入的示范是什么”。奖励优化问“模型自己采出的候选怎样得更高评价”。没有唯一标准文本的任务，可以提供比较而不是写完答案；可验证任务也可给规则奖励。两者可以组合，不能把“SFT做不到”说成数学上的普遍上限。

[InstructGPT论文](https://arxiv.org/abs/2203.02155v1)描述示范SFT、偏好排序与RL的阶段；[人类偏好RL原论文](https://arxiv.org/abs/1706.03741v4)说明比较轨迹片段来学习奖励。它们支持RLHF[^rlhf]路线，不证明任何任务上RL必胜SFT，也不保证优化出的行为等于所有人的意图。

## 13.2 明确优化目标和锚点

给prompt $x$、回答$y$、奖励$r(x,y)$、reference分布$\pi_{ref}$，一个常见目标为：
$$\max_\pi\,\mathbb E_{y\sim\pi}[r(x,y)]
-\beta D_{\rm KL}(\pi(\cdot\mid x)\|\pi_{ref}(\cdot\mid x)).$$

KL限制相对reference的偏移，$\beta>0$控制代价；奖励单位变化后同一beta含义也变。有限动作且reference处处为正时，变分最优解为：
$$\pi_*(y\mid x)\propto\pi_{ref}(y\mid x)\exp(r(x,y)/\beta).$$
这是给定奖励的解，不保证奖励正确。reference支持为0的动作会受KL支持限制，不能凭这公式称RL凭空获得未知知识。

## 13.3 实际三候选人口目标对照

CPU声明示范分布[.8,.1,.1]与质量[0,1,2]，不是人类打分。Adam优化SFT的精确人口交叉熵，得到示范分布，期望质量0.3；再从示范分布开始用LBFGS优化奖励-KL目标，分别beta0.2/.5/2，与独立闭式解最大误差8.202e−10/1.964e−9/1.325e−9。

| beta | 实际期望质量 | new/reference KL |
|---|---:|---:|
| .2 | 1.992588 | 2.258450 |
| .5 | 1.665810 | 1.385892 |
| 2 | 0.572919 | 0.074012 |

本例没有在线rollout，直接枚举三个候选求期望；用于隔离目标区别，不是LLM后训练跑分。初始均匀分布的期望质量甚至高于示范，所以不能把此设定称为SFT训练失败；它成功拟合了指定标签分布。

## 13.4 何时值得尝试奖励优化

先检查：评价是否比示范易提供；模型采样能否产生至少部分有用候选；reward能否识别其好坏；探索预算与独立回归是否可承担。奖励稀疏且候选全错时，仅增加更新次数可能无效。真实LLM还受语言概率、长度、工具环境、拒答与策略分布变化影响。

| 信号 | 直接训练内容 | 必需验收 |
|---|---|---|
| 示范 | 答案token概率 | 独立任务质量、模板与分布 |
| 偏好对 | 候选相对比较 | 标注分歧、排名泛化、长度混杂 |
| 规则奖励 | 明确可验证结果 | checker边界、错误接受率、执行协议 |

先定义评价标准，再选择方法；无法用loss下降替代真实任务质量。参考与实验查阅/运行日期2026-10-13；未训练语言模型或取得人类偏好数据。

[^rlhf]: [RLHF](../../glossary.md#rlhf)。

## 13.5 思考题

1. SFT和RL是否天然互斥？
2. 奖励优化闭式解为何不代表正确行为？
3. 本例为什么不能称RL全面优于SFT？

> 📖 **参考答案**：[Q1](../../qa/13-why-rl-qa.md#q1) · [Q2](../../qa/13-why-rl-qa.md#q2) · [Q3](../../qa/13-why-rl-qa.md#q3)

## 13.6 代码与实际输出

在本书目录运行 `python scripts/run_exercises.py 13`。

<!-- CODE:exercises/05-rlhf/13_why_rl.py START -->
```python
"""CPU人口目标优化：SFT拟合示范分布，KL约束奖励目标可独立求精确解。"""
import torch


def main():
    torch.set_num_threads(1); torch.manual_seed(13); dtype=torch.float64
    teacher=torch.tensor([.8,.1,.1],dtype=dtype); reward=torch.tensor([0.,1.,2.],dtype=dtype)
    theta=torch.nn.Parameter(torch.zeros(3,dtype=dtype)); opt=torch.optim.Adam([theta],lr=.1)
    for _ in range(500):
        loss=-(teacher*theta.log_softmax(0)).sum(); opt.zero_grad(); loss.backward(); opt.step()
    sft=theta.softmax(0).detach(); assert (sft-teacher).abs().max()<1e-8
    print(f'actual CPU population SFT: probabilities={sft.tolist()}, declared_expected_quality={(sft*reward).sum().item():.6f}')
    for beta in (.2,.5,2.):
        logits=torch.nn.Parameter(teacher.log().clone())
        optimizer=torch.optim.LBFGS([logits],max_iter=300,tolerance_grad=1e-12,
                                    tolerance_change=1e-16,line_search_fn='strong_wolfe')
        def closure():
            logp=logits.log_softmax(0); p=logp.exp()
            loss=-(p*reward).sum()+beta*(p*(logp-teacher.log())).sum()
            optimizer.zero_grad(); loss.backward(); return loss
        optimizer.step(closure)
        p=logits.softmax(0).detach(); exact=(teacher.log()+reward/beta).softmax(0)
        error=(p-exact).abs().max().item(); assert error<1e-7
        kl=(p*(p.log()-teacher.log())).sum().item()
        print(f'actual exact-expectation reward optimization beta={beta}: probs={p.tolist()}, reward={(p*reward).sum().item():.6f}, new_reference_KL={kl:.6f}, vs_closed_form_max_error={error:.3e}')
    print('三动作质量数字与示范分布为自定；无语言模型、人类偏好、在线rollout或SFT/RL通用优劣结论。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/05-rlhf/13_why_rl.py END -->

<!-- OUTPUT:exercises/05-rlhf/outputs/13_why_rl.txt START -->
```text
actual CPU population SFT: probabilities=[0.7999999999988034, 0.10000000000059825, 0.10000000000059825], declared_expected_quality=0.300000
actual exact-expectation reward optimization beta=0.2: probs=[0.00036063844184554316, 0.0066904380448046825, 0.9929489235133498], reward=1.992588, new_reference_KL=2.258450, vs_closed_form_max_error=8.202e-10
actual exact-expectation reward optimization beta=0.5: probs=[0.11430660689679052, 0.10557724169371889, 0.7801161514094905], reward=1.665810, new_reference_KL=1.385892, vs_closed_form_max_error=1.964e-09
actual exact-expectation reward optimization beta=2.0: probs=[0.6468826725120906, 0.13331615113939396, 0.21980117634851556], reward=0.572919, new_reference_KL=0.074012, vs_closed_form_max_error=1.325e-09
三动作质量数字与示范分布为自定；无语言模型、人类偏好、在线rollout或SFT/RL通用优劣结论。
```
<!-- OUTPUT:exercises/05-rlhf/outputs/13_why_rl.txt END -->
