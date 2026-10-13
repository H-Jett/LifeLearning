# 第12章 · 广义优势估计

## 12.1 把一步TD误差接起来

一步TD依赖下一价值，MC依赖整段奖励。GAE[^gae]给不同跨度一个指数权重：
$$\hat A_t^{GAE}=\sum_{l\ge0}(\gamma\lambda)^l\delta_{t+l},\quad
\delta_t=R_{t+1}+\gamma V(S_{t+1})-V(S_t).$$
有限rollout在边界停止求和，末尾按任务条件bootstrap。lambda0回到一步TD；lambda1在自然终止、尾值0时折叠为完整回报减当前价值，但外部截断仍依赖估计尾值。不能说lambda1在任意有限窗口下完全摆脱critic误差。

lambda改变估计跨度，不改变环境折扣目标gamma。较小lambda通常减少长路径噪声却更多依赖critic；它不是普遍最优旋钮，准确critic、奖励相关性与rollout长度都影响取舍。[GAE论文v6](https://arxiv.org/abs/1506.02438v6)及[Spinning Up PPOBuffer源码](https://github.com/openai/spinningup/blob/master/spinup/algos/pytorch/ppo/ppo.py)用于核对残差加权与末尾bootstrap。

## 12.2 必须区分两个mask

定义$b_t=1-\mathrm{terminated}_t$决定下一价值是否存在；$c_t=1-\mathrm{episode\_ended}_t$决定本次数组里下一项是否仍属于同一episode。外部truncation处$b=1,c=0$：
$$\delta_t=r_t+\gamma b_t V_{next,t}-V_t,\qquad
\hat A_t=\delta_t+\gamma\lambda c_t\hat A_{t+1}.$$

这里$r_t$代码字段对应本书$R_{t+1}$。自动reset环境需保存真正final observation，不拿reset后初态价值填入$V_{next}$。固定rollout窗口最后一项也应结束本次数组递推但可bootstrap，padding不参与目标。

## 12.3 实际边界fixture

CPU两段路径相邻存储：rewards=[1,2,3,4]，V=[.5,.6,.7,.8]，next_V=[.6,5,.8,0]。第2项外部截断、第4项终止；gamma.9。残差[1.04,5.9,3.02,3.2]。

| lambda | GAE优势 |
|---|---|
| 0 | [1.04,5.9,3.02,3.2] |
| .95 | [6.0845,5.9,5.756,3.2] |
| 1 | [6.35,5.9,5.9,3.2] |

逆递推与独立有限加权和误差0。lambda1首项价值目标6.85，等于$1+.9\times2+.9^2\times5$；第二段首项目标6.6，等于$3+.9\times4$。忽略截断尾或跨reset连上后段都会产生明显误差（见实际输出）。

\`\`\`mermaid
flowchart LR
 R[奖励与真实next value] --> D[terminal控制bootstrap]
 D --> A[从后向前递推]
 E[ended控制跨episode] --> A
 A --> T[优势加当前V为回归目标]
\`\`\`

## 12.4 接进PPO之前检查

保存old策略概率、old价值及末尾价值；GAE通常在本轮更新前计算并detach，多个epoch保持固定。单独校验lambda0、lambda1、单步terminal、外部truncation、数组边界与padding；项目2将这些作为独立验收。value target=A+V是lambda-return目标，不必在lambda<1时等于完整MC回报。

本章是真实运行的数学fixture，无critic训练、方差曲线或最佳lambda性能声明。查阅2026-10-13。

[^gae]: [GAE](../../glossary.md#gae)。

## 12.5 思考题

1. 外部截断为何两个mask不同？
2. lambda1一定是不含critic的MC吗？
3. 为什么把gamma和lambda混为一谈有问题？

> 📖 **参考答案**：[Q1](../../qa/12-gae-qa.md#q1) · [Q2](../../qa/12-gae-qa.md#q2) · [Q3](../../qa/12-gae-qa.md#q3)

## 12.6 代码与实际输出

在本书目录运行 `python scripts/run_exercises.py 12`。

<!-- CODE:exercises/04-policy-optimization/12_gae.py START -->
```python
"""CPU GAE逆递推与独立有限求和，区分bootstrap和episode延续mask。"""
import numpy as np


def gae(rewards,values,next_values,terminated,ended,gamma,lam):
    delta=rewards+gamma*(~terminated)*next_values-values
    advantage=np.zeros_like(delta); tail=0.
    for t in reversed(range(len(delta))):
        tail=delta[t]+gamma*lam*(not ended[t])*tail; advantage[t]=tail
    return delta,advantage


def main():
    r=np.array([1.,2.,3.,4.]); v=np.array([.5,.6,.7,.8]); nv=np.array([.6,5.,.8,0.])
    terminal=np.array([False,False,False,True]); ended=np.array([False,True,False,True])
    for lam in (0.,.95,1.):
        d,a=gae(r,v,nv,terminal,ended,.9,lam); ref=np.zeros(4)
        for t in range(4):
            for k in range(t,4):
                ref[t]+=(.9*lam)**(k-t)*d[k]
                if ended[k]: break
        assert np.max(abs(ref-a))<1e-12
        print(f'actual CPU lambda={lam}: delta={d}, advantage={a}, value_target={a+v}, finite_sum_error={abs(ref-a).max():.3e}')
    _,correct=gae(r,v,nv,terminal,ended,.9,.95)
    _,wrong_boot=gae(r,v,nv,ended,ended,.9,.95)
    _,wrong_cross=gae(r,v,nv,terminal,terminal,.9,.95)
    print(f'negative controls: zero_bootstrap_at_truncation_error={abs(wrong_boot-correct).max():.6f}, continue_trace_across_reset_error={abs(wrong_cross-correct).max():.6f}')
    # lambda1目标应等于完整片段回报加截断尾bootstrap：1+.9*2+.9^2*5=6.85。
    _,a=gae(r,v,nv,terminal,ended,.9,1.)
    assert abs(a[0]+v[0]-6.85)<1e-12 and abs(a[2]+v[2]-6.6)<1e-12
    print('第一段外部截断尾价值5，第二段自然终止；数据为明确fixture，无真实critic/控制性能或最佳lambda声明。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/04-policy-optimization/12_gae.py END -->

<!-- OUTPUT:exercises/04-policy-optimization/outputs/12_gae.txt START -->
```text
actual CPU lambda=0.0: delta=[1.04 5.9  3.02 3.2 ], advantage=[1.04 5.9  3.02 3.2 ], value_target=[1.54 6.5  3.72 4.  ], finite_sum_error=0.000e+00
actual CPU lambda=0.95: delta=[1.04 5.9  3.02 3.2 ], advantage=[6.0845 5.9    5.756  3.2   ], value_target=[6.5845 6.5    6.456  4.    ], finite_sum_error=0.000e+00
actual CPU lambda=1.0: delta=[1.04 5.9  3.02 3.2 ], advantage=[6.35 5.9  5.9  3.2 ], value_target=[6.85 6.5  6.6  4.  ], finite_sum_error=0.000e+00
negative controls: zero_bootstrap_at_truncation_error=4.500000, continue_trace_across_reset_error=4.921380
第一段外部截断尾价值5，第二段自然终止；数据为明确fixture，无真实critic/控制性能或最佳lambda声明。
```
<!-- OUTPUT:exercises/04-policy-optimization/outputs/12_gae.txt END -->
