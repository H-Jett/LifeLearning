# 第6章 · 深度Q网络

## 6.1 表格换成网络后，目标也会动

DQN用$Q_\theta(s,a)$替代独立表格。一次梯度更新可能同时改变许多状态动作；采样序列相关、目标依赖当前估计、数据由当前行为产生，这些反馈使训练难于普通给定标签回归。TD loss变小只说明拟合当前目标，不说明策略成功。

训练batch来自replay保存的$(s,a,r,s',terminated)$。随机抽样降低连续序列的局部相关并复用经验，但不让数据完全独立，也不修复错误环境奖励。目标网络[^target]提供变化较慢的自举标签：

$$y=r+\gamma(1-\mathrm{terminated})\max_{a'}Q_{\bar\theta}(s',a'),\qquad L=\operatorname{Huber}(Q_\theta(s,a)-\operatorname{stopgrad}(y)).$$

$\bar\theta$是target参数，Huber在大误差处减小平方惩罚；不是收敛保证。目标必须停止梯度，否则会同时改预测和标签以降低loss。硬复制每K步同步与$\bar\theta\leftarrow(1-\tau)\bar\theta+\tau\theta$软更新不同，记录自己采用哪种。

## 6.2 实际训练一个小神经Q函数

输入5状态one-hot，经32宽ReLU输出两个动作；CPU真实交互3000步，epsilon0.2，replay容量1000、batch32有放回抽样，Adam0.003，每100步硬复制target。episode自然结束后随机从1–3开始，与前两章相同奖励/折扣。

\`\`\`mermaid
flowchart LR
 N[online动作] --> E[环境转移] --> R[replay]
 R --> B[抽样batch] --> Q[online预测Q]
 B --> T[冻结target构造y]
 Q --> L[Huber loss]
 T --> L --> N
 N -. 每100步复制 .-> T
\`\`\`

学到$Q$约为[−.05,.715]、[.5935,.85]、[.715,1]，六位显示与解析式误差0，贪心均向右。first/last batch loss为0.051546/接近0，target参数grad始终None。这是实际神经训练结果，**没有replay/target消融，不以此证明缺掉任一项必然失败**。

## 6.3 max偏差与Double DQN

若每个动作的价值估计各带零均值噪声，先取最大会偏向正误差。CPU采样100000组两个标准正态，样本$\mathbb E[\max]\approx0.564262$，真实两动作值均0。相关性、噪声分布与真实动作差会影响偏差，不能说每次max都高估。

Double DQN用online选动作、target估值：

$$y_{\mathrm{double}}=r+\gamma Q_{\bar\theta}(s',\arg\max_a Q_\theta(s',a)).$$

声明online=[3,5]、target=[8,2]，r0.3、gamma0.9：普通DQN目标7.5，Double目标2.1。这里只检查公式差异，未做Double训练或性能对照。

## 6.4 复现边界与排查

先查终止mask、reset observation、target是否detach、replay存储是否被环境复用数组覆盖，再查学习率、奖励尺度和同步频率。评测独立greedy策略，记录环境步数、更新次数与多个seed。大词表LLM为每个token建立Q并max成本高，后续转向直接优化策略。

参考：[2015 DQN论文](https://www.nature.com/articles/nature14236)、[PyTorch官方DQN教程](https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning.html)、[Double DQN论文v3](https://arxiv.org/abs/1509.06461v3)，查阅2026-10-13。本章超参为自定，未复现Atari/CartPole或论文成绩。2013早期DQN稿与2015目标网络版本不能混称同一配方。

[^target]: [目标网络](../../glossary.md#target-network)。

## 6.5 思考题

1. target不停止梯度会发生什么？
2. replay是否让数据完全独立？
3. Double DQN一定比普通DQN目标小吗？

> 📖 **参考答案**：[Q1](../../qa/06-dqn-qa.md#q1) · [Q2](../../qa/06-dqn-qa.md#q2) · [Q3](../../qa/06-dqn-qa.md#q3)

## 6.6 代码与实际输出

在本书目录运行 `python scripts/run_exercises.py 6`。

<!-- CODE:exercises/02-value-methods/06_dqn.py START -->
```python
"""CPU真实小DQN：在线交互、replay、冻结target，与解析链对照。"""
import copy
from collections import deque
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def main():
    torch.set_num_threads(1); torch.manual_seed(6); rng=np.random.default_rng(6)
    net=nn.Sequential(nn.Linear(5,32),nn.ReLU(),nn.Linear(32,2))
    target=copy.deepcopy(net).requires_grad_(False); opt=torch.optim.Adam(net.parameters(),lr=.003)
    replay=deque(maxlen=1000); features=torch.eye(5); state=1; history=[]
    for step in range(3000):
        with torch.no_grad(): greedy=int(net(features[state]).argmax())
        action=int(rng.integers(2)) if rng.random()<.2 else greedy
        ns=state+(-1 if action==0 else 1); reward=1. if ns==4 else -.05; done=ns in (0,4)
        replay.append((state,action,reward,ns,done))
        state=int(rng.integers(1,4)) if done else ns
        if len(replay)>=32:
            indices=rng.integers(len(replay),size=32); b=[replay[int(i)] for i in indices]
            s,a,r,next_s,terminal=map(torch.tensor,zip(*b))
            with torch.no_grad(): y=r+.9*(~terminal)*target(features[next_s]).max(-1).values
            q=net(features[s]).gather(1,a[:,None]).squeeze(1)
            loss=F.smooth_l1_loss(q,y); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            history.append(loss.item())
        if (step+1)%100==0: target.load_state_dict(net.state_dict())
    v=np.array([0,.715,.85,1,0])
    exact=np.array([[-.05+.9*v[s-1],(1 if s==3 else -.05)+.9*v[s+1]] for s in (1,2,3)])
    with torch.no_grad(): got=net(features[1:4]).numpy()
    error=abs(got-exact).max(); assert error<.05
    assert all(p.grad is None for p in target.parameters())
    print(f'actual CPU neural DQN,3000 transitions,replay1000,batch32,hard_target100: Q={got}, max_error={error:.6f}, greedy={got.argmax(1)}, first_loss={history[0]:.6f}, last_loss={history[-1]:.6f}, target_grad=None')
    online=np.array([3.,5.]); target_values=np.array([8.,2.])
    print(f'declared next estimates: DQN target=.3+.9*8={.3+.9*8:.3f}; DoubleDQN chooses online action1 then target2 =>{.3+.9*2:.3f}')
    noise=rng.normal(size=(100000,2))
    print(f'actual independent zero-mean noisy values: E[max] sample={noise.max(1).mean():.6f} vs true max0')
    print('没有Atari/CartPole复现、target/replay消融或多seed收敛声明；DoubleDQN只验证目标差异。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/02-value-methods/06_dqn.py END -->

<!-- OUTPUT:exercises/02-value-methods/outputs/06_dqn.txt START -->
```text
actual CPU neural DQN,3000 transitions,replay1000,batch32,hard_target100: Q=[[-0.05000003  0.71500003]
 [ 0.5934999   0.85      ]
 [ 0.715       1.        ]], max_error=0.000000, greedy=[1 1 1], first_loss=0.051546, last_loss=0.000000, target_grad=None
declared next estimates: DQN target=.3+.9*8=7.500; DoubleDQN chooses online action1 then target2 =>2.100
actual independent zero-mean noisy values: E[max] sample=0.564262 vs true max0
没有Atari/CartPole复现、target/replay消融或多seed收敛声明；DoubleDQN只验证目标差异。
```
<!-- OUTPUT:exercises/02-value-methods/outputs/06_dqn.txt END -->
