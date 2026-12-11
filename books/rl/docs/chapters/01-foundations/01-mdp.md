# 第 1 章 从监督学习到强化学习：MDP 骨架

> 本章目标：用一个能穷举的小任务，讲清状态、动作、奖励、回报与策略；
> 理解策略为什么会改变数据分布，再把这些概念映射到 LLM 生成。先建立问题定义，后续章节再讲如何学习策略。

## 1.1 从“给定答案”到“行动后拿反馈”

熟悉 SFT 的你通常有输入与示范回答：模型预测下一个 token，与示范 token 算交叉熵。
强化学习的基本反馈换成了“做完这个动作，你得到多少奖励”，而不是“这一步标准动作是什么”。[1][2]

| 维度 | 典型监督学习 / SFT | 本章的 RL 任务 |
|---|---|---|
| 训练反馈 | 已给定的目标标签或示范 | 执行动作后取得标量奖励 |
| 决策影响 | 在固定样本上预测 | 决定下一个状态和后续能取得的反馈 |
| 优化目标 | 拟合目标标签 | 最大化所定义的期望累积回报 |
| 数据来源 | 常用已有数据集 | 可由策略交互产生，也可使用已有交互数据 |

这是典型任务的对照，不是“监督学习只能离线、RL 必须在线”的定义。
离线 RL 可以使用固定的交互数据；在线训练则会让策略改变接下来收集到的数据。[1][2]

## 1.2 智能体与环境：把一个时间步写完整

智能体[^agent] 根据状态或观察选动作，环境返回下一次观察与奖励。
本书采用下面的时间索引：动作 $A_t$ 在时刻 $t$ 执行，之后取得 $S_{t+1}$ 与 $R_{t+1}$。
其他资料也可能把这次奖励记成 $r_t$；只要约定一致，含义相同。[1][2]

```mermaid
flowchart LR
    S["当前状态 / 观察 S_t"] --> P["策略 π：选择动作"]
    P --> A["动作 A_t"] --> E["环境"]
    E --> N["下一状态 S_(t+1)"]
    E --> R["奖励 R_(t+1)"]
    N --> P
```

别把奖励[^reward] 理解成动作标签。奖励只告诉你此次交互被怎样打分，
不直接告诉你哪个更早的决策贡献了这分数；奖励还可能晚很多步才出现。
把结果反馈归因到前面动作的问题，称为信用分配[^credit]。

## 1.3 MDP 的五个部件与马尔可夫性

马尔可夫决策过程[^mdp] 常写成 $(\mathcal S,\mathcal A,P,R,\gamma)$：[1][2]

| 符号 | 含义 | 本章例子 |
|---|---|---|
| $\mathcal S$ | 状态集合 | `start`、`work`、`terminal` |
| $\mathcal A$ | 动作集合，合法动作可依状态不同 | 开始时 `cash/invest`，工作时 `finish` |
| $P$ | 下一状态的条件分布 | 本章转移确定；其他任务可随机 |
| $R$ | 奖励规则，例如转移的期望奖励 | 立即拿 1，或先付 -0.2 后拿 2 |
| $\gamma$ | 折扣因子[^discount] | 主实验设为 0.9 |

还需指定初始状态分布。本章每轮从 `start` 开始，终止时停止采样。
奖励随机时，更完整的描述是下一状态与奖励的联合分布 $p(s',r\mid s,a)$。
写成转移 $P$ 与期望奖励 $R$ 是常见的简化，不能因此认为奖励一定是确定数值。

“马尔可夫”不是要求环境没有历史，而是**当前状态已经包含预测下一步所需的信息**。
在合法动作与当前状态给定后，更早历史不再提供额外的下一状态/奖励分布信息：[1]

$$
\Pr(S_{t+1}=s',R_{t+1}=r\mid S_0,A_0,\ldots,S_t,A_t)
=p(s',r\mid S_t,A_t).
$$

例如运动物体只有位置观察，未给速度；相同位置可能下一步向左，也可能向右。
位置可能不足以作为状态。观察[^observation] 是智能体取得的信息，状态是描述环境动力学所需的信息，
二者不一定相等。[1][2]

有限时限若属于任务本身，剩余时间也可能影响未来回报，通常要纳入状态表示。
不要把同名的“当前位置”在剩余 1 步和 100 步时无条件视为同一个状态。[3]

## 1.4 策略：模型输出的是动作分布

策略[^policy] $\pi(a\mid s)$ 给定状态后决定选动作的概率。
确定性策略只选择一个动作；随机策略允许多个动作具有非零概率。[1][2]

本章用一个数字 $p$ 定义策略：在 `start` 以概率 $p$ 选 `invest`，以概率 $1-p$ 选 `cash`；
在 `work` 总选 `finish`。策略不必由神经网络表示。

**策略与环境分工不同**：环境定义“做动作会怎样”，策略定义“我选择做什么”。
本章给定环境与三个策略，评估它们的表现。强化学习算法接下来才要解决：怎样利用反馈改进策略？

## 1.5 奖励与回报：先付出可能是好决策

轨迹[^trajectory] 是按时间排列的状态、动作与反馈。本章的两条完整路径如下：

```mermaid
flowchart LR
    S["start"] -->|"cash：奖励 +1"| T["terminal"]
    S -->|"invest：奖励 -0.2"| W["work"]
    W -->|"finish：奖励 +2"| T
```

奖励是某一步的数值；回报[^return] 是从当前时刻往后的奖励之和。
对于在状态 $S_T$ 结束的 episode，用本书索引写折扣回报：

$$
G_t=\sum_{k=0}^{T-t-1}\gamma^k R_{t+k+1}.
$$

$G_t$ 是这条轨迹实际得到的回报；策略的目标可以定义为 $J(\pi)=\mathbb E_\pi[G_0]$。
期望包含初始状态、策略动作和环境的随机性；本章只有策略采样随机。[1][2]

取 $\gamma=0.9$，`cash` 的回报是 1；`invest` 是 $-0.2+0.9\times2=1.6$。
只看第一步奖励会拒绝 `invest`，却错过更高的完整回报。
取 $\gamma=0.4$ 时，`invest` 的回报变为 0.6，又应优先选 `cash`。
**改变折扣会改变优化目标**，不是不影响问题的训练技巧。

有界奖励、无限持续任务中，$0\le\gamma<1$ 能保证折扣和有限；$\gamma=1$ 不能保证这一点。
本章任务至多两步，因此 $\gamma=1$ 也有有限回报。[1][2]

## 1.6 真机：策略同时改变得分与看到的数据

精确枚举两条路径即可算出策略的目标：

$$
J(p)=(1-p)\times1+p\times(-0.2+2\gamma).
$$

主实验在 CPU 上用 Python 3.12.3 标准库运行：每策略 10,000 个 episode，固定随机种子 20261012。
没有训练网络或策略更新，采样结果与独立的两路径解析式对照。

| 策略 | $p$ | 精确期望回报 | 采样平均回报 | 平均回报的估计标准误 | `work` 访问数 |
|---|---:|---:|---:|---:|---:|
| 立即拿奖励 | 0 | 1.0000 | 1.0000 | 0.0000 | 0 |
| 各选一半 | 0.5 | 1.3000 | 1.2984 | 0.0030 | 4974 |
| 总是投入 | 1 | 1.6000 | 1.6000 | 0.0000 | 10000 |

中间策略的样本均值存在随机误差；标准误按独立 episode 的回报样本标准差除以 $\sqrt{10000}$ 估计。
两个确定策略与确定环境只有一条可能路径，所以这次标准误为零。

策略改变后，`work` 的访问数从 0 变为 10000。
如果旧数据都由 `cash` 产生，里面就没有 `invest` 的后续反馈；
在未知环境里，仅凭这份数据不能直接得到投入路径的真实回报。
我们的解析答案额外使用了完整环境模型，不能假装所有智能体都知道它。

还有一个指标陷阱：把全部 transition 的奖励直接求平均，`cash` 是 1.0，`invest` 是 0.9，
排序与折扣 episode 回报相反。它们衡量的是不同目标。平均奖励本身也能作为另一类 RL 任务的目标，
但不能在本章已定义的折扣目标下替换指标而不说明。[1][2]

## 1.7 终止与截断：日志结束不等于任务结束

Gymnasium 的 `step` 返回 `observation, reward, terminated, truncated, info`。[3][4]
本章借用这五项接口，教学环境只用标准库实现，**不是可直接通过 Gymnasium Env checker 的完整环境**。

- `terminated`：到达任务定义中的终止状态，如本章的 `terminal`。
- `truncated`：外部采样条件使记录提前结束，如强制只采一步。

本章对 `invest` 设置外部 `max_steps=1`，会记录 `start → work`，奖励 -0.2，
`terminated=False, truncated=True`。记录片段的回报确实只有 -0.2，但原任务完整路径的回报仍是 1.6。
不能直接把片段当成完整 episode 的回报标签。[3][4]

如果“一步后结算”本来就是任务规则，那是另一个任务定义，不能再把它称为原任务的外部截断。
LLM 的最大生成长度同样要按任务定义处理：是真正结束条件，还是采样器的限制？
下一章讲价值与贝尔曼方程时，会看到这一区分如何影响目标的计算。

## 1.8 把骨架搬到 LLM 生成

对于**纯文本、固定任务上下文、无工具交互**的一次回答，可以采用下面的教学建模：[5]

| MDP 元素 | token 级生成中的对应 |
|---|---|
| 初始状态 | 从提示分布采到的 prompt |
| 状态 | prompt 与已生成的完整前缀；必要时还包含影响奖励的任务信息 |
| 动作 | 采样下一个 token |
| 策略 | 语言模型给出的下一 token 分布 |
| 转移 | 把所选 token 追加到前缀，通常是确定的 |
| 奖励 | 例如完成回答后的规则/奖励模型打分；也可定义中间奖励 |
| 终止 | 按任务定义完成回答，例如生成结束标记 |

随机的是动作采样，**不需要环境转移随机才叫 RL**。
例如 prompt 与完整前缀已给定，下一个 token 被选中后，追加操作可以完全确定。
完整前缀保存生成历史，这不违反马尔可夫性；马尔可夫状态允许包含历史信息。

若截短观察、遗漏工具执行状态或隐含任务条件，就需要重新检查状态是否充分。
表中的 token 级分解是一个建模选择；也可以把整段回答视为一个动作，分析方式会变化。
本章还没有展开 PPO、KL 惩罚或价值头，后续会在这套符号上接入它们。

奖励函数也不等于真实质量。若只奖“出现某个关键词”，模型可能学会堆关键词。
这说明优化信号定义错了，不能只靠更强的优化算法解决。[5]

## 1.9 思考题

1. `invest` 的第一步奖励为负，为什么在 $\gamma=0.9$ 时仍优于 `cash`？什么时候顺序会反转？
2. 相同位置但速度不同的两次观察，为什么可能不能算作同一个马尔可夫状态？
3. `cash` 的每步平均奖励更高，能否因此判断它在本章目标下更好？
4. 一步采样上限截断了 `invest`，日志只得到 -0.2，能否把它当作完整路径回报？
5. LLM 的下一 token 是随机采样、追加转移是确定的，这仍然是 MDP 吗？完整前缀包含历史会违反马尔可夫性吗？

> 📖 **参考答案**（想清楚再看）：[Q1](../../qa/01-mdp-qa.md#q1) · [Q2](../../qa/01-mdp-qa.md#q2) · [Q3](../../qa/01-mdp-qa.md#q3) · [Q4](../../qa/01-mdp-qa.md#q4) · [Q5](../../qa/01-mdp-qa.md#q5)

## 1.10 资料、符号与实验边界

查阅日期均为 **2026-10-12**。环境与数值例子由本章自行定义，不能当作实际 RLHF 收益。

1. Sutton & Barto, *Reinforcement Learning: An Introduction*，第 2 版早期写作草稿（扉页标注 2014/2015），第 3 章。
   [Stanford 课程托管的草稿 PDF](https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf)：本次实际核对的版本，包含 MDP、奖励/回报与折扣；不是 2018 年正式版。本书采用 $R_{t+1}$ 索引。
2. [Spinning Up：Key Concepts in RL](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html)：与教材交叉核对状态/观察、策略、轨迹、期望目标；其奖励索引记作 $r_t$。
3. [Gymnasium：Handling Time Limits](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)：任务内时限、外部截断及剩余时间表示。
4. [Gymnasium：Env API](https://gymnasium.farama.org/api/env/)：核对 `reset` 与五项 `step` 返回值；练习借用接口结构，不依赖此库。
5. [InstructGPT 论文](https://arxiv.org/abs/2203.02155) 与 [作者的训练流程说明](https://openai.com/index/instruction-following/)：奖励模型与策略优化的关系。token 级状态表是本章明确给出的教学分解。

## 1.11 附录：可运行环境与真实输出

在本书目录运行 `python scripts/run_exercises.py 01`。只需要 Python 3 标准库；
枚举、采样与终止测试不需要 GPU，这次记录为 CPU 运行。后续神经网络与 LLM 实验再按需使用 CUDA。

<!-- CODE:exercises/01-foundations/01_mdp.py START -->
```python
#!/usr/bin/env python
"""第 1 章：两条路径的小 MDP。只用标准库，CPU 真机可复现。

评估给定策略，不执行策略学习。精确枚举与采样统计相互对照。
step 使用 observation,reward,terminated,truncated,info 五项接口，
但这个教学环境不是继承 Gymnasium 的完整 Env。
"""

from collections import Counter
import math
import platform
import random
from statistics import mean, stdev


class TinyMDP:
    # (当前状态, 动作) -> (下一状态, reward)
    TRANSITIONS = {
        ("start", "cash"): ("terminal", 1.0),
        ("start", "invest"): ("work", -0.2),
        ("work", "finish"): ("terminal", 2.0),
    }

    def __init__(self, max_steps=None):
        if max_steps is not None and max_steps < 1:
            raise ValueError("max_steps 必须为正数或 None")
        self.max_steps = max_steps
        self.reset()

    def reset(self):
        self.state, self.steps, self.done = "start", 0, False
        return self.state, {}

    def step(self, action):
        if self.done:
            raise RuntimeError("episode 已结束，请先 reset")
        key = (self.state, action)
        if key not in self.TRANSITIONS:
            raise ValueError("当前状态下动作无效")
        self.state, reward = self.TRANSITIONS[key]
        self.steps += 1
        terminated = self.state == "terminal"
        truncated = (not terminated and self.max_steps is not None
                     and self.steps >= self.max_steps)
        self.done = terminated or truncated
        return self.state, reward, terminated, truncated, {}


def rollout(env, invest_probability, rng):
    if not 0 <= invest_probability <= 1:
        raise ValueError("策略概率须在 [0,1] 内")
    state, _ = env.reset()
    trajectory = []
    while True:
        action = ("invest" if rng.random() < invest_probability else "cash") \
                 if state == "start" else "finish"
        next_state, reward, terminated, truncated, _ = env.step(action)
        trajectory.append((state, action, reward, next_state, terminated, truncated))
        state = next_state
        if terminated or truncated:
            return trajectory


def discounted_return(trajectory, gamma):
    return sum(gamma ** t * transition[2] for t, transition in enumerate(trajectory))


def exact_return(invest_probability, gamma):
    # 两条完整路径的解析答案，不依赖 rollout 实现。
    return (1 - invest_probability) * 1.0 + invest_probability * (-0.2 + gamma * 2.0)


def validate():
    rng = random.Random(1)
    cash = rollout(TinyMDP(), 0, rng)
    invest = rollout(TinyMDP(), 1, rng)
    assert [t[2] for t in cash] == [1.0]
    assert [t[2] for t in invest] == [-0.2, 2.0]
    for gamma in [0.0, 0.4, 0.9, 1.0]:
        for p in [0.0, 0.5, 1.0]:
            enumerated = (1-p) * discounted_return(cash, gamma) + p * discounted_return(invest, gamma)
            assert math.isclose(enumerated, exact_return(p, gamma), abs_tol=1e-12)
    limited = rollout(TinyMDP(max_steps=1), 1, rng)
    assert limited[-1][3:] == ("work", False, True)
    terminal = rollout(TinyMDP(max_steps=1), 0, rng)
    assert terminal[-1][3:] == ("terminal", True, False)
    for env, action, error in [(TinyMDP(), "finish", ValueError),
                               (TinyMDP(max_steps=1), "invest", RuntimeError)]:
        if error is RuntimeError:
            env.step(action)
        try:
            env.step(action)
        except error:
            pass
        else:
            raise AssertionError("无效动作/结束后 step 必须报错")
    print("解析回报、gamma 边界、终止/截断、无效动作检查通过。")


def sampling():
    episodes, gamma = 10000, 0.9
    print(f"\n固定策略评估：episodes={episodes}, gamma={gamma}, seed=20261012")
    print("policy        exact_G   sampled_G      SE     work_visits mean_step_reward")
    for name, p in [("cash", 0.0), ("mixed", 0.5), ("invest", 1.0)]:
        rng, env = random.Random(20261012), TinyMDP()
        returns, rewards, visits = [], [], Counter()
        for _ in range(episodes):
            trajectory = rollout(env, p, rng)
            returns.append(discounted_return(trajectory, gamma))
            rewards.extend(t[2] for t in trajectory)
            visits.update(t[0] for t in trajectory)
        se = stdev(returns) / math.sqrt(episodes)
        print(f"{name:10} {exact_return(p,gamma):9.4f} {mean(returns):11.4f} "
              f"{se:9.4f} {visits['work']:15} {mean(rewards):16.4f}")


def main():
    print(f"Python={platform.python_version()}, device=CPU, dependency=standard-library")
    validate()
    for p in [0.0, 1.0]:
        trajectory = rollout(TinyMDP(), p, random.Random(0))
        print(f"\np(invest)={p:.1f}: {trajectory}")
    sampling()
    print("\n折扣改变目标：")
    for gamma in [0.4, 0.9, 1.0]:
        print(f"gamma={gamma:.1f}: cash_G={exact_return(0,gamma):.2f}, "
              f"invest_G={exact_return(1,gamma):.2f}")
    limited = rollout(TinyMDP(max_steps=1), 1, random.Random(0))
    print(f"\n外部 max_steps=1: {limited}")
    print(f"观测片段回报={discounted_return(limited,0.9):.2f}; "
          f"完整 invest 路径回报={exact_return(1,0.9):.2f}")
    print("本练习只评估固定策略，没有训练网络或执行 RL 更新。")


if __name__ == "__main__":
    main()
```
<!-- CODE:exercises/01-foundations/01_mdp.py END -->

<!-- OUTPUT:exercises/01-foundations/outputs/01_mdp.txt START -->
```text
Python=3.12.3, device=CPU, dependency=standard-library
解析回报、gamma 边界、终止/截断、无效动作检查通过。

p(invest)=0.0: [('start', 'cash', 1.0, 'terminal', True, False)]

p(invest)=1.0: [('start', 'invest', -0.2, 'work', False, False), ('work', 'finish', 2.0, 'terminal', True, False)]

固定策略评估：episodes=10000, gamma=0.9, seed=20261012
policy        exact_G   sampled_G      SE     work_visits mean_step_reward
cash          1.0000      1.0000    0.0000               0           1.0000
mixed         1.3000      1.2984    0.0030            4974           0.9336
invest        1.6000      1.6000    0.0000           10000           0.9000

折扣改变目标：
gamma=0.4: cash_G=1.00, invest_G=0.60
gamma=0.9: cash_G=1.00, invest_G=1.60
gamma=1.0: cash_G=1.00, invest_G=1.80

外部 max_steps=1: [('start', 'invest', -0.2, 'work', False, True)]
观测片段回报=-0.20; 完整 invest 路径回报=1.60
本练习只评估固定策略，没有训练网络或执行 RL 更新。
```
<!-- OUTPUT:exercises/01-foundations/outputs/01_mdp.txt END -->

[^agent]: [智能体与环境](../../glossary.md#agent-env)。
[^reward]: [奖励（reward）](../../glossary.md#reward)。
[^credit]: [信用分配](../../glossary.md#credit-assignment)。
[^mdp]: [马尔可夫决策过程](../../glossary.md#mdp)。
[^discount]: [折扣因子](../../glossary.md#discount)。
[^observation]: [状态与观察](../../glossary.md#state-observation)。
[^policy]: [策略](../../glossary.md#policy)。
[^trajectory]: [轨迹与 episode](../../glossary.md#trajectory)。
[^return]: [回报（return）](../../glossary.md#return)。
