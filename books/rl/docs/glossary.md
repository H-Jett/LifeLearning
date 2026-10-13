# 术语表

<a id="pass-at-k"></a>
**pass@k**：在指定生成与验证协议下，k个候选至少一个正确的概率；不是某个排序器实际选中正确答案的概率。

<a id="policy-lag"></a>
**策略滞后（policy lag）**：生成行为策略版本与学习时当前策略版本之间的差异；必须保存behavior概率及版本，样本年龄不等于概率差。

<a id="policy-entropy"></a>
**策略熵**：给定状态动作分布的不确定性，离散分布为负sum(p log p)；统计需给状态/有效token范围，低熵不自动表示高任务质量。

<a id="verifiable-reward"></a>
**可验证奖励（RLVR信号）**：由明确的答案比较、执行测试或其它可检验协议给奖励；验证器自身的覆盖、解析和误判决定信号范围，不能推出过程全部正确。

<a id="grpo"></a>
**组内相对策略优化（GRPO）**：同prompt采样一组候选，用组内奖励构造相对优势进行策略更新，省独立critic；仍需要奖励信号，具体归一与KL约定依实现。

<a id="dpo"></a>
**直接偏好优化（DPO）**：利用回答在策略与reference之间的序列log概率比值构造偏好分类损失；经典离线DPO无在线rollout和独立critic。

<a id="response-mask"></a>
**回答mask（response mask）**：指定生成回答中的有效动作位置；排除prompt/padding，EOS是否包含按任务明确，因果logit需错位对齐。

<a id="bradley-terry"></a>
**Bradley–Terry偏好模型**：两候选被选择概率用其标量分数差的sigmoid建模；只约束相对分数，不能直接解释为绝对质量。

<a id="rlhf"></a>
**RLHF**：用人类反馈提供偏好或奖励信号，再优化策略的一类流程；反馈不必是直接动作标签，也不自动等于客观真值。

<a id="gae"></a>
**广义优势估计（GAE）**：对多步TD残差作gamma×lambda加权和；终止、截断、padding与采样边界分别决定bootstrap和递推。

<a id="ppo-clip"></a>
**PPO裁剪目标**：对重要性比率乘优势及其裁剪版本取较小者；限制有利方向的surrogate收益，不是概率比率或KL的硬约束。

<a id="trust-region"></a>
**信赖域（trust region）**：限制新旧策略分布变化的局部优化区域；KL约束方向、状态平均方式及近似求解需明确。

<a id="actor-critic"></a>
**Actor-Critic**：actor表示并优化策略，critic估计回报或优势供actor更新；critic目标误差和actor策略误差需要分别验收。

<a id="baseline"></a>
**策略梯度基线（baseline）**：从回报权重减去不依赖当前动作的量，条件score期望为0时不改期望梯度；有限batch基线和梯度传播需另检查。

<a id="policy-gradient"></a>
**策略梯度**：对参数化策略的期望回报求梯度；score-function估计通过动作log概率求导，不要求对环境或离散动作求导。

<a id="target-network"></a>
**目标网络（target network）**：用于构造自举目标的延迟参数副本；硬复制与软更新是不同同步方案，不是冻结全部学习。

<a id="bootstrap"></a>
**自举（bootstrapping）**：更新目标包含已有的价值估计；不是统计bootstrap重采样。TD误差为一步奖励加折扣下一价值减当前价值。

<a id="monte-carlo"></a>
**蒙特卡洛价值估计（MC）**：用实际采样的完整回报估计价值，不用下一状态的当前价值作目标；first-visit与every-visit的采样统计不同。

<a id="regret"></a>
**遗憾（regret）**：相对明确参照策略的累计回报损失；pseudo-regret使用真实期望奖励差，不能混同单次采样奖励差。

<a id="bellman"></a>
**贝尔曼方程**：把价值写成一步奖励与下一状态价值的期望递归；固定策略评估与最优控制使用不同算子。

> 每个词条前有 `<a id>` 锚点，正文脚注可跳转（三边通用）。按主题分组。
> 这里只收**已经确立、跨教材一致**的基础定义；有争议或快速演变的说法在正文里就地标注证据强度，
> 不进术语表。随正文推进逐步补充。

## 基础框架

<a id="agent-env"></a>
**智能体与环境（agent / environment）**：强化学习把世界拆成"做决策的智能体"和"其余一切（环境）"。
智能体在每一步取得观察、选一个动作，环境返回下一次观察和一个标量奖励。学习目标是让所定义的**期望回报**最大。

<a id="mdp"></a>
**马尔可夫决策过程（MDP, Markov Decision Process）**：强化学习的标准数学骨架，通常写作五元组
$(\mathcal{S}, \mathcal{A}, P, R, \gamma)$——状态集、动作集、状态转移概率、奖励规则、折扣因子。
还需指定初始状态分布；奖励随机时可用下一状态与奖励的联合分布描述。
“马尔可夫”指给定当前状态与动作后，更早的历史不再为下一状态/奖励分布提供额外信息。

<a id="reward"></a>
**奖励（reward）**：环境在交互后给出的标量反馈。本书将执行 $A_t$ 后取得的奖励记为 $R_{t+1}$。
奖励定义优化信号，不直接给出正确动作标签；它也不必等于真实任务质量。与 return 的“回报”区分使用。

<a id="return"></a>
**回报 / 累积回报（return）**：从某一时刻起，未来奖励的总和。对终止于 $S_T$ 的任务，
$G_t = \sum_{k=0}^{T-t-1} \gamma^k R_{t+k+1}$；持续任务可将上限延伸到无穷。
本书第 1 章优化它的期望，不能用平均单步奖励直接替代。

<a id="discount"></a>
**折扣因子（discount factor, $\gamma$）**：$0 \le \gamma \le 1$，衡量"未来的奖励打几折"。
越接近 1 越看重长期回报，越接近 0 越短视。对有界奖励的无限长任务，$\gamma<1$ 保证折扣和有限；
$\gamma=1$ 不保证。改变折扣通常也改变目标。

<a id="state-observation"></a>
**状态与观察（state / observation）**：状态包含预测环境下一步所需的充分信息；观察是智能体取得的信息，
可能只有状态的一部分。只有观察不意味着任务已被建模为完全可观察的 MDP。→ 第 1 章

<a id="trajectory"></a>
**轨迹与 episode（trajectory / episode）**：轨迹是交互过程中按时间排列的状态、动作和反馈；
episode 是从初始条件到结束的一轮交互，记录也可能因外部截断而提前停止。→ 第 1 章

<a id="termination-truncation"></a>
**终止与截断（termination / truncation）**：终止来自任务定义的结束条件；截断来自任务之外的采样限制。
截断时，最后观察对应的原任务状态不一定是终止状态。→ 第 1 章

<a id="credit-assignment"></a>
**信用分配（credit assignment）**：利用回报判断哪些状态与动作对结果作出了贡献。
奖励延迟或一串动作共同影响结果时尤其需要这一过程。→ 第 1 章

## 策略与价值

<a id="policy"></a>
**策略（policy, $\pi$）**：从状态到动作（分布）的映射 $\pi(a\mid s)$，即智能体的"行为方式"。
在 LLM 后训练里，语言模型本身就是策略——给定上文，输出下一个 token 的分布。

<a id="value"></a>
**价值函数（value function）**：在策略 $\pi$ 下，某状态（或状态-动作对）的**期望累积回报**。
状态价值记 $V^\pi(s)$，动作价值记 $Q^\pi(s,a)$。价值是"从这里往后大概能拿多少分"的估计。

<a id="advantage"></a>
**优势函数（advantage, $A$）**：$A^\pi(s,a) = Q^\pi(s,a) - V^\pi(s)$，
衡量"在状态 $s$ 选动作 $a$ 比平均水平好多少"。策略梯度里常用它替代原始回报以降低方差。

## 学习范式

<a id="on-off-policy"></a>
**on-policy / off-policy**：生成数据的行为策略与所评估/优化的目标策略是否一致。
Q-learning以探索行为数据学习greedy目标，属于off-policy。PPO通常归为on-policy算法，但本轮old策略数据可作有限多epoch更新，并用比率与裁剪控制偏移；不是每次梯度更新都重新采样。

<a id="exploration"></a>
**探索与利用（exploration vs exploitation）**：利用是"选目前看起来最好的动作"，
探索是"试试没试过的动作以获得更多信息"。两者存在张力，是 RL 特有的核心难题。
