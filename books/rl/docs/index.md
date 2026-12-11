# 强化学习：从基础到 LLM 后训练

> 一本"边学边记"的强化学习入门书，从 MDP、策略梯度一路讲到 RLHF、PPO、GRPO——
> 面向**熟悉深度学习与大语言模型、但没系统学过 RL** 的算法工程师。

## 这本书想解决的问题

很多做 LLM 的工程师是"被 RLHF 拽进强化学习的"：会调 PPO 的超参，却说不清
优势函数为什么要减基线、KL 惩罚到底在拦什么、GRPO 相比 PPO 省掉了哪一块。
这本书从最小的 RL 骨架（状态、动作、回报）搭起，把每个概念都补上**为什么**，
最后落到今天 LLM 后训练真正在用的那套方法。

**读者画像**：懂反向传播、Transformer、预训练与 SFT；对 RL 只有零散印象。
所以本书**不重复讲深度学习基础**，而是处处**从监督学习/LLM 的世界做类比**再讲差异
（"策略就是一个会被自己的输出反过来训练的模型"）。通用 infra 概念引用姊妹篇
《算法工程师的 Infra 入门》，多模态相关引用《多模态入门》，不重复造轮子。

## 怎么学

每章遵循「**概念 → 思考题 → 真机代码练习**」：

1. 概念讲清楚，用小实验跑出数据（表格环境可在 CPU 上验证，神经网络实验按需使用 **RTX 5090**；具体数字只当示例，讲的是**规律**）；
2. 章末思考题，指向单独的答案册；
3. 附录内联本章的可运行练习代码与真机输出。

> **⚠️ 正确性优先。** RL 里"看起来对"的直觉特别多、也特别容易错（奖励设计、方差、偏差、
> 收敛条件）。本书的结论尽量交叉核对一手资料（论文原文、官方实现、权威教材），
> 查不到就宁可不写——见开发规范 `CLAUDE.md` 的查证纪律。

## 当前进度

七部分21章的正文、真实练习输出与答案册已补齐，四个项目提供读者骨架与独立评分器。任务与实验边界见各章和[学习路线图](roadmap.md)。

“已补齐”指每章的正文、思考题、参考答案、练习源码与实际输出齐备。
前半部分使用小环境验证学习与估计；LLM部分使用随机tiny模型验证概率、梯度和更新，完整后训练系统与真实任务评测需独立验收。
项目题目、骨架与评分器已备好，TODO由读者实现；未填写时评分失败属于预期。

- ✅ 第 1 章 [从监督学习到强化学习：MDP 骨架](chapters/01-foundations/01-mdp.md)
- ✅ 第 2 章 [回报、价值与贝尔曼方程](chapters/01-foundations/02-returns-bellman.md)
- ✅ 第 3 章 [探索与利用](chapters/01-foundations/03-exploration.md)
- ✅ 第 4 章 [动态规划与蒙特卡洛](chapters/02-value-methods/04-dp-mc.md)
- ✅ 第 5 章 [时序差分与Q-learning](chapters/02-value-methods/05-td-q-learning.md)
- ✅ 第 6 章 [深度Q网络](chapters/02-value-methods/06-dqn.md)
- ✅ 第 7 章 [策略梯度与REINFORCE](chapters/03-policy-gradient/07-reinforce.md)
- ✅ 第 8 章 [基线与方差](chapters/03-policy-gradient/08-baselines.md)
- ✅ 第 9 章 [Actor-Critic](chapters/03-policy-gradient/09-actor-critic.md)
- ✅ 第 10 章 [信赖域与TRPO](chapters/04-policy-optimization/10-trpo.md)
- ✅ 第 11 章 [PPO](chapters/04-policy-optimization/11-ppo.md)
- ✅ 第 12 章 [广义优势估计](chapters/04-policy-optimization/12-gae.md)
- ✅ 第 13 章 [为什么LLM需要RL](chapters/05-rlhf/13-why-rl.md)
- ✅ 第 14 章 [奖励模型](chapters/05-rlhf/14-reward-model.md)
- ✅ 第 15 章 [把PPO用到LLM上](chapters/05-rlhf/15-llm-ppo.md)
- ✅ 第 16 章 [DPO及其变体](chapters/06-preference-methods/16-dpo.md)
- ✅ 第 17 章 [GRPO与组内相对优势](chapters/06-preference-methods/17-grpo.md)
- ✅ 第 18 章 [可验证奖励与RLAIF](chapters/06-preference-methods/18-rlvr-rlaif.md)
- ✅ 第 19 章 [训练稳定性](chapters/07-engineering/19-stability.md)
- ✅ 第 20 章 [rollout与分布式](chapters/07-engineering/20-rollout-distributed.md)
- ✅ 第 21 章 [评测与回归](chapters/07-engineering/21-evaluation.md)
- 🛠 [项目1 · 手写REINFORCE](chapters/03-policy-gradient/P1-reinforce.md)（骨架与独立评分器可用）
- 🛠 [项目2 · PPO裁剪与GAE](chapters/04-policy-optimization/P2-ppo-gae.md)（骨架与独立评分器可用）
- 🛠 [项目3 · 奖励学习与压力测试](chapters/05-rlhf/P3-reward-audit.md)（骨架与独立评分器可用）
- 🛠 [项目4 · tiny Llama GRPO单步](chapters/06-preference-methods/P4-grpo-step.md)（骨架与独立评分器可用）
- 硬件：NVIDIA RTX 5090 (32 GiB) 单卡即可跑完前几部分的练习；LLM 后训练部分按需上更大显存。

各章的实验限制随正文和输出记录，复跑时以对应章节声明的环境与验收范围为准。

## 相关的书

- [《算法工程师的 Infra 入门》](https://h-jett.github.io/LifeLearning/infra/)——推理、GPU 算子、分布式训练。
- [《多模态入门：给 LLM 工程师的一本书》](https://h-jett.github.io/LifeLearning/multimodal/)——从纯文本 LLM 到多模态。
