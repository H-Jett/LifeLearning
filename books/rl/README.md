# 强化学习：从基础到 LLM 后训练

> 📖 **在线阅读**：<https://h-jett.github.io/LifeLearning/rl/>
> 本书是书架仓库 [H-Jett/LifeLearning](https://github.com/H-Jett/LifeLearning) 中的一本，位于 `books/rl/`。

一本"边学边记"的强化学习入门书，从 MDP、策略梯度一路讲到 RLHF、PPO、GRPO——
面向**熟悉深度学习与大语言模型、但没系统学过 RL** 的算法工程师。

- **教学法**：概念 → 思考题 → 真机代码练习（小环境用 CPU，神经网络按需使用 RTX 5090）；思考题答案单独成册；穿插少量动手实战项目。
- **正确性纪律**：概念与数字先核对**一手资料**（论文 / 官方实现 / 权威教材），关键结论交叉验证，
  查不到宁可不写——见 [`CLAUDE.md`](CLAUDE.md)。
- **可移植 Markdown**：在 GitHub / 任意 Markdown 阅读器 / MkDocs 三边都能读；数学用 `$...$`。

## 现状

七部分21章正文、实际运行输出与参考答案已补齐，另有四个读者实战项目的骨架和独立评分器。
完整范围、实验限制与验收见[学习路线图](docs/roadmap.md)；项目TODO由读者完成，参考实现未入库。

“已补齐”包含正文、思考题、答案、代码和实际输出；LLM章节使用随机tiny模型验证机制，
完整后训练系统和真实任务评测属于进阶实践。项目骨架初始评分失败是留给读者实现的预期状态。

## 本地构建

在书架仓库根执行（推荐，会连带生成配色/PWA）：

```bash
python scripts/build_site.py --only rl
```

或单独调试本书：

```bash
cd books/rl && mkdocs serve
```
