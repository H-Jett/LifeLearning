# 实战项目4 · 在tiny语言模型上做一次GRPO更新

> 前置第16–18章；CPU，torch/transformers/numpy；难度★★★★☆，预计3–5小时。无需下载权重。

## 能力目标和交付

完成 `projects/P4-grpo-step/grpo.py` 四个TODO：组统计、真实HF动作logp、裁剪与reference KL、一次参数更新。评分器提供随机tiny Llama和**固定候选fixture**，不把它称为已完成在线RL训练。

| Step | 交付 | 时间/难度 |
|---|---|---|
| 1 | population组std、同分组0、detach与G1报错 | 30分钟/★★ |
| 2 | causal shift正确，按真实前缀对照 | 45分钟/★★★ |
| 3 | 每序列有效token均值，KL k3，old/ref/adv detach | 60分钟/★★★★ |
| 4 | eval口径的一次SGD并逐参数对齐 | 60分钟/★★★★ |

## 硬验收与命令

运行 `python projects/P4-grpo-step/check.py`。四项各25分：NumPy统计对齐；真实短前缀概率对齐（rtol1e−5/atol1e−6）；独立分段导数及KL梯度、padding无梯度、空序列报错；真实HF单步SGD与独立局部目标逐参数对齐，actor变化且reference无grad。全100退出0，其它退出1。

评分采用G2、两prompt四候选，回答长度1/2/1/2共6个有效token，非零reference差与beta0.1、clip0.2、SGD0.02。每回答先除自己的有效长度，再batch平均；不接受全token均值冒充该目标。固定候选无EOS生成、rollout吞吐或语义质量验收。

## 提示与加分项

<details><summary>从独立目标理解验收</summary>

ratio1处裁剪未激活，策略梯度等于负优势乘动作logp；KL分支对new_logp导数为1−exp(ref−new)。但数值loss仍按原GRPO公式返回，不能把局部线性梯度目标的值当原loss。
</details>

加分：按模型分布真实采G个新回答，记录behavior logp、奖励和有效组，再做多轮更新；按第18章严格checker给分，使用独立留出prompt评测；比较回答均值与token均值的长度偏差。

## 常见坑与范围

漏causal shift、把prompt加入mask、每个epoch刷新old、对advantage求导、reference更新、用整个batch token数代替每序列长度、把固定fixture得分称为语言能力提升。KL估计及多epoch分布修正另需核对。

维护验证（2026-10-13）：骨架0/100退出1；临时内存实现100/100退出0，真实HF单步参数与独立SGD对齐；错误全token归一且漏KL的实现被拒绝。临时实现未落盘。
