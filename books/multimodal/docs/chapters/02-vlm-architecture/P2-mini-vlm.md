# 实战项目2 · 手搓mini-VLM：逐层对齐HF

## 能力目标与前置

完成后你能独立实现视觉特征选层、两层MLP、图像embedding接入、answer-only loss和整体前向。
前置：[第6章](06-connectors.md)、[第7章](07-llava.md)，第8–11章帮助理解接口变体与范围。

本项目采用**随机tiny CLIP+Llama**，不下载权重；评分使用实际HF LLaVA构造。
它验收接入的数值与梯度，不验收看图理解能力。预训练模型接入可作为加分项，不能用随机答案展示语义能力。
源码：[骨架](https://github.com/H-Jett/LifeLearning/blob/main/books/multimodal/projects/P2-mini-vlm/mini_vlm.py)与[评分器](https://github.com/H-Jett/LifeLearning/blob/main/books/multimodal/projects/P2-mini-vlm/check.py)。

## 任务分解

| Step | 交付函数 | 难度/预计耗时 | 重点 |
|---|---|---|---|
| 1 | select_features | 入门/15–30分钟 | 指定layer，按要求去CLS |
| 2 | project_features | 入门/30–45分钟 | Linear→GELU→Linear，权重方向与梯度 |
| 3 | insert_features | 中等/30–60分钟 | 分散占位、每样本数量检查、不修改原embedding |
| 4 | answer_loss | 中等/30–45分钟 | shift一次、忽略−100、有效目标分母、空目标拒绝 |
| 5 | forward | 中等/45–90分钟 | 组件组合，整体logits与HF一致 |

时间是作者估计，非学习速度统计。每个函数的shape与契约见docstring。
可调用所给HF组件；整体步骤不能直接调用HF整LLaVA forward代替实现。
骨架默认抛NotImplementedError，参考解答不入库。

## 验收标准

每组20分，总分100，全部通过才退出0：

- 多层选取与CLS保留/去除结果一致。
- projector输出与对输入的梯度对齐HF，rtol1e−5/atol1e−6。
- B=2分散图像位置正确替换，原embedding不变；每样本错数量抛ValueError。
- 不同回答长度的shift CE及梯度对齐；全忽略目标明确抛ValueError。
- 两种图像配置（16²/24²，patch8）的整体logits对齐HF，rtol1e−5/atol1e−6。

本项目限定每样本一张图，不包括多图变长batch、cache、generation或真实tokenizer模板。
分项基准使用实际HF模块/整体forward与独立解析loss；不是只对照读者实现的另一个函数。

## 怎么验收

在本书目录运行：

```bash
cd projects/P2-mini-vlm
python check.py
```

也可 `python check.py --solution your_solution.py`，实现相同接口。
运行环境：PyTorch与transformers4.55.2，CPU即可；升级后需核对接口。
准备阶段已检查TODO骨架输出0/100且退出1；内存中临时正确解通过100/100，未保存或提交参考实现。
这说明评分器正常判分，不代表读者已经完成项目。

## 提示

<details><summary>接口提示（先自己推导）</summary>

Linear权重形状与输入最后一维对应；GELU要采用规格中的近似模式。
先检查每个样本占位数量，再做替换；全batch总数对上还不够。
loss分母只计shift后有效目标。视觉位置虽然label被忽略，仍是回答上下文。
整体前向按第7章的计算图写，保持attention_mask一致并关闭cache。

</details>

## 加分项

增加错布局/错数量/多图顺序测试；验证projector训练时语言模型冻结仍能反向。
若接入预训练模型，另记录checkpoint/revision、processor/模板、任务输入与评分。
这些不计基础100分，不在本项目准备阶段声称已运行。

## 常见坑

把CLS算作patch；将projector权重方向写反；原地修改输入；仅检查batch总数；
label shift两次；把全部序列位置当loss分母；no_grad包住所需的上游梯度；
把随机小模型的数值对齐当成视觉理解能力。

一手实现依据：[HF v4.55.2 LLaVA](https://github.com/huggingface/transformers/blob/v4.55.2/src/transformers/models/llava/modeling_llava.py)，查阅2026-10-13。
