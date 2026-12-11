# 实战项目3 · 训一个VLM：从正确更新到视觉依赖

## 能力目标与前置

前置为第三部分第12–16章、第四部分第17–22章，以及第7章的LLaVA接入。本项目把冻结、答案监督、低秩更新、packing边界和训练后评测组合成可验收的练习。

基础题用**实际HF随机tiny CLIP + Llama组成的LLaVA**，CPU即可、不下载模型权重。训练连接器及输出头的LoRA[^lora]，冻结视觉塔、语言主体和原输出头。用合成RGB颜色学习图像→单个答案token：颜色对应4/5/6，所有文字问题相同，不能靠问题词区分类别。

这不是预训练VLM微调质量复现，也不替代真实SFT数据集。基础题只自动验收packing元数据，不执行packed HF训练，不声称吞吐提高；真实数据、变长kernel和吞吐对照是进阶项。该范围已登记到路线图调整记录。

源码：[骨架](https://github.com/H-Jett/LifeLearning/blob/main/books/multimodal/projects/P3-vlm-sft/sft.py)与[评分器](https://github.com/H-Jett/LifeLearning/blob/main/books/multimodal/projects/P3-vlm-sft/check.py)。

## 任务分解

| Step | 交付物 | 难度/预计耗时 | 要核对什么 |
|---|---|---|---|
| 1 | lora_forward | 入门/30–45分钟 | 原线性层加`alpha/r × BA`，零B时等于base |
| 2 | token_loss | 中等/30–45分钟 | shift一次，有效答案分母，空目标拒绝 |
| 3 | pack_metadata | 中等/45–60分钟 | 累计段长、段内位置与因果mask |
| 4 | train | 中等/45–90分钟 | 固定SGD语义、清梯度、冻结与更新记录 |
| 5 | 看训练前后及错图对照 | 中等/30–60分钟 | 答案生成时没有把答案token放进输入 |

耗时为作者估计。函数契约见骨架docstring。训练循环接收`model(**batch).loss`，按固定参数与顺序循环；基础评分固定SGD无momentum、weight decay、累积或裁剪，以便独立比较一次更新。生产中并不要求采用这个优化器配置。

LoRA是低秩参数化方法。本项目只在输出头加rank=4、alpha=4 adapter，并训练连接器；它不是常见的全套attention投影LoRA配置。即使语言主体冻结，连接器仍需要通过语言主体反向，不要用no_grad切断这条路径。

## 验收标准

每项20分，全部通过才退出0：

- LoRA多前导维输出与合并权重解析式一致，输入/A/B梯度一致，零B回到原输出。
- 两样本2/5个有效目标的shift损失及梯度对齐独立log_softmax取值；空目标抛ValueError。
- 三组段长的累计元数据、位置和mask满足独立逐索引判断；空列表及非正长度拒绝。
- 一次SGD与评分器独立执行的更新一致，冻结参数逐元素不变，至少一个可训练参数更新。
- 实际tiny HF模型训练200步、lr=.05，最终训练loss<.1，低于首步；不同亮度/像素噪声的三色留出样本全部正确，循环错配图片后准确率下降，冻结参数不变。

数值对齐采用rtol=1e−5、atol=1e−6。评分范围由固定测试限定，不是所有输入上的形式化证明。留出只有三种合成颜色，不是开放域泛化评测。图像使用自定义简单`[-1,1]`映射，未宣称这是预训练CLIP的processor。

## 怎么验收

从本书目录运行：

```bash
cd projects/P3-vlm-sft
python check.py
```

或`python check.py --solution your_solution.py`，实现相同接口。需要PyTorch和transformers4.55.2；CPU可运行，升级后重新核对组件接口。

准备阶段的真实验证：TODO骨架0/100、退出1；内存中临时正确解100/100、退出0；错误损失分母被拒绝。正确解的受控数据输出：

```text
actual tiny HF: before=0.000, after=1.000, wrong_image=0.000,
first_loss=2.110323, last_loss=0.011755
Score: 100/100
```

没有保存或提交参考实现。这些数字证明评分器与此小任务能运行，不代表读者已经完成项目。预训练模型、真实数据与速度对照未在基础题中运行。

## 提示

<details><summary>先推导，再看提示</summary>

用合并权重等式检查LoRA输出，别忘rank分母。shift后的label决定监督位置。
packing中两个不同段的token即使前后相邻也不应互相读上下文。
对冻住的语言层保留连接器所需的输入梯度；过滤requires_grad参数建立优化器。
先用一步更新对齐参考，再跑200步。用不含答案token的前缀评测，换图片后重新计算视觉特征。

</details>

## 加分项

接入许可与来源明确的真实小数据集和固定revision预训练checkpoint，独立构造训练/验证组，并记录before/after、错图、文本基线和失败案例。

把第18章的packing语义扩展为模型支持的变长kernel：保留图像映射，先对齐logits与梯度，再在相同有效监督量、分辨率和数据覆盖下比较含数据等待的整步时间、显存与质量。稠密block mask不应宣称跳过所有无效计算。

以上不计基础100分，需自行提供实测证据；第38章进一步讨论优化与评测的完整闭环。

## 常见坑

把输出头LoRA称为所有语言层LoRA；冻结后no_grad包住LLM；把图片label泄漏到问题；
答案token仍在评测输入中；训练200次却没清梯度；高学习率下出现非有限损失后仍记录成功；
错图对照只换ID没有换像素；把合成颜色100%准确率当作一般视觉理解。

一手依据：[LoRA论文](https://arxiv.org/abs/2106.09685)、[HF LLaVA v4.55.2](https://github.com/huggingface/transformers/blob/v4.55.2/src/transformers/models/llava/modeling_llava.py)、[PyTorch SGD 2.8](https://docs.pytorch.org/docs/2.8/generated/torch.optim.SGD.html)，查阅2026-10-13。基础训练任务由本书设计，未复现论文质量数字。

[^lora]: [LoRA](../../glossary.md#lora)。
