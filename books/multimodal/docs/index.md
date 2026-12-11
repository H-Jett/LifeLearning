# 多模态入门：给 LLM 工程师的一本书

> 一本"边学边记"的书，写给**已经熟悉纯文本 LLM、想转多模态**的算法工程师。
> 力求**正确**：书中的结论尽量在真机上跑出数据来验证，具体数字只当示例，讲的是规律。

## 这本书的出发点

你已经会的：Transformer、注意力、tokenizer、KV cache、预训练与 SFT。
你缺的其实不多，但很关键——**图像/音频这些连续信号，怎么变成 LLM 能吃的东西**，
以及围绕这件事长出来的一整套架构、训练范式和工程问题。

所以本书的讲法是：**处处从你已知的文本世界出发做类比**，
（"patchify 就是图像的 tokenizer"、"视觉 token 也要占 KV cache"），再讲差异。

## 怎么读这本书

- **正文**讲概念，配**真机实验**（代码在每章附录里，可直接复制运行）。
- 每章末尾有思考题（数量按内容而定），想清楚再看[参考答案](qa/01-image-to-tokens-qa.md)。
- **术语**首次出现处有脚注，全称与解释汇总在[术语表](glossary.md)。
- **在关键部分末尾安排[实战项目](chapters/01-vision-basics/P1-token-budget.md)**（全书 5 个，第三与第四部分合并为一个项目）：
  我给题目 + 骨架 + 自动评分脚本，你自己写代码、跑 `python check.py` 验收。
  这是把"看懂"变成"会做"的关键一步。

“已补齐”指正文、思考题、参考答案、练习源码与实际输出齐备；项目完成状态指题目、骨架和评分器可用。
读者骨架的TODO需要自己实现，初始评分失败属于预期。每章分别说明官方资料、受控实验与完整模型复现的范围。
例如第25章验证本地HTTP输入协议，第36章验证时间轴机制；实际引擎部署和Omni权重评测见各章的进阶验收说明。

## 全书大纲

完整课程见[**学习路线图**](roadmap.md)。分七部分：

| 部分 | 主题 | 你会获得 |
|------|------|----------|
| 一 | 从 LLM 到 VLM：视觉表征基础 | 看懂图像如何变成序列（✅ 已补齐） |
| 二 | VLM 架构：把视觉接进 LLM | 读懂任一 VLM 的结构与设计取舍 |
| 三 | 多模态训练：数据与范式 | 设计一套从零到可用的训练配方 |
| 四 | 多模态训练工程与规模化 ★ | 变长 token / 显存 / 并行 / 吞吐全打通 |
| 五 | 多模态推理与部署 | 给 VLM 服务做容量规划与调优 |
| 六 | 生成方向：扩散与统一模型 | 讲清扩散每一步，跑通生成管线 |
| 七 | 音频、全模态与实战 | 语音这条腿 + 端到端实战 |

**章节进度**：

- ✅ 第 1 章 [图像如何变成 token](chapters/01-vision-basics/01-image-to-tokens.md)
- ✅ 第 2 章 [ViT：把 Transformer 用到图像上](chapters/01-vision-basics/02-vit.md)
- ✅ 第 3 章 [CLIP：对比学习怎么把图文对齐](chapters/01-vision-basics/03-clip.md)
- 🛠 [实战项目 1 · 图像 token 预算计算器](chapters/01-vision-basics/P1-token-budget.md)（可做）
- ✅ 第 4 章 [视觉编码器家族（CLIP / SigLIP / DINOv2 / EVA）](chapters/01-vision-basics/04-encoder-families.md)
- ✅ 第 5 章 [预处理与分辨率](chapters/01-vision-basics/05-preprocessing.md)
- ✅ [第一部分小结](chapters/01-vision-basics/summary.md)
- ✅ 第 6 章 [连接器三条路线](chapters/02-vlm-architecture/06-connectors.md)
- ✅ 第 7 章 [LLaVA系](chapters/02-vlm-architecture/07-llava.md)
- ✅ 第 8 章 [动态分辨率](chapters/02-vlm-architecture/08-dynamic-resolution.md)
- ✅ 第 9 章 [位置编码、多图与视频](chapters/02-vlm-architecture/09-positions-video.md)
- ✅ 第 10 章 [主流模型拆解对比](chapters/02-vlm-architecture/10-model-interfaces.md)
- ✅ 第 11 章 [视觉token压缩](chapters/02-vlm-architecture/11-token-compression.md)
- ✅ [第二部分小结](chapters/02-vlm-architecture/summary.md)
- 🛠 [实战项目2 · 手搓mini-VLM](chapters/02-vlm-architecture/P2-mini-vlm.md)（骨架与评分器可用）
- ✅ 第 12 章 [训练阶段与冻结策略](chapters/03-training-paradigms/12-training-stages.md)
- ✅ 第 13 章 [多模态数据管线](chapters/03-training-paradigms/13-data-pipeline.md)
- ✅ 第 14 章 [指令数据构造](chapters/03-training-paradigms/14-instruction-data.md)
- ✅ 第 15 章 [偏好对齐与幻觉](chapters/03-training-paradigms/15-preference-grounding.md)
- ✅ 第 16 章 [评测体系](chapters/03-training-paradigms/16-evaluation.md)
- ✅ 第 17 章 [多模态显存预算](chapters/04-training-engineering/17-memory-budget.md)
- ✅ 第 18 章 [变长视觉token](chapters/04-training-engineering/18-variable-tokens.md)
- ✅ 第 19 章 [并行策略](chapters/04-training-engineering/19-parallel-strategies.md)
- ✅ 第 20 章 [数据吞吐](chapters/04-training-engineering/20-data-throughput.md)
- ✅ 第 21 章 [稳定性与调试](chapters/04-training-engineering/21-stability-debugging.md)
- ✅ 第 22 章 [MFU与性能剖析](chapters/04-training-engineering/22-mfu-profiling.md)
- 🛠 [实战项目3 · 训一个VLM](chapters/04-training-engineering/P3-vlm-sft.md)（骨架与评分器可用）
- ✅ 第 23 章 [VLM推理特征](chapters/05-inference/23-vlm-inference.md)
- ✅ 第 24 章 [缓存与复用](chapters/05-inference/24-cache-reuse.md)
- ✅ 第 25 章 [引擎支持](chapters/05-inference/25-engine-support.md)
- ✅ 第 26 章 [量化与端侧](chapters/05-inference/26-quantization-edge.md)
- 🛠 [实战项目4 · VLM服务压测与调优](chapters/05-inference/P4-serving-bench.md)（骨架与评分器可用）
- ✅ 第 27 章 [生成范式总览](chapters/06-generation/27-generation-families.md)
- ✅ 第 28 章 [扩散基础](chapters/06-generation/28-ddpm-basics.md)
- ✅ 第 29 章 [采样加速](chapters/06-generation/29-sampling-acceleration.md)
- ✅ 第 30 章 [架构演进](chapters/06-generation/30-architecture-evolution.md)
- ✅ 第 31 章 [条件与可控](chapters/06-generation/31-conditioning-control.md)
- ✅ 第 32 章 [视频生成](chapters/06-generation/32-video-generation.md)
- ✅ 第 33 章 [理解与生成统一](chapters/06-generation/33-unified-understanding-generation.md)
- 🛠 [实战项目5 · 从零实现扩散](chapters/06-generation/P5-ddpm.md)（骨架与评分器可用）
- ✅ 第 34 章 [语音表征与ASR](chapters/07-audio-omni/34-audio-asr.md)
- ✅ 第 35 章 [Speech LLM](chapters/07-audio-omni/35-speech-llm.md)
- ✅ 第 36 章 [Omni模型](chapters/07-audio-omni/36-omni.md)
- ✅ 第 37 章 [从零训一个mini-VLM](chapters/07-audio-omni/37-train-mini-vlm.md)
- ✅ 第 38 章 [VLM提速与评测](chapters/07-audio-omni/38-optimize-evaluate.md)
- ✅ 第 39 章 [面试专题](chapters/07-audio-omni/39-interview.md)

## 学习环境

39章正文、真实练习输出、答案册与5个项目已补齐。第37–38章是受控mini-VLM训练与同权重性能回归；项目保留待读者完成的骨架。

- 硬件：NVIDIA RTX 5090 (32 GiB) 单卡即可跑完第一部分的全部练习
- 软件：torch 2.8 (CUDA) · transformers 4.55 · Pillow 11 · numpy 1.26
- 实验用模型：Qwen2.5-VL-3B-Instruct（读它的 processor/config，够小够典型）、CLIP ViT-B/32

## 姊妹篇

通用推理与训练 infra（KV cache、PagedAttention、CUDA kernel、分布式并行）见
[《算法工程师的 Infra 入门》](https://h-jett.github.io/LifeLearning/infra/)。本书遇到这些概念直接引用，不重复。
