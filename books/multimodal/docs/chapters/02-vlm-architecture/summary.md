# 第二部分小结：先核对接口，再比较模型

这部分把视觉信息进入语言模型的方式拆成四个选择：通道映射、长度压缩、位置组织与目标/训练接口。

| 章节 | 复盘问题 |
|---|---|
| [6 · 连接器](06-connectors.md) | 改D、改N与层间注入有什么不同？冻结与detach怎样区别？ |
| [7 · LLaVA](07-llava.md) | 占位展开、特征选层、answer-only目标与更新范围是否一致？ |
| [8 · 动态分辨率](08-dynamic-resolution.md) | 原图、原始patch、merge特征与最终LLM位置怎样计数？ |
| [9 · 多图/视频位置](09-positions-video.md) | 图/帧顺序、三轴ID、时间dtype和cache偏移是否核对？ |
| [10 · 模型拆解](10-model-interfaces.md) | checkpoint SHA、字段层级与每view预算是否明确？ |
| [11 · 压缩](11-token-compression.md) | 压缩位置、选择成本、信息误差与任务质量分别怎样验收？ |

```mermaid
flowchart LR
    A["固定版本与输入"] --> B["视觉特征与连接器"] --> C["占位/位置/mask"] --> D["语言logits与目标"] --> E["质量/成本评测"]
```

本部分真实运行的证据包含随机小Q-Former、tiny HF LLaVA接入/更新、Qwen2-VL动态视觉塔、
Qwen2.5-VL位置接口与时间截断反例、Gemma小projector、压缩数学特例及GPU算子计时。
没有将这些功能结果称为四模型质量排名或论文完整训练复现。

下一步完成[项目2 · 手搓mini-VLM](P2-mini-vlm.md)：把已经解释过的接口实现成代码，并与HF逐层/整体对照。
第三部分将讨论数据与训练范式，回答“接口能跑之后，模型怎样学会用图”。
参考资料和数字沿用各章可点击出处与实际日志。
