# 第 4 章 视觉编码器家族：训练目标决定你拿到什么

> 本章目标：比较 CLIP、原始 SigLIP、DINOv2、EVA/EVA-CLIP 的监督信号与输出接口，
> 看清“会图文匹配”和“能给 LLM 提供视觉 token”之间的关系。比较范围固定到文末列出的论文与实现版本。

## 4.1 同样是 ViT，为什么不能随便换

文本世界里，两个 Transformer hidden size 一样，不代表它们的 embedding 空间可以直接拼接。
视觉世界也是如此：ViT 是架构骨架，**训练目标、数据与取出的层**决定表示的用途。

第 3 章讲过 CLIP 的整图向量与文本向量能比较。本章往前走一步：VLM 往往要的是一串 patch 特征，
它们还要经过连接器[^connector] 与 LLM 共同训练。把视觉塔换掉，即使张量形状相同，也需要重新验证对齐。

| 家族（本章范围） | 核心训练信号 | 原始模型是否含图文对齐路线 | 接入时先查什么 |
|---|---|---|---|
| CLIP（2021） | 图文对，双向 softmax 对比目标 | 是，配套文本塔与投影 | patch 特征和检索用整图向量的区别 |
| SigLIP（2023） | 图文对，逐 pair sigmoid 目标 | 是，配套文本塔 | 池化方式、logit scale/bias、输入预处理 |
| DINOv2（2023；论文 v2） | 图像多视图的教师/学生自蒸馏 | 基础视觉骨干没有配套文本塔 | CLS、patch，以及带 registers 的变体 |
| EVA（2022）与 EVA-CLIP（2023） | EVA 用可见 patches 预测被遮挡的 CLIP 视觉特征；EVA-CLIP 做图文对比训练 | 取决于具体 checkpoint | 是视觉骨干还是完整图文模型，具体训练阶段 |

机制分别核对论文与作者实现 [1]—[7]。表格描述的是训练路线，不是质量排名。

## 4.2 SigLIP：从“选出唯一配对”到“逐对判匹配”

CLIP 的一行 logits 对应“这张图在 N 条文本里应选哪条”。softmax 的分母把同一行的候选耦合起来；
双向目标还在列方向做同样的事。

SigLIP[^siglip] 保留双塔，把训练目标换为每个图文 pair 的二分类。
令 `z[i,j] = scale * cosine(image_i, text_j) + bias`；`y[i,j]` 在配对位置为 +1，其余为 -1。
原论文与作者实现采用以下归一化：[2][3]

```text
L_siglip = (1/N) * sum_i sum_j softplus(-y[i,j] * z[i,j])
softplus(u) = log(1 + exp(u))
```

这里除以 **N**，而非 `N*N`。直接把 `BCEWithLogitsLoss` 的默认 mean 当成原始目标，
会多除一次 N，改变损失和梯度尺度。稳定实现用 `softplus` 或 BCE-with-logits，避免先 sigmoid 再取 log。

对于固定 N、固定 scale/bias，正 pair 对其 **logit** 的导数是 `(sigmoid(z)-1)/N`，
不需要其他 pair 的分数进入一个 softmax 分母。
因此可以对不同 pair 分块累加，不必为了 softmax 归一化一次持有完整相似度矩阵。[2][3]

```mermaid
flowchart LR
    I["图像塔"] --> Z["图文 pair logits"]
    T["文本塔"] --> Z
    Z --> C["CLIP：逐行与逐列 softmax<br/>候选之间共同归一化"]
    Z --> S["SigLIP：逐 pair sigmoid loss<br/>各 pair 项求和"]
```

两个容易误读的点：

- **仍然有负样本，也仍然需要处理它们**。若计算所有 N×N pairs，计算量仍随 pair 数增长；
  分布式实现也可能要交换其他设备的特征。去掉全局 softmax 分母不等于去掉通信。
- **独立的是损失对 logits 的局部关系**。同一个图像 embedding 会参与多个 pair，模型参数又被全部样本共享。
  改一对数据仍可能影响其他 pair 的后续表示，不能推断“训练样本彼此独立”。

推理时 sigmoid 分数不随你添加其他候选而重新归一化，因此多个候选都可以有高分。
不过 `sigmoid(z)` 的输出也不自动成为目标业务域的可靠置信度；阈值与校准仍需真实数据。
只取 cosine、漏掉训练好的 bias，和完整模型打分也不是同一件事。

## 4.3 DINOv2：没有 caption，也能学视觉表征

DINOv2[^dinov2] 的基础预训练使用图像本身生成目标。
可以类比“给同一段文本两种扰动，让模型学到一致表示”，但这里还有 patch 级目标，不能只理解为整图一致性。[4][5]

教师看到某些图像视图，学生看到另一些视图；教师参数通过学生参数的指数移动平均更新。
图像级 DINO 目标让学生匹配教师的输出分布，patch 级 iBOT 目标让学生预测遮挡位置的教师 patch 分布。
论文同时介绍了目标分布处理与特征分散的设计。[4]
**只最小化两份特征的欧氏距离，并不是 DINOv2 的完整训练方法。**

```mermaid
flowchart LR
    I["同一张图"] --> T["教师：图像视图"]
    I --> S["学生：其他视图 / 遮挡 patches"]
    T --> GT["整图与 patch 目标分布"]
    S --> P["学生预测分布"]
    GT --> L["蒸馏损失"]
    P --> L
    S -. "参数 EMA 更新" .-> T
```

关键区别是：基础 DINOv2 没有把图像与一个配套文本塔直接对齐。
拿到图像向量后，不能把任意文本 embedding 投影到相同维度，就把点积当作图文匹配。
维度相等只允许点积计算，**不赋予它语义**。[4][5]

作者论文报告了图像级与像素级任务的迁移结果，作者代码暴露整图与 patch 特征。
这些是使用它作为视觉骨干的依据；“因此它必然比 CLIP 更适合某个 VLM”仍是要在你的训练与评测条件下验证的假设。

还有一个版本问题：无 registers 的基础版本与带 registers[^registers] 的版本，序列组成不同。
register tokens 是额外的可学习 token，不对应图像 patch；取空间网格前必须明确排除哪些 token。[5]
本章实验使用 Transformers 的无 registers `Dinov2Model`。

## 4.4 EVA 与 EVA-CLIP：一个名字下面有不同训练阶段

EVA[^eva] 的原始路线是：学生只见可见 patches，预测被遮挡区域的 **CLIP 视觉特征**。
因此目标不是原始 RGB 像素。它虽然可以用图像生成训练输入，教师目标仍承接 CLIP 的图文预训练信号。[6]

EVA-CLIP 则是图文对比模型路线，论文讨论了表征初始化、优化与增强方面的训练改进，作者仓库提供图像/文本特征提取接口。[7]
所以看到 checkpoint 名含 EVA，至少应继续确认：

1. 来自哪个子系列、哪个训练阶段？
2. 发布的是纯视觉 backbone、下游分类模型，还是带文本塔的图文模型？
3. VLM 使用的是 patch 层输出、池化输出，还是投影后的图文 embedding？

本章没有跑 EVA 前向或重训任何家族。关于它的说明来自原论文和作者实现，不能写成“本仓库复现的能力结论”。

## 4.5 接 LLM：先把输出接口查清楚

“拿视觉特征”至少有三个可能的对象：

| 对象 | 常见形状 | 主要意义 |
|---|---|---|
| patch 序列 | `[B, N_patch, D_v]` | 保留各 patch 的上下文特征，供连接器处理 |
| pooled 整图表示 | `[B, D_v]` | 用 CLS 或池化压成整图向量 |
| 图文投影后的表示 | `[B, D_joint]` | 用完整双塔的配套空间进行图文比较 |

这些接口不能互换。模型某一层的 `[B,N,D]` 也不保证只含空间 patches。
**核对实现后再做切片**，别在所有视觉塔里都无条件写 `tokens[:,1:]`。[1][5][8]

本章固定 Transformers 4.55.2，显式构造小视觉塔：输入 32×32，patch size 8，hidden size 64，2 层。
**全部随机初始化，没有加载预训练权重**。一张图有 4×4=16 个 patches，真实 CUDA 前向结果：

| 小模型 | 输出序列 | pooled | 排除特殊 token 后的 patch 序列 |
|---|---|---|---|
| CLIPVisionModel | `(1,17,64)` | `(1,64)` | `(1,16,64)` |
| SiglipVisionModel | `(1,16,64)` | `(1,64)` | `(1,16,64)` |
| Dinov2Model（无 registers） | `(1,17,64)` | `(1,64)` | `(1,16,64)` |

这里 CLIP/DINOv2 多出的一个是 CLS；SigLIP 的这个实现没有 CLS，用注意力池化得到整图输出。[1][5][8]
对 SigLIP 再去掉首 token，就会丢失一个真正的 patch。
随机模型足够检查接口，却没有视觉识别或图文对齐能力，**这张表不能比较模型能力**。

## 4.6 真机：损失的耦合到底差在哪

另一项实验固定一个 2×2 logit 矩阵，只把负 pair `z[0,1]` 从 -1 改为 3；正 pair `z[0,0]=2` 不变。
比较损失对正 pair logit 的梯度：

| 负 pair logit | CLIP 对正 logit 的梯度 | SigLIP 对正 logit 的梯度 |
|---:|---:|---:|
| -1 | -0.023713 | -0.059601 |
| 3 | -0.194621 | -0.059601 |

CLIP 的行 softmax 竞争变激烈，因此正 pair 梯度改变；SigLIP 在固定 N 下的这个局部导数不变。
**总损失仍改变**：负 pair 自己的损失增大了。对 logits 的梯度性质不等于对共享模型参数的梯度互不影响。

实验还对随机 4×4 logits 检查完整 SigLIP 损失、分块求和及 BCE-with-logits 的一致性。
float64 下完整与分块的损失差、梯度最大差本次均为 0。
这验证的是表达式等价，**没有测分布式吞吐或训练峰值显存**；本练习保留所有分块的 autograd 图，不能据此声称省显存。

## 4.7 怎样做一个可验证的选择

把选择过程写成实验条件，而不是“某家族最好”：

- 已有 VLM 的复现：先固定其视觉 checkpoint、processor、特征层和连接器，建立正确基线。
- 图文检索：检查是否有配套文本塔、投影与打分参数，再在目标域测检索指标。
- 空间细节相关任务：评测实际使用的 patch 特征；整图 zero-shot 分数不足以回答这个问题。
- 替换视觉塔：同时记录分辨率、patch size、序列长度、特征宽度与训练预算，训练连接器后再比较下游任务。

这是本书的工程实验建议。只固定模型名而改变了分辨率和训练配方，通常不能判断差异来自哪里。
下一章会把 resize、crop、归一化与输入信息量单独拆开。

## 4.8 思考题

1. SigLIP 去掉 softmax 分母，是否意味着没有负样本、没有分布式通信？
2. 两个向量的维度都为 768，能否直接认为 DINOv2 图像向量与某个文本向量可比较？
3. 为什么对所有视觉塔统一执行 `tokens[:,1:]` 会出错？带 registers 时还要检查什么？
4. 用 N×N logits 时，默认 mean 的 BCE 与原始 SigLIP 的尺度差多少？分块实验验证了什么？
5. EVA 和 EVA-CLIP 是否代表同一种训练目标？本章能否据此宣布哪种塔最好？

> 📖 **参考答案**（想清楚再看）：[Q1](../../qa/04-encoder-families-qa.md#q1) · [Q2](../../qa/04-encoder-families-qa.md#q2) · [Q3](../../qa/04-encoder-families-qa.md#q3) · [Q4](../../qa/04-encoder-families-qa.md#q4) · [Q5](../../qa/04-encoder-families-qa.md#q5)

## 4.9 一手资料与版本

查阅日期均为 **2026-10-12**。本章说明列出的经典版本，具体 checkpoint 的额外训练与接口仍需核对模型卡。

1. [CLIP 论文](https://arxiv.org/abs/2103.00020) 与 [作者视觉塔实现](https://github.com/openai/CLIP/blob/main/clip/model.py)：双塔、整图表示与 CLS。
2. [SigLIP 原论文](https://arxiv.org/abs/2303.15343)：逐 pair sigmoid 目标、scale/bias 与归一化。
3. [Google 作者训练实现](https://github.com/google-research/big_vision/blob/main/big_vision/trainers/proj/image_text/siglip.py)：核对 `log_sigmoid`、对角线符号和 sum/mean 的顺序。
4. [DINOv2 论文 v2](https://arxiv.org/html/2304.07193v2)：图像级和 patch 级目标、EMA 与特征学习。
5. [DINOv2 作者模型实现](https://github.com/facebookresearch/dinov2/blob/main/dinov2/models/vision_transformer.py) 与 [训练实现](https://github.com/facebookresearch/dinov2/blob/main/dinov2/train/ssl_meta_arch.py)：核对 CLS/patch/registers 切分与教师/学生流程。
6. [EVA 论文](https://arxiv.org/abs/2211.07636) 与 [作者 EVA-01 说明](https://github.com/baaivision/EVA/blob/master/EVA-01/README.md)：遮挡 CLIP 视觉特征预测。
7. [EVA-CLIP 论文](https://arxiv.org/abs/2303.15389) 与 [作者说明](https://github.com/baaivision/EVA/blob/master/EVA-CLIP/README.md)：图文对比训练路线与特征接口。
8. Transformers **v4.55.2** 的 [SigLIP 源码](https://github.com/huggingface/transformers/blob/v4.55.2/src/transformers/models/siglip/modeling_siglip.py) 与 [DINOv2 源码](https://github.com/huggingface/transformers/blob/v4.55.2/src/transformers/models/dinov2/modeling_dinov2.py)：与作者源码、此次 shape 实验交叉核对。

## 4.10 附录：练习代码与真实输出

在本书目录运行 `python scripts/run_exercises.py 04`。依赖 torch 与 transformers，无需下载权重；
有 CUDA 就在 GPU 上跑，否则可在 CPU 验证机制。下面记录的是 RTX 5090 的 CUDA 运行输出。

<!-- CODE:exercises/01-vision-basics/04_encoder_families.py START -->
```python
#!/usr/bin/env python
"""第 4 章：损失耦合、SigLIP 分块等价性、三类视觉塔输出形状。

无需下载权重。损失用人工 logits；视觉塔用显式小配置随机初始化。
验证公式和接口，不测预训练模型能力，不复现完整训练流程。
"""

import torch
import torch.nn.functional as F
import transformers
from transformers import (
    CLIPVisionConfig, CLIPVisionModel,
    SiglipVisionConfig, SiglipVisionModel,
    Dinov2Config, Dinov2Model,
)

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def clip_loss(logits):
    labels = torch.arange(logits.shape[0], device=logits.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


def sigmoid_loss(logits):
    labels = torch.eye(logits.shape[0], device=logits.device, dtype=logits.dtype)
    signs = labels * 2 - 1
    # 原始 SigLIP：对所有 pairs 求和，再除以图文对数 N，而非 N*N。
    return F.softplus(-signs * logits).sum() / logits.shape[0]


def loss_coupling():
    print("A) 只改负 pair logit[0,1]，观察正 pair logit[0,0] 的梯度")
    for negative in [-1.0, 3.0]:
        for name, loss_fn in [("CLIP", clip_loss), ("SigLIP", sigmoid_loss)]:
            logits = torch.tensor([[2.0, negative], [-1.0, 2.0]],
                                  device=DEVICE, dtype=torch.float64, requires_grad=True)
            loss = loss_fn(logits)
            grad, = torch.autograd.grad(loss, logits)
            print(f"negative={negative:4.1f} {name:6} loss={loss.item():.6f} "
                  f"grad_positive={grad[0, 0].item():.6f}")
            if name == "SigLIP":
                expected = (torch.sigmoid(logits.detach()[0, 0]) - 1) / 2
                torch.testing.assert_close(grad[0, 0], expected)


def chunk_equivalence():
    print("\nB) SigLIP 按列分块，与完整矩阵和 BCEWithLogits 对照")
    logits = torch.randn(4, 4, device=DEVICE, dtype=torch.float64, requires_grad=True)
    labels = torch.eye(4, device=DEVICE, dtype=torch.float64)
    full = sigmoid_loss(logits)
    independent = F.binary_cross_entropy_with_logits(logits, labels, reduction="sum") / 4
    chunked = sum(F.softplus(-(2 * labels[:, j:j+2] - 1) * logits[:, j:j+2]).sum()
                  for j in range(0, 4, 2)) / 4
    full_grad, = torch.autograd.grad(full, logits, retain_graph=True)
    chunk_grad, = torch.autograd.grad(chunked, logits)
    torch.testing.assert_close(full, independent, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(full, chunked, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(full_grad, chunk_grad, rtol=1e-12, atol=1e-12)
    print(f"full_loss={full.item():.8f} chunked_loss={chunked.item():.8f}")
    print(f"loss_diff={abs(full.item()-chunked.item()):.3e} "
          f"gradient_max_diff={(full_grad-chunk_grad).abs().max().item():.3e}")
    print("只是验证加法可分块；保留全部 autograd 图的写法不保证训练峰值显存下降。")


def output_shapes():
    print("\nC) 随机初始化的小视觉塔：image=32×32, patch=8, hidden=64, layers=2")
    shared = dict(image_size=32, patch_size=8, hidden_size=64,
                  num_hidden_layers=2, num_attention_heads=4)
    models = [
        ("CLIP", CLIPVisionModel(CLIPVisionConfig(**shared, intermediate_size=128)), 17),
        ("SigLIP", SiglipVisionModel(SiglipVisionConfig(**shared, intermediate_size=128)), 16),
        ("DINOv2", Dinov2Model(Dinov2Config(**shared, mlp_ratio=2)), 17),
    ]
    pixels = torch.randn(1, 3, 32, 32, device=DEVICE)
    for name, model, count in models:
        model = model.to(DEVICE).eval()
        with torch.inference_mode():
            out = model(pixels, output_hidden_states=True)
        assert tuple(out.last_hidden_state.shape) == (1, count, 64)
        assert tuple(out.pooler_output.shape) == (1, 64)
        assert len(out.hidden_states) == 3
        assert torch.isfinite(out.last_hidden_state).all()
        patches = out.last_hidden_state if name == "SigLIP" else out.last_hidden_state[:, 1:]
        assert tuple(patches.shape) == (1, 16, 64)
        print(f"{name:6} sequence={tuple(out.last_hidden_state.shape)} "
              f"pooled={tuple(out.pooler_output.shape)} patches={tuple(patches.shape)}")
    print("形状检查全部通过；随机权重没有图文对齐或视觉识别能力，EVA 未做前向实验。")


def main():
    torch.manual_seed(4)
    print(f"device={DEVICE}, torch={torch.__version__}, transformers={transformers.__version__}")
    loss_coupling()
    chunk_equivalence()
    output_shapes()


if __name__ == "__main__":
    main()
```
<!-- CODE:exercises/01-vision-basics/04_encoder_families.py END -->

<!-- OUTPUT:exercises/01-vision-basics/outputs/04_encoder_families.txt START -->
```text
device=cuda:0, torch=2.8.0a0+5228986c39.nv25.05, transformers=4.55.2
A) 只改负 pair logit[0,1]，观察正 pair logit[0,0] 的梯度
negative=-1.0 CLIP   loss=0.048587 grad_positive=-0.023713
negative=-1.0 SigLIP loss=0.440190 grad_positive=-0.059601
negative= 3.0 CLIP   loss=0.680925 grad_positive=-0.194621
negative= 3.0 SigLIP loss=1.807853 grad_positive=-0.059601

B) SigLIP 按列分块，与完整矩阵和 BCEWithLogits 对照
full_loss=3.06628422 chunked_loss=3.06628422
loss_diff=0.000e+00 gradient_max_diff=0.000e+00
只是验证加法可分块；保留全部 autograd 图的写法不保证训练峰值显存下降。

C) 随机初始化的小视觉塔：image=32×32, patch=8, hidden=64, layers=2
CLIP   sequence=(1, 17, 64) pooled=(1, 64) patches=(1, 16, 64)
SigLIP sequence=(1, 16, 64) pooled=(1, 64) patches=(1, 16, 64)
DINOv2 sequence=(1, 17, 64) pooled=(1, 64) patches=(1, 16, 64)
形状检查全部通过；随机权重没有图文对齐或视觉识别能力，EVA 未做前向实验。
```
<!-- OUTPUT:exercises/01-vision-basics/outputs/04_encoder_families.txt END -->

[^connector]: [连接器（Connector / Projector）](../../glossary.md#connector)。
[^siglip]: [SigLIP](../../glossary.md#siglip)。
[^dinov2]: [DINOv2](../../glossary.md#dinov2)。
[^registers]: [Register tokens（寄存 token）](../../glossary.md#register-tokens)。
[^eva]: [EVA / EVA-CLIP](../../glossary.md#eva)。
