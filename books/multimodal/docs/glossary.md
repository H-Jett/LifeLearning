# 术语表

<a id="time-aligned-position"></a>
**时间对齐位置编码**：用共同物理时间表示不同采样率模态的位置关系；具体空间/时间坐标分配依模型实现而定（第36章）。

> 按主题分组。每个词条给出**全称 + 一句话解释 + 出现章节**。
> 章节里术语首次出现处有脚注，脚注会跳到这里。

## 视觉表征基础

<a id="evaluation-protocol"></a>
**评测协议（Evaluation protocol）** — 固定数据/split、输入处理、prompt/生成、答案抽取、评分与失败分母的约定；同名任务在不同协议下的分数不必可比较。→ 第16章

<a id="visual-hallucination"></a>
**视觉幻觉（Visual hallucination）** — 将当前视觉证据不支持的对象、数量、属性或关系作为事实输出；需要区分错误、观察缺失与不确定，并与任务指标共同评测。→ 第15章

<a id="dpo"></a>
**DPO（Direct Preference Optimization）** — 使用chosen/rejected相对固定reference的log概率比差优化偏好；多模态条件/回答mask需一致，相对margin不保证chosen绝对概率或视觉正确率上升。→ 第15章

<a id="instruction-contract"></a>
**指令监督契约（Instruction supervision contract）** — 规定问题/答案、可见证据、坐标/格式及模板中哪些token计入目标；JSON或mask可返回不代表语义和边界正确。→ 第14章

<a id="data-provenance"></a>
**数据来源与组（Provenance / source group）** — 记录原始图像/文档/视频来源、派生视图和文本生成历史；group split防止关联样本跨训练/验收，但不等于已完成语义去重。→ 第13章

<a id="freezing-policy"></a>
**冻结策略（Freezing policy）** — 指定阶段中哪些参数记录梯度并被optimizer更新；还需独立规定模块train/eval、已有grad、buffer及optimizer state。→ 第12章

<a id="token-reduction"></a>
**Token reduction（token数量压缩）** — 通过prune、merge、pool或query减少某阶段序列长度。需说明压缩位置、选择成本与信息损失；token减少不自动等于服务提速或质量不变。→ 第11章

<a id="pixel-unshuffle"></a>
**Pixel unshuffle（空间到通道重排）** — 将局部空间元素重排到通道维，减少空间位置数并增加通道；重排本身区别于平均池化，后续映射可能另有压缩。→ 第10章

<a id="m-rope"></a>
**M-RoPE（Multimodal Rotary Position Embedding）** — 为语言侧不同rotary通道段使用时间/高度/宽度坐标；文本三轴相同，视觉按网格/时间生成。位置跨度与实际token数量不同。→ 第9章

<a id="dynamic-resolution"></a>
**动态分辨率（Dynamic resolution）** — 视觉输入可随尺寸/预算产生不同网格或视图数量；需区分整图动态网格、tiling和packing，逐阶段计算patch与最终特征数。→ 第8章

<a id="image-placeholder"></a>
**图像占位符（Image placeholder）** — 文本序列中标识图像输入的位置；processor可能将界面的一次图像标记展开为多个模型位置，再用视觉向量替换其embedding。展开数量和顺序必须匹配特征接口。→ 第7章

<a id="preprocessing"></a>
**视觉预处理（Preprocessing）** — 将原图按模型契约转为像素张量，包含颜色/通道、resize/crop、rescale与固定归一化。相同shape不保证相同视野或数值。→ 第5章

<a id="patchify"></a>
**Patchify（图像分块）** — 把图像切成固定大小（如 16×16 像素）的不重叠小块，每块作为一个 token。
是"图像的 tokenizer"。→ 第 1 章

<a id="patch-embedding"></a>
**Patch Embedding（分块嵌入）** — 把每个 patch 展平后线性投影到模型隐藏维度的那一层。
实现上等价于 `nn.Conv2d(3, d_model, kernel_size=P, stride=P)`。→ 第 1 章

<a id="vision-token"></a>
**视觉 token（Vision Token）** — 图像经视觉编码器和连接器后，送进 LLM 的那些向量。
与文本 token 同形状、同待遇（一样占 KV cache、一样过注意力），但数量由**分辨率**决定。→ 第 1 章

<a id="vit"></a>
**ViT (Vision Transformer)** — 把 Transformer 直接作用在 patch 序列上的视觉模型
（Dosovitskiy et al., 2020）。内部是**双向注意力**，没有因果掩码。→ 第 1、2 章

<a id="cls-token"></a>
**CLS token（分类 token）** — 拼在 patch 序列最前面的一个**可学习向量**，不来自任何像素；
跑完 encoder 后取它的输出当整图表示。本质是"可学习 query 的加权池化"。
注意 **VLM 通常不用它**（要的是全部 patch token）。→ 第 2 章

<a id="pos-embed"></a>
**位置编码（Position Embedding）** — 给每个 token 注入"我在哪"的向量。ViT 用的是**一维可学习表**
（`[1+N, d]`），**按数量**定义，所以换输入分辨率必须插值、且会让特征漂移。
可外推的替代方案见 2D RoPE / M-RoPE。→ 第 2、8、9 章

<a id="attn-distance"></a>
**平均注意力距离（Mean Attention Distance）** — 用注意力权重加权 query 到各 key 的空间距离，
衡量某个头"看得多远"。实测规律是**越深，局部的头越少**（而不是"底层一定局部"）；
跨模型比较前要按网格尺度归一化。→ 第 2 章

<a id="attn-pooling"></a>
**注意力池化（Attention Pooling）** — 用一个可学习 query 对所有 patch token 做一次
cross-attention 得到整图表示（SigLIP、CoCa 用），可看作把 CLS 的思路独立出来。→ 第 2、4 章

<a id="token-merge"></a>
**Token Merge（token 合并）** — 把相邻的若干视觉 token 合并成一个，直接减少送入 LLM 的 token 数。
如 Qwen2-VL 系列的 2×2 merge，token 数降到 1/4。→ 第 1、8、11 章

<a id="smart-resize"></a>
**smart_resize** — Qwen-VL 系列 processor 的预处理策略：保持长宽比，把宽高对齐到
`patch_size × merge_size`（28）的倍数，并把总像素数约束在 `[min_pixels, max_pixels]` 内。→ 第 1、8 章

## 图文对齐

<a id="modality-collapse"></a>
**模态坍塌（Modality collapse）** — 在本应依赖多模态的任务中，模型对某些模态利用不足的现象。需用任务相关干预、接口与梯度证据诊断，低训练loss本身不足以排除。→ 第21章

<a id="clip"></a>
**CLIP (Contrastive Language-Image Pre-training)** — 用对比学习把图像与文本对齐到同一空间的**双塔**模型
（Radford et al., 2021）。两塔独立编码，只在最后算点积，因此可离线建索引、但**没有跨模态细粒度交互**。→ 第 3 章

<a id="infonce"></a>
**InfoNCE** — 对比学习损失：把"找出配对样本"变成 batch 内的 N 选 1 分类，
batch内其它非配对样本提供候选负样本：全局N对图文时每anchor通常有N−1个，而非N个；false negatives仍需处理。CLIP用图→文和文→图目标平均。→ 第3章

<a id="temperature"></a>
**温度系数 τ（logit_scale）** — 相似度除以 τ 后再 softmax，控制分布锐度：
τ 越小越尖锐、越放大对难负样本的惩罚。CLIP 把它做成可学习参数，收敛到 **τ≈0.01**（scale=100），
导致 zero-shot 概率**严重饱和且未经校准**——不能当置信度用。→ 第 3 章

<a id="zero-shot"></a>
**zero-shot 分类** — 把类别名写成句子编码成文本向量，看图像向量与谁最近；类别集合可现场更换。
效果依赖 prompt 写法（把输入拉回训练分布），官方用 80 模板集成。→ 第 3 章

<a id="bag-of-words"></a>
**词袋式对齐（Bag-of-Words Behavior）** — 对比模型只优化整句 ↔ 整图的相似度，
对词序、数量、属性绑定不敏感的现象（Winoground、ARO 等基准量化了这一点）。
这是部分受测模型的经验现象，不是结构无法表达关系的定理；训练数据与监督可改变表现，接LLM也需独立验收。→ 第3、15章

<a id="penultimate-layer"></a>
**倒数第二层特征（Penultimate Layer）** — LLaVA 系 VLM 取视觉塔**倒数第二层**的 patch token
（而非最后一层或投影后的 pooled 向量）：最后一层为对比目标特化、局部细节被压缩。
实测两层 patch token 平均 cosine 仅 0.62。属工程经验，非定理。→ 第 3、6 章

## 模型与架构

<a id="audio-codec"></a>
**神经音频codec** — 将波形编码为可解码表示的模型；离散方案可能每帧有多个codebook。采样率、帧布局、词表、流状态与decoder需匹配，不能与log-mel或文本token混同。→ 第35章

<a id="stft"></a>
**STFT（Short-Time Fourier Transform，短时傅里叶变换）** — 对波形局部滑窗作频谱，window/hop/center与采样率共同定义时间和频率解释；log-mel还需滤波及模型特定后处理。→ 第34章

<a id="video-vae"></a>
**时空自动编码器（Video VAE等）** — 将视频压缩为带时间维的latent并解码；时间压缩、首帧、因果性、边界和分块状态按实际实现核对，压缩率不证明无损重构。→ 第32章

<a id="cfg"></a>
**CFG（Classifier-Free Guidance）** — 组合条件与基准预测来改变采样场；系数约定、空条件/negative条件以及是否使用guidance embedding需明确。更强引导不保证更好质量或更多样性。→ 第31章

<a id="dit"></a>
**DiT（Diffusion Transformer）** — 原始工作在latent patches上采用Transformer作为生成预测器骨干；骨干本身不决定全部训练路径、条件和采样器。→ 第30章

<a id="adaln"></a>
**adaLN（Adaptive Layer Normalization）** — 用条件预测归一化后hidden的shift/scale；adaLN-zero还含初始为零的残差门控等设置。梯度启动需按完整输出图判断。→ 第30章

<a id="flow-matching"></a>
**Flow Matching** — 按定义的概率路径回归速度场，以ODE等生成采样；路径、端点耦合、时间方向和求解器需明确。它不是简单将epsilon重命名为velocity。→ 第29章

<a id="nfe"></a>
**NFE（Number of Function Evaluations）** — 生成过程中场/网络的评估次数。需注明多路条件、高阶求解与额外网络口径；相同NFE不保证相同计算量。→ 第29章

<a id="diffusion"></a>
**Diffusion（扩散模型）** — 通过带噪数据学习反向去噪或相关生成过程，从噪声迭代构造样本。每轮联合更新多个位置不意味着位置独立。→ 第27–29章

<a id="latent-diffusion"></a>
**Latent diffusion（潜空间扩散）** — 在自动编码器的压缩表示中学习和采样生成过程，再解码到像素；表示空间和生成范式需分别说明。→ 第27、30章

<a id="lora"></a>
**LoRA（Low-Rank Adaptation）** — 冻结原矩阵W，学习低秩更新`alpha/r × BA`。注入层、rank、缩放、其他可训练模块需明确；只训练输出头adapter不等于给所有attention层加LoRA。→ 项目3

<a id="siglip"></a>
**SigLIP（Sigmoid Loss for Language-Image Pre-training）** — 本书此处指 2023 年原始方法：
用逐图文 pair 的 sigmoid 损失训练双塔，正负 pair 项求和后按图文对数归一化。
去掉 softmax 分母不意味着没有负样本或通信。→ 第 4 章

<a id="dinov2"></a>
**DINOv2** — 用图像级 DINO 与 patch 级 iBOT 等目标训练的教师/学生视觉表征方法。
教师经 EMA 更新；基础视觉骨干没有配套文本塔对齐。→ 第 4 章

<a id="register-tokens"></a>
**Register tokens（寄存 token）** — 部分视觉 Transformer 中额外加入的可学习 token，
不对应图像空间 patch。提取 patch 网格时必须核对并排除这类特殊 token。→ 第 4 章

<a id="eva"></a>
**EVA / EVA-CLIP** — EVA 原始路线用可见 patches 预测被遮挡的 CLIP 视觉特征；
EVA-CLIP 是相关的图文对比训练系列。具体模型的训练阶段与输出接口需要按 checkpoint 核对。→ 第 4 章

<a id="vlm"></a>
**VLM (Vision-Language Model，视觉语言模型)** — 能同时接受图像与文本输入的模型。
典型结构是"视觉编码器 + 连接器 + LLM"。→ 全书

<a id="q-former"></a>
**Q-Former（Querying Transformer）** — BLIP-2连接器，使用learned queries与视觉特征交互并输出固定数目向量；其训练还包含query/text mask与多种目标，不等同于平均池化。→ 第6章

<a id="cross-attention"></a>
**Cross-attention（交叉注意力）** — query与K/V来自不同序列的attention。例如文本hidden读取视觉memory，输出位置由query序列决定。→ 第6章

<a id="connector"></a>
**连接器（Connector / Projector）** — 把视觉编码器的输出映射成 LLM 能吃的 token 的模块。
三条主流路线：线性/MLP、Q-Former、cross-attention。→ 第 6 章

## 推理与工程

<a id="ptq"></a>
**PTQ（Post-Training Quantization）** — 训练完成后对权重/激活等做量化；校准、格式、保留模块、kernel与验证任务决定实际效果。低bit存储不自动等于低bit计算。→ 第26章

<a id="prefix-caching"></a>
**Prefix caching（前缀缓存）** — 复用已计算合法前缀的模型状态，跳过对应prefill。多模态身份、位置、模型/adapter及完整前文需匹配；不能仅按图像占位token命中。→ 第24章

<a id="ttft"></a>
**TTFT（Time To First Token）** — 从明确的请求起点到首个答案token可见的延迟，需说明是否包含网络、排队、取图、解码和视觉编码。模型prefill时间只是其中一部分。→ 第23章

<a id="mfu"></a>
**MFU（Model FLOPs Utilization）** — 按约定的模型必需前向与反向算量除训练时间和系统理论峰值；重算不直接作为新增有用模型工作。多模态需分别记视觉、连接器和语言部分，注明shape、冻结和峰值口径。→ 第22章

<a id="webdataset"></a>
**WebDataset** — 以tar shard保存与顺序读取样本的数据格式/工具生态，常用相同stem配对多个模态成员。分片、采样、解码和重复统计仍需明确。→ 第20章

<a id="sequence-parallelism"></a>
**Sequence parallelism（SP）** — 本书采用Megatron 2022论文语义：与TP配合，将部分逐token模块的激活沿序列分配。名称在其他实现中可能含义不同。→ 第19章

<a id="context-parallelism"></a>
**Context parallelism（CP）** — 将完整上下文的输入和激活沿序列分配，attention通过通信保留完整合法读取范围；位置与样本边界仍需正确。→ 第19章

<a id="bucketing"></a>
**Bucketing（分桶组批）** — 将长度或成本相近的样本组为batch，减少padding或负载差异；需要同时保留随机性与覆盖率。→ 第18章

<a id="sequence-packing"></a>
**Sequence packing（序列打包）** — 把多个逻辑样本放到一个物理序列，并保留边界、位置、模态映射和损失契约。减少padding是否变成加速取决于kernel与调度。→ 第18章

<a id="activation-memory"></a>
**激活内存（Activation memory）** — 前向中间结果及为反向保存的张量所占内存。依赖序列长度、后端与checkpoint策略，不能仅用参数量推出；它只是训练峰值的一部分。→ 第17章

<a id="kv-cache"></a>
**KV Cache（键值缓存）** — 缓存历史 token 的 Key/Value，避免解码时重复计算。
显存占用 = `2 × 层数 × KV头数 × head_dim × 序列长 × batch × 每元素字节`。
视觉 token 一样要占。→ 第 1、23 章；完整推导见姊妹篇《算法工程师的 Infra 入门》第 2 章

<a id="prefill"></a>
**Prefill（预填充）** — 推理的第一阶段：把整个输入序列一次性前向、填好 KV cache。
VLM 里视觉 token 让这一阶段显著变重。→ 第 1、23 章
