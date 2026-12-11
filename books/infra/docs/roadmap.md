# 学习路线图 (Roadmap)

> **总目标**：从算法工程师视角，吃透 LLM 的推理与训练 infra，最终能**优化框架提速**、
> **优化算子 (kernel)**，并能**分析大模型训练的效率与稳定性**（明确MFU口径、定位规模化瓶颈）。
>
> 分七部分，由浅入深、前后依赖。这是一份**活的大纲**：随学习进度和兴趣随时调整。
> 状态标记：✅ 已完成 · 🔜 进行中 · ⬜ 待学。

✅表示该章正文、参考答案、练习与实际输出已补齐，实验范围以章节声明为准。
教学综合项目已实现其列出的基础验收；生产模型、多机规模与组合优化需另外执行质量和性能回归。

---

## 第一部分 · 推理与服务

**目标**：理解推理系统怎么跑、瓶颈在哪、业界怎么把它做快。这是全书的地基。

| 章 | 主题 | 一句话学到什么 | 状态 |
|----|------|----------------|------|
| 1 | Prefill 与 Decode | 推理两阶段的不对称，memory-bound 的本质 | ✅ |
| — | 补充 A：GPU 存储层级与 HBM | "从显存搬权重"的硬件背景 | ✅ |
| — | 补充 B：CUDA 异步/同步与基准测试 | 怎么在 GPU 上准确计时 | ✅ |
| 2 | KV Cache：原理与显存计算 | 缓存了什么、显存怎么一字节字节算 | ✅ |
| 3 | Batching：static → continuous batching | 吞吐第一杠杆，GPU 怎么喂饱 | ✅ |
| 4 | PagedAttention 与显存管理 | 像操作系统分页一样管 KV cache | ✅ |
| 5 | 前缀复用 (Prefix Caching / RadixAttention) | 共享前缀怎么省算力和显存 | ✅ |
| 6 | 量化 (INT8/INT4/FP8, GPTQ/AWQ, KV 量化) | 减少要搬的字节 → 提速省显存 | ✅ |
| 7 | 投机解码 (Speculative / Medusa / EAGLE) | 用小模型/多头猜 token，绕开串行瓶颈 | ✅ |
| 8 | 服务指标与压测 (TTFT/TPOT/吞吐/goodput/SLO) | 怎么量化"快"、怎么压测 | ✅ |
| 9 | 推理引擎全景 (vLLM / SGLang / TensorRT-LLM) | 主流引擎架构对比 | ✅ |

> **学完能**：看懂并配置一个高性能推理服务，知道每个旋钮为什么有效。

---

## 第二部分 · GPU 架构与算子优化 ★核心目标

**目标**：深入 GPU，学会读、写、优化一个算子 (kernel)——含大量"手撕 kernel"实战。这是"如何优化算子"的正题。

| 章 | 主题 | 一句话学到什么 | 状态 |
|----|------|----------------|------|
| 10 | GPU 架构深入 | SM / warp / Tensor Core / roofline / Brent's Theorem | ✅ |
| 11 | CUDA 编程模型 | grid/block/thread、shared memory、访存合并 | ✅ |
| 12 | 性能分析 | Nsight Systems/Compute、用 roofline 定位瓶颈 | ✅ |
| 13 | [算子优化基本功](chapters/02-gpu-kernels/13-kernel-basics.md) | bank conflict + padding/swizzling、occupancy、向量化读取、register spill、warp divergence | ✅ |
| 14 | [手撕经典 kernel ①](chapters/02-gpu-kernels/14-row-kernels.md) | reduction / softmax / layernorm / elementwise；边界与精度验证 | ✅ |
| 15 | [手撕经典 kernel ②](chapters/02-gpu-kernels/15-matrix-scan.md) | sgemm（tiling/split-K）、transpose、scan / stream compaction、top-k（bitonic） | ✅ |
| 16 | [Triton 实战](chapters/02-gpu-kernels/16-triton-practice.md) | 手写 residual + RMSNorm 前向融合，处理 stride 与调优 | ✅ |
| 17 | [FlashAttention 拆解](chapters/02-gpu-kernels/17-flash-attention.md) | IO-aware、online softmax、tiling；三个论文版本；手撕简版前向 | ✅ |
| 18 | [低精度算子](chapters/02-gpu-kernels/18-low-precision.md) | INT8/FP8 输入 GEMM、scale、误差与实际 MMA 路径 | ✅ |
| 19 | [NVIDIA 现代 kernel 栈](chapters/02-gpu-kernels/19-modern-kernel-stack.md) | TMA、CUTLASS、CuTe DSL、warp specialization；布局与协议模型 | ✅ |

> **学完能**：读懂并手写/优化一个 CUDA/Triton 算子（reduction/gemm/scan/topk…），会用 profiler 定位瓶颈。

---

## 第三部分 · 框架与编译优化 ★核心目标

**目标**：搞清楚框架层面怎么把模型跑快。这是"如何优化框架去提速"的正题。

| 章 | 主题 | 一句话学到什么 | 状态 |
|----|------|----------------|------|
| 20 | [计算图与图捕获](chapters/03-framework/20-cuda-graph.md) | eager vs graph、CUDA Graph 发射开销与地址约束 | ✅ |
| 21 | [编译栈](chapters/03-framework/21-compilation.md) | torch.compile / TorchInductor 原理，XLA/TVM 概览 | ✅ |
| 22 | [内存管理](chapters/03-framework/22-memory-management.md) | caching allocator、碎片、显存复用与生命周期 | ✅ |
| 23 | [调度与重叠](chapters/03-framework/23-overlap.md) | H2D、计算、多流依赖与双缓冲 | ✅ |
| 24 | [推理框架内部](chapters/03-framework/24-engine-internals.md) | 固定版本 vLLM/SGLang 源码与引用/COW 模型 | ✅ |
| 25 | [端到端调优实战](chapters/03-framework/25-tuning-loop.md) | 小模型前向 profile → 验证 → 编译 → 复测 | ✅ |

> **学完能**：用 torch.compile / CUDA Graph / allocator 调优真实模型，并能读框架源码。

---

## 第四部分 · 分布式训练：并行与通信

**目标**：把训练扩展到多卡多机，掌握各种并行策略与它们背后的通信。

| 章 | 主题 | 一句话学到什么 | 状态 |
|----|------|----------------|------|
| 26 | [数据并行 (DP / DDP)](chapters/04-distributed/26-ddp.md) | 梯度同步、bucketing、真实 CPU/Gloo 全局目标验证 | ✅ |
| 27 | [ZeRO 与 FSDP](chapters/04-distributed/27-zero-fsdp.md) | 状态分片、Adam 等价与预算边界 | ✅ |
| 28 | [张量并行 (TP)](chapters/04-distributed/28-tensor-parallel.md) | 配对矩阵切分、部分和、bias 与梯度验证 | ✅ |
| 29 | [流水线并行 (PP)](chapters/04-distributed/29-pipeline.md) | 两进程激活/梯度传递、micro-batch 与 bubble | ✅ |
| 30 | [序列 / 上下文 / 3D 并行](chapters/04-distributed/30-sequence-context.md) | 跨分片归一化、逻辑组与 batch 责任 | ✅ |
| 31 | [专家并行 (MoE)](chapters/04-distributed/31-moe.md) | 路由、容量、dispatch/combine 与梯度 | ✅ |
| 32 | [NCCL 与集合通信](chapters/04-distributed/32-collectives.md) | 双 GPU 原语、AllReduce 实测与带宽口径 | ✅ |
| 33 | [网络拓扑与通信调优](chapters/04-distributed/33-topology.md) | 真机 PCIe/P2P 查询、rail 调参、NVSHMEM/PGAS 导读 | ✅ |

> **学完能**：为一个大模型设计并行策略，判断瓶颈在通信还是计算，并会调通信。

---

## 第五部分 · 大模型训练工程与规模化 ★训练重点

**目标**：解决真正训大模型时天天要命的工程问题——显存、数据、容错、稳定性、效率、框架、集群。

| 章 | 主题 | 一句话学到什么 | 状态 |
|----|------|----------------|------|
| 34 | [训练显存预算与 offload](chapters/05-training/34-training-memory.md) | 状态预算、重计算与 CPU 保存张量真机对照 | ✅ |
| 35 | [混合精度与 FP8 训练](chapters/05-training/35-mixed-precision.md) | AMP/scaler 与实际 TE FP8 前后向误差 | ✅ |
| 36 | [数据管线与 IO](chapters/05-training/36-data-pipeline.md) | sampler 尾部策略、packing 边界和有效目标 | ✅ |
| 37 | [分布式 checkpoint 与容错](chapters/05-training/37-checkpoint.md) | 真实状态恢复、DCP分片与弹性边界 | ✅ |
| 38 | [训练效率与扩展性](chapters/05-training/38-efficiency.md) | 完整步吞吐、FLOPs口径与扩展模型 | ✅ |
| 39 | [训练稳定性与调试](chapters/05-training/39-stability.md) | 裁剪、非有限值拦截与同配置复现 | ✅ |
| 40 | [训练框架内部](chapters/05-training/40-frameworks.md) | 固定源码责任与实际Megatron TP层对照 | ✅ |
| 41 | [集群、启动与可观测](chapters/05-training/41-cluster-observability.md) | 真实torchrun、晚到注入及集群/监控导读 | ✅ |

> **学完能**：把一次大规模训练跑稳、跑快、跑省——OOM 会救、挂了能续、慢了能定位、MFU 能拉满。

---

## 第六部分 · 综合实战 (Capstone)

**目标**：把前五部分串起来，完成端到端的"定位瓶颈 → 落地提速"。

| 章 | 主题 | 状态 |
|----|------|------|
| 42 | [本地推理服务综合项目](chapters/06-capstone/42-local-serving.md)（INT8存储 + 分页KV + 连续入槽 + CUDA Graph） | ✅ |
| 43 | [端到端训练综合项目](chapters/06-capstone/43-training-project.md)（正确性 + attention/编译实测 + checkpoint；并行/FP8扩展） | ✅ |
| 44 | [自定义融合算子集成](chapters/06-capstone/44-fused-training.md)（Triton前后向、梯度与完整step） | ✅ |

> **学完能**：独立完成一次从瓶颈定位到落地提速的端到端优化（推理侧 + 训练侧）。

---

## 第七部分 · 拓展与面试

**目标**：补齐 AI infra 工程师的"周边"广度与面试硬功——独立成章，作为主线之外的拓展。

| 章 | 主题 | 一句话学到什么 | 状态 |
|----|------|----------------|------|
| 45 | [C++与工程基础](chapters/07-extra/45-cpp-engineering.md) | const/virtual/RAII、编译与静态/动态链接、CMake目标导读 | ✅ |
| 46 | [OS与网络基础](chapters/07-extra/46-os-network.md) | 内存/IO边界、真实atomic发布、TCP帧与sendfile | ✅ |
| 47 | [ML与CV速览](chapters/07-extra/47-ml-cv.md) | 结构与成本导读、实际MLP梯度/卷积/patch对照 | ✅ |
| 48 | [AI infra面试专题](chapters/07-extra/48-interview.md) | 问答复盘、练习路线与实际strided masked softmax | ✅ |

> **学完能**：应对 AI infra 岗位面试的广度问答与手撕环节；理解 infra 依赖的底层 CS / C++ 概念。

---

## 建议顺序与依赖

```
第一部分(推理) ─► 第二部分(算子) ─► 第三部分(框架) ─┐
                                                    ├─► 第六部分(实战)
第四部分(并行) ─► 第五部分(训练工程) ───────────────┘
第七部分(拓展与面试)：随时穿插，或临面试前集中过
```

- **默认路线**：一 → 二 → 三 → 四 → 五 → 六；第七部分作为拓展随时穿插。
- **训练优先路线**（你是做训练的，可选）：一(1–2) → 四(并行) → 五(训练工程) → 二/三(算子/框架) → 六。
- 第二、三部分互为支撑，可交叉；第四、五部分是训练主线，建议连着学。

## 调整记录

- 2026-10-12：补齐第45–48章，48章正文及对应实验/答案全部完成。面试题改为基于实验的作者复习清单，不宣称招聘频率；带mask/stride题使用明确的空行约定。

- 2026-10-12：补齐第42–44章综合实战，分别运行本地HTTP缓存、attention/编译训练与可微Triton融合；保留compile未叠加提速与最终融合几乎同速的结果，进入拓展与面试。

- 2026-10-12：第42章落为自包含本地小attention服务，逐步验证真实KV/Graph/HTTP；不将其称为生产PagedAttention或LLM压测。综合训练章改为按证据验收的项目，不承诺未经测量的“大模型MFU拉满”。

- 2026-10-12：补齐第五部分第34–41章；实测重计算/offload、AMP/TE FP8、DCP、吞吐与Megatron TP，并验证packing、裁剪和torchrun，进入综合实战。

- 2026-10-12：补齐第四部分第 26–33 章；区分两进程训练验证、单进程数学模型、双 GPU NCCL 实测与只读拓扑查询，进入训练工程。

- 2026-10-12：补齐第三部分第 20–25 章，分别验证 Graph、编译、内存、多流与模型前向；框架源码使用固定 tag，进入分布式训练。

- 2026-10-12：补齐第二部分第 14–19 章；区分 GPU kernel 实验、量化/实际 MMA、CPU 协议模型及未复现的优化路线，进入框架与编译优化。

- 2026-10-12：完成第 13 章；区分地址模型、编译资源统计与 GPU 实测，下一章进入经典 kernel。

- 2026-07-16：初版（五部分）。
- 2026-07-16：面向大模型训练加厚——第四部分补 MoE 与通信调优；新增第五部分「训练工程与规模化」；实战加 MFU 章。
- 2026-07-21：依据一份 AI infra 面试大纲——第二部分加厚（手撕 kernel ①②、Nvidia 现代 kernel 栈 TMA/CUTLASS/CuTe、Brent's Theorem）；新增第七部分「拓展与面试」（C++/工程、OS/网络、ML/CV 速览、面试专题）。
