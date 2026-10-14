# 算法工程师的 Infra 入门

> 一本"边学边记"的书，从一名算法工程师的视角，系统补齐 infra 知识。
> 力求**正确**：书中的结论尽量在真机上跑出数据来验证，具体数字只当示例，讲的是规律。

## 怎么读这本书

- **正文**讲概念，配**真机实验**（代码在每章附录里，可直接复制运行）。
- **术语**首次出现处有脚注，全称与解释汇总在[术语表](glossary.md)。
- 按章节思考题复盘；附录包含源码与真实输出，部分章节另有背景补充。

“已补齐”指规划章节的正文、思考题、参考答案、练习源码与运行输出齐备。
每章说明实际运行的模型、设备和测量窗口；协议模型、随机小模型与真实服务测试分别解读。
第42–44章验收的是教学综合项目，生产模型部署、多机规模与质量/SLO仍需在目标环境重新验收。

## 全书大纲

完整课程见[**学习路线图**](roadmap.md)。总目标：从算法工程师视角吃透推理与训练 infra，
最终能**优化框架提速**、**优化算子 (kernel)**，并能**高效训练大模型**。分七部分：

| 部分 | 主题 | 你会获得 |
|------|------|----------|
| 一 | 推理与服务 | 看懂并配置高性能推理服务（✅ 已完成） |
| 二 | GPU 架构与算子优化 ★ | 手写/优化算子（reduction/gemm/scan…），用 profiler 定位瓶颈 |
| 三 | 框架与编译优化 ★ | 用 torch.compile / CUDA Graph 调优真实模型 |
| 四 | 分布式训练：并行与通信 | 设计并行策略（含 MoE），判断并调优通信瓶颈 |
| 五 | 大模型训练工程与规模化 ★ | 显存/数据/容错/稳定性/MFU/框架/集群全打通 |
| 六 | 综合实战 | 端到端"定位瓶颈 → 落地提速"（推理 + 训练） |
| 七 | 拓展与面试 | C++/OS/网络/ML-CV 速览 + AI infra 面试专题 |

★ = 核心目标（算子优化、框架提速、大模型训练工程）。

**全书章节进度**：

- ✅ 第 1 章 [推理的两个阶段：Prefill 与 Decode](chapters/01-inference/01-prefill-decode.md)
  （含[补充 A · HBM](chapters/01-inference/A1-gpu-storage-hbm.md)、[补充 B · CUDA 同步](chapters/01-inference/A2-cuda-async-sync-benchmark.md)）
- ✅ 第 2 章 [KV Cache：原理与显存计算](chapters/01-inference/02-kv-cache.md)
- ✅ 第 3 章 [Batching：static → continuous batching](chapters/01-inference/03-batching.md)
- ✅ 第 4 章 [PagedAttention 与显存管理](chapters/01-inference/04-paged-attention.md)
- ✅ 第 5 章 [前缀复用（Prefix Caching / RadixAttention）](chapters/01-inference/05-prefix-caching.md)
- ✅ 第 6 章 [量化：省显存与提速](chapters/01-inference/06-quantization.md)
- ✅ 第 7 章 [投机解码（Speculative Decoding）](chapters/01-inference/07-speculative-decoding.md)
- ✅ 第 8 章 [服务指标与压测（TTFT/TPOT/吞吐/goodput）](chapters/01-inference/08-serving-metrics.md)
- ✅ 第 9 章 [推理引擎全景（vLLM / SGLang / TensorRT-LLM）](chapters/01-inference/09-engines.md)

第一部分正文与[速查小结](chapters/01-inference/summary.md)已完成。第二部分进入GPU架构与算子优化：

- ✅ 第 10 章 [GPU 架构深入](chapters/02-gpu-kernels/10-gpu-arch.md)
- ✅ 第 11 章 [CUDA 编程模型](chapters/02-gpu-kernels/11-cuda-model.md)
- ✅ 第 12 章 [性能分析（Nsight / torch.profiler）](chapters/02-gpu-kernels/12-profiling.md)
- ✅ 第 13 章 [算子优化基本功：布局、资源与分支](chapters/02-gpu-kernels/13-kernel-basics.md)
- ✅ 第 14 章 [手撕经典 kernel ①（reduction / softmax / layernorm / elementwise）](chapters/02-gpu-kernels/14-row-kernels.md)
- ✅ 第 15 章 [手撕经典 kernel ②](chapters/02-gpu-kernels/15-matrix-scan.md)
- ✅ 第 16 章 [Triton 实战：Residual + RMSNorm 融合](chapters/02-gpu-kernels/16-triton-practice.md)
- ✅ 第 17 章 [FlashAttention 拆解](chapters/02-gpu-kernels/17-flash-attention.md)
- ✅ 第 18 章 [低精度算子：输入格式、缩放与实际 MMA](chapters/02-gpu-kernels/18-low-precision.md)
- ✅ 第 19 章 [NVIDIA 现代 kernel 栈](chapters/02-gpu-kernels/19-modern-kernel-stack.md)

第二部分正文已补齐。第三部分进一步讨论框架与编译。

- ✅ 第 20 章 [计算图与图捕获：CUDA Graph](chapters/03-framework/20-cuda-graph.md)
- ✅ 第 21 章 [编译栈：从 Python 到 GPU kernel](chapters/03-framework/21-compilation.md)
- ✅ 第 22 章 [内存管理](chapters/03-framework/22-memory-management.md)
- ✅ 第 23 章 [调度与重叠](chapters/03-framework/23-overlap.md)
- ✅ 第 24 章 [推理框架内部](chapters/03-framework/24-engine-internals.md)
- ✅ 第 25 章 [端到端调优实战](chapters/03-framework/25-tuning-loop.md)

第三部分正文已补齐。第四部分将计算扩展到并行与通信。

- ✅ 第 26 章 [数据并行与 DDP](chapters/04-distributed/26-ddp.md)
- ✅ 第 27 章 [ZeRO 与 FSDP](chapters/04-distributed/27-zero-fsdp.md)
- ✅ 第 28 章 [张量并行](chapters/04-distributed/28-tensor-parallel.md)
- ✅ 第 29 章 [流水线并行](chapters/04-distributed/29-pipeline.md)
- ✅ 第 30 章 [序列、上下文与多维并行](chapters/04-distributed/30-sequence-context.md)
- ✅ 第 31 章 [专家并行](chapters/04-distributed/31-moe.md)
- ✅ 第 32 章 [NCCL 与集合通信](chapters/04-distributed/32-collectives.md)
- ✅ 第 33 章 [网络拓扑与通信调优](chapters/04-distributed/33-topology.md)

第四部分正文已补齐。第五部分讨论训练工程。

- ✅ 第 34 章 [训练显存预算与 offload](chapters/05-training/34-training-memory.md)
- ✅ 第 35 章 [混合精度与 FP8 训练](chapters/05-training/35-mixed-precision.md)
- ✅ 第 36 章 [数据管线与 IO](chapters/05-training/36-data-pipeline.md)
- ✅ 第 37 章 [分布式 checkpoint 与容错](chapters/05-training/37-checkpoint.md)
- ✅ 第 38 章 [训练效率与扩展性](chapters/05-training/38-efficiency.md)
- ✅ 第 39 章 [训练稳定性与调试](chapters/05-training/39-stability.md)
- ✅ 第 40 章 [训练框架内部](chapters/05-training/40-frameworks.md)
- ✅ 第 41 章 [集群、启动与可观测](chapters/05-training/41-cluster-observability.md)

第五部分正文已补齐。第六部分通过综合项目连接各项技术。

- ✅ 第 42 章 [本地推理服务综合项目](chapters/06-capstone/42-local-serving.md)
- ✅ 第 43 章 [端到端训练综合项目](chapters/06-capstone/43-training-project.md)
- ✅ 第 44 章 [自定义融合算子集成](chapters/06-capstone/44-fused-training.md)

第六部分正文已补齐。第七部分补充工程基础与面试练习。

- ✅ 第 45 章 [C++与工程基础](chapters/07-extra/45-cpp-engineering.md)
- ✅ 第 46 章 [OS与网络基础](chapters/07-extra/46-os-network.md)
- ✅ 第 47 章 [ML与CV速览](chapters/07-extra/47-ml-cv.md)
- ✅ 第 48 章 [AI infra面试专题](chapters/07-extra/48-interview.md)

**全书48章正文、参考答案与配套实验已补齐。** 实验分为GPU/CPU功能验证、通信实测和明确标注的协议模型；生产规模、模型质量与性能结论以各章的实际范围为准。

## 学习环境

- 软件：torch 2.8 (CUDA) · transformers 4.55 · numpy 1.26
- 实验用小模型：Qwen3-0.6B（够快、够说明问题）
