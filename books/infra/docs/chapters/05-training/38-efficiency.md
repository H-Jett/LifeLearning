# 第 38 章 训练效率与扩展性：指标的分子、分母和时间窗

> 目标：用完整训练步实测吞吐，推导主要 GEMM FLOPs，区分 MFU/HFU 与 GPU 利用率。

## 38.1 先说明“每秒完成了什么”

样本/s、输入 token/s、有效 target/s、step/s 适合不同任务。
第 36 章的 padding、packing、重复补齐会改变它们的关系。
时间窗还需说明是否含数据等待、optimizer、通信、checkpoint、初始化和编译。
端到端优化应对完整训练目标负责；只测某个 GEMM 的时间不足以报告整个模型吞吐。[2]

本章是无 tokenizer 的小 MLP，报告 examples/s；不把每个行向量称为语言模型 token。

## 38.2 MFU 与 HFU 采用什么定义

本章采用 PaLM 的口径：MFU[^mfu] 以模型必要前后向计算为分子，排除激活重计算；
HFU 的计算分子还包含重计算等执行成本。[1]
这里 HFU 是计算量估算得到的效率，不是 nvidia-smi 的 GPU utilization。
跨框架还要核对具体 FLOPs 统计实现，不能只比较两个百分数。

```text
MFU = useful_model_FLOPs_per_step / (step_seconds * total_matched_peak_FLOPs_per_second)
HFU = estimated_executed_FLOPs_per_step / (step_seconds * total_matched_peak_FLOPs_per_second)
```

分母要匹配设备数量、计算精度、dense/sparse 与对应算术口径。
不能拿稀疏低比特 AI TOPS 当 BF16 dense FLOP/s；FMA 算1还是2也需统一。
假设一次step为1秒、必要计算100 TFLOPs、重计算50 TFLOPs、8张设备各50 TFLOP/s，
模型值 MFU=0.25、HFU=0.375。**这些是假设数字，不是本机或论文复现**。
同样的硬件、模型和step时间，增加无效执行可以提高HFU分子，却不提高有效吞吐。

## 38.3 为什么 6N 只是带前提的近似

按 FMA=2，矩阵乘 `[M,K]@[K,N]` 前向约2MKN FLOPs，
求两侧梯度各有一个相应矩阵乘，总约6MKN。
PaLM 对 dense decoder 的非attention主矩阵计算使用每token约6N参数 FLOPs，
另行计入attention项。[1]
输入不需梯度、冻结参数、MoE稀疏激活、GQA/长上下文、输出词表与额外损失都会改变账目。
不能把任意模型的总参数数乘6，视为精确设备执行计数。

本实验两层 Linear512→1024→512，输入也要求梯度，主要 GEMM 估算为：

```text
useful_gemm_flops_per_step = 6 * batch * (512*1024 + 1024*512)
```

未计 bias、Tanh、loss、optimizer、cast 等操作，也未用硬件计数器统计实际指令。
“估算主要 GEMM TFLOP/s”与完整模型MFU仍是不同指标。

## 38.4 单 GPU 实测：batch 增大后每秒样本增多

RTX5090，BF16 autocast、FP32参数，SGD；输入已在GPU，所有主要梯度均计算。
每种batch预热10步，5组各30个完整前向/反向/更新，组前后同步，报告wall中位数。

| batch | ms/step | examples/s | 估算主要 GEMM TFLOP/s |
|---|---:|---:|---:|
| 32 | 0.5109 | 62,633.8 | 0.394 |
| 256 | 0.5207 | 491,660.0 | 3.093 |
| 1024 | 0.5366 | 1,908,444.7 | 12.007 |

参数与输入梯度的有限值检查通过；表没有比较长期模型质量。
时间包含Python发射、梯度清理、算子、SGD和末尾同步，排除模型初始化、数据加载与H2D。
step时间接近而计算量增加，支持本次batch吞吐提高；要定位瓶颈还需profile，
不能仅据此断言某个具体kernel/CPU资源是唯一瓶颈。
没有核实并采用本机该精度的dense peak分母，**不报告本机MFU/HFU**。

## 38.5 Strong scaling 与 weak scaling

strong scaling 保持问题规模，例如同一全局batch；令基线t1、W设备时间tW，
`speedup=t1/tW`，`efficiency=speedup/W`。
weak scaling 增设备同时增工作规模；若每设备工作相同，常看 `t1/tW` 或单位设备吞吐保持程度。
两者不是同一个问题，改变模型大小或global batch时还要单独列明。

```mermaid
flowchart LR
    F["同一全局工作"] --> S["更多设备：比较完成时间"]
    L["相同每设备工作"] --> W["更多设备与更多总工作：比较扩展保持程度"]
```

代码演算t1=0.10、t2=0.06、t4=0.04秒，speedup为1/1.667/2.5、efficiency为1/0.833/0.625。
这些均为假设值，本章没有多GPU扩展测试。
现实中通信、气泡、同步、负载不均与不同算子尺寸都会影响tW。

## 38.6 从效率数字回到训练目标

报告模型/数据版本、精度、设备/互联、全局与局部batch、有效token、计时窗口、FLOPs模型和peak出处。
先判断实验是否可比较，再检查rank等待、数据到达和计算/通信时间线。
吞吐变快但收敛变慢时，达到目标质量的总时间可能增加；同样MFU也可能对应不同成本。
不要把某个百分数最大化当作训练的唯一验收条件。

## 38.7 思考题

1. 为什么增加重计算可能提高HFU但降低MFU？
2. 为什么本章只有估算GEMM TFLOP/s，没有RTX5090 MFU？
3. 固定全局batch与固定每卡batch分别对应什么扩展问题？

> 📖 **参考答案**：[Q1](../../qa/38-efficiency-qa.md#q1) · [Q2](../../qa/38-efficiency-qa.md#q2) · [Q3](../../qa/38-efficiency-qa.md#q3)

[^mfu]: [MFU / HFU](../../glossary.md#mfu-hfu)。

## 38.8 一手资料

查阅日期：2026-10-12。

1. [PaLM第4.1节与附录B](https://arxiv.org/html/2204.02311v5)：本章采用的MFU/HFU定义、6N前提与attention项。
2. [Megatron Bridge Performance Guide](https://docs.nvidia.com/nemo/megatron-bridge/latest/performance-guide.html)：端到端成本、算子占比和调优条件；不引用其经验加速数字作本机结论。

## 38.9 附录：代码与真实输出

本书目录运行 `python scripts/run_exercises.py 38`，需要CUDA，无外部模型。

<!-- CODE:exercises/05-training/38_efficiency.py START -->
```python
"""单 GPU BF16 小 MLP 的完整训练步；只估计主要 GEMM FLOPs，不报告硬件 MFU。"""
import statistics
import time
import torch


def main():
    if not torch.cuda.is_available(): raise RuntimeError('requires CUDA')
    print(f'torch={torch.__version__}, GPU={torch.cuda.get_device_name(0)}; BF16 autocast, FP32 parameters')
    for batch in (32,256,1024):
        torch.manual_seed(38)
        model=torch.nn.Sequential(torch.nn.Linear(512,1024),torch.nn.Tanh(),torch.nn.Linear(1024,512)).cuda()
        x=torch.randn(batch,512,device='cuda',requires_grad=True)
        optimizer=torch.optim.SGD(model.parameters(),lr=1e-4,foreach=False)
        def step():
            optimizer.zero_grad(set_to_none=True); x.grad=None
            with torch.autocast('cuda',dtype=torch.bfloat16):
                output=model(x)
                loss=output.float().square().mean()
            loss.backward(); optimizer.step()
        for _ in range(10): step()
        times=[]
        for _ in range(5):
            torch.cuda.synchronize(); begin=time.perf_counter()
            for _ in range(30): step()
            torch.cuda.synchronize(); times.append((time.perf_counter()-begin)/30)
        assert all(torch.isfinite(p).all() for p in model.parameters())
        assert torch.isfinite(x.grad).all()
        seconds=statistics.median(times)
        # 两个 Linear 都求 input/weight 梯度，FMA=2，主要 GEMM 共 3 次/层。
        useful_gemm_flops=6*batch*(512*1024+1024*512)
        print(f'B={batch}: median full step ms={seconds*1000:.4f}, examples/s={batch/seconds:.1f}, '
              f'estimated useful GEMM TFLOP/s={useful_gemm_flops/seconds/1e12:.3f}')
    useful,extra,peak,time_seconds=100e12,50e12,8*50e12,1.0
    print(f'ASSUMED NUMBERS ONLY: MFU={useful/(time_seconds*peak):.3f}, HFU={(useful+extra)/(time_seconds*peak):.3f}')
    baseline=0.1
    for world,seconds in ((1,0.1),(2,0.06),(4,0.04)):
        speedup=baseline/seconds
        print(f'ASSUMED strong scaling: W={world}, seconds={seconds:.2f}, speedup={speedup:.3f}, efficiency={speedup/world:.3f}')
    print('实际 GPU 未采用核实的对应精度 dense peak 分母，不报告 MFU/HFU；非多 GPU 扩展评测。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/05-training/38_efficiency.py END -->

<!-- OUTPUT:exercises/05-training/outputs/38_efficiency.txt START -->
```text
torch=2.8.0a0+5228986c39.nv25.05, GPU=NVIDIA GeForce RTX 5090; BF16 autocast, FP32 parameters
B=32: median full step ms=0.5109, examples/s=62633.8, estimated useful GEMM TFLOP/s=0.394
B=256: median full step ms=0.5207, examples/s=491660.0, estimated useful GEMM TFLOP/s=3.093
B=1024: median full step ms=0.5366, examples/s=1908444.7, estimated useful GEMM TFLOP/s=12.007
ASSUMED NUMBERS ONLY: MFU=0.250, HFU=0.375
ASSUMED strong scaling: W=1, seconds=0.10, speedup=1.000, efficiency=1.000
ASSUMED strong scaling: W=2, seconds=0.06, speedup=1.667, efficiency=0.833
ASSUMED strong scaling: W=4, seconds=0.04, speedup=2.500, efficiency=0.625
实际 GPU 未采用核实的对应精度 dense peak 分母，不报告 MFU/HFU；非多 GPU 扩展评测。
```
<!-- OUTPUT:exercises/05-training/outputs/38_efficiency.txt END -->
