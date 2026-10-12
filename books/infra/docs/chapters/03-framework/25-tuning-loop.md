# 第 25 章 端到端调优实战：形成可复测的闭环

> 目标：在一个可控的小模型前向上完成 profile → 假设 → 编译 → 正确性 → 复测。
> 随机固定权重只用于性能机制，不是 LLM 的任务质量或服务评测。

## 25.1 先定义“端到端”到底到哪里

本章边界是“GPU 输入已准备好的一次模型前向”，计时包含主机提交与最终等待。
不含数据准备、排队、网络、编译或反向。
第 8 章的服务延迟包含另一套边界；第 13 章的图内 GPU 时间又是另一套边界。
比较前必须统一输入、精度、shape、边界和 warmup。[1][2]

## 25.2 保存正确基线，提出具体假设

模型是 `X@A → 8轮 tanh/加法/乘法 → @B`。
矩阵乘已有库实现，逐元素链条却是多个 eager 算子。
假设是“编译融合中间链条，可以减少中间数组与重复提交”，而不是“换一个参数应该更快”。

```mermaid
flowchart LR
    B["正确基线与固定输入"] --> P["profile 找出工作"] --> H["具体可测假设"]
    H --> C["实施编译"] --> V["比较输出与新数据"] --> T["无 profiler 复测"]
    T --> P
```

本章只改编译执行路径，关闭 TF32，保持原 FP32 数学目标。
除原输入外还换一份同形状数据，检查没有错误依赖某次输出或常量。

## 25.3 Profiler 用于定位，不作为最终计时

先 warmup，再采 CPU/CUDA 活动，观察算子与 kernel 名称、次数和设备时间。[1]
trace/shape/stack 等选项会增加成本；最终速度用未挂 profiler 的重复调用复测。
CPU 算子与关联 GPU kernel 可能出现在不同聚合层，不要把同一工作按名字重复相加。

本次 eager 能看到重复 tanh/mul 与矩阵乘；compiled 出现 `triton_poi_fused_add_mul_tanh_0`，
同时仍有矩阵乘相关 kernel。这个证据与融合假设一致，但没有把全模型融合为一个 kernel。
profiler 名字是当前实现细节，不能将特定 kernel 名当作长期 API。[1][3]

## 25.4 真实复测结果

RTX 5090、torch `2.8.0a0+5228986c39.nv25.05`，输入宽 128、中间宽 256、输出宽 32。
每轮 100 次，7 轮同步主机计时，报告中位数，完整 min/max 在附录。

| batch | 输出最大绝对差 | eager（µs） | compiled（µs） | 比值 |
|---:|---:|---:|---:|---:|
| 16 | 2.980e−7 | 178.386 | 50.588 | 3.526 |
| 512 | 2.682e−7 | 186.021 | 58.771 | 3.165 |

这是该小模型前向的改善，不能写成真实 LLM 训练或服务提速。
输入形状、并发、瓶颈占比和编译缓存换了，结论可能变化。
第 23 章多流没有提速，也说明调优不应强迫每个技术都得出正收益。

## 25.5 Amdahl：局部速度与整体占比

假设优化前某部分占总时间 f，加速 s 倍且其他部分不变，则总提速为：[4]

```text
speedup_total = 1 / ((1-f) + f/s)
```

例如 f=0.2、s=4，总提速约 1.176，不是四倍。
这是一个**假设例子**，不是本次 profiler 实测的占比。实际优化还可能改变重叠和其他工作，
需要完整复测而不是只套公式。

## 25.6 验收与回归

复测应同时确认正确性、支持范围、稳态收益、首次调用成本与显存变化。
服务另看延迟分位数和 goodput；训练另看反向、优化器、数据与通信。
保留输入构造、软件版本和代码，让下一次机器/框架升级能重跑。

第三部分到这里完成模型前向的闭环。下一部分把同样的纪律用于多进程、多设备：
先验证数学与同步，再研究通信及规模化收益。

## 25.7 思考题

1. 为什么不能直接用挂 profiler 的运行时间作最终提速数字？
2. 优化占 20% 的部分到四倍，整体为什么不是四倍？
3. 本章“端到端”具体含什么、没含什么？为什么还要测试同形状新数据？

> 📖 **参考答案**：[Q1](../../qa/25-tuning-loop-qa.md#q1) · [Q2](../../qa/25-tuning-loop-qa.md#q2) · [Q3](../../qa/25-tuning-loop-qa.md#q3)

## 25.8 一手资料

查阅日期：2026-10-12。

1. [PyTorch 2.8 profiler](https://docs.pytorch.org/docs/2.8/profiler.html)：活动、聚合与开销。
2. [PyTorch Performance Tuning Guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)：模型路径调优思路，不沿用其可变默认值。
3. [torch.compile 2.8](https://docs.pytorch.org/docs/2.8/generated/torch.compile.html)：捕获、编译与模式。
4. [CUDA 12.9 Best Practices Guide](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-best-practices-guide/index.html)：APOD 闭环与 Amdahl；与本章独立算例核对。

## 25.9 附录：代码与真实输出

在本书目录运行 `python scripts/run_exercises.py 25`。

<!-- CODE:exercises/03-framework/25_tuning_loop.py START -->
```python
#!/usr/bin/env python
"""第 25 章：一个小模型前向的 profile -> compile -> 验证 -> 复测。

随机固定权重，仅说明调优流程，不是 LLM 服务或训练评测。
"""
from statistics import median
import time
import torch
from torch.profiler import profile,ProfilerActivity


def model(x,a,b):
    y=x@a
    for _ in range(8): y=torch.tanh(y+0.05)*0.99
    return y@b


def timing(fn):
    for _ in range(10): fn()
    samples=[]
    for _ in range(7):
        torch.cuda.synchronize(); start=time.perf_counter()
        for _ in range(100): fn()
        torch.cuda.synchronize()
        samples.append((time.perf_counter()-start)*1e6/100)
    return median(samples),min(samples),max(samples)


def profile_ops(fn):
    fn(); torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as p:
        for _ in range(5): fn()
    events=sorted(p.key_averages(),key=lambda e:e.self_device_time_total,reverse=True)[:5]
    return [(e.key,e.count,round(e.self_device_time_total,2)) for e in events]


def main():
    if not torch.cuda.is_available(): raise RuntimeError("需要 CUDA")
    torch.manual_seed(25)
    torch.backends.cuda.matmul.allow_tf32=False
    print(f"GPU={torch.cuda.get_device_name(0)}, torch={torch.__version__}")
    a=torch.randn(128,256,device="cuda")/128**0.5
    b=torch.randn(256,32,device="cuda")/256**0.5
    optimized=torch.compile(model,fullgraph=True,dynamic=False)
    with torch.inference_mode():
        for batch in [16,512]:
            x=torch.randn(batch,128,device="cuda")
            expected=model(x,a,b)
            actual=optimized(x,a,b)
            torch.testing.assert_close(actual,expected,rtol=2e-4,atol=3e-5)
            changed=x+0.3
            torch.testing.assert_close(optimized(changed,a,b),model(changed,a,b),rtol=2e-4,atol=3e-5)
            baseline=timing(lambda:model(x,a,b))
            improved=timing(lambda:optimized(x,a,b))
            print(f"batch={batch}, error_max={(actual-expected).abs().max().item():.3e}")
            print(f"  eager median/min/max_us={baseline}")
            print(f"  compiled median/min/max_us={improved}; ratio={baseline[0]/improved[0]:.3f}")
        print("\n五次前向的 profiler top entries（名称、调用数、self_device_us）")
        print("eager:",profile_ops(lambda:model(x,a,b)))
        print("compiled:",profile_ops(lambda:optimized(x,a,b)))
    fraction,speedup=0.2,4
    print(f"\nAmdahl 教学计算：优化占比{fraction:.1f}的部分到{speedup}倍，"
          f"总提速上界={1/((1-fraction)+fraction/speedup):.3f}")
    print("Amdahl 数字是假设，不是此模型实测占比；计时不含编译、输入准备、网络、排队或反向。")


if __name__=="__main__": main()
```
<!-- CODE:exercises/03-framework/25_tuning_loop.py END -->

<!-- OUTPUT:exercises/03-framework/outputs/25_tuning_loop.txt START -->
```text
GPU=NVIDIA GeForce RTX 5090, torch=2.8.0a0+5228986c39.nv25.05
batch=16, error_max=2.980e-07
  eager median/min/max_us=(178.38599625974894, 175.87231006473303, 179.03978005051613)
  compiled median/min/max_us=(50.58787763118744, 49.64676219969988, 52.17419937252998); ratio=3.526
batch=512, error_max=2.682e-07
  eager median/min/max_us=(186.02111842483282, 185.60682889074087, 186.8571201339364)
  compiled median/min/max_us=(58.771311305463314, 58.01741033792496, 59.50649734586477); ratio=3.165

五次前向的 profiler top entries（名称、调用数、self_device_us）
eager: [('aten::mm', 10, 46.5), ('aten::tanh', 40, 37.6), ('void at::native::vectorized_elementwise_kernel<4, at::native::tanh_kernel_cuda(at::TensorIteratorBase&)::{lambda()#2}::operator()() const::{lambda()#2}::operator()() const::{lambda(float)#1}, std::array<char*, 2ul> >(int, at::native::tanh_kernel_cuda(at::TensorIteratorBase&)::{lambda()#2}::operator()() const::{lambda()#2}::operator()() const::{lambda(float)#1}, std::array<char*, 2ul>)', 40, 37.6), ('aten::mul', 40, 35.49), ('void at::native::vectorized_elementwise_kernel<4, at::native::AUnaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float> >, std::array<char*, 2ul> >(int, at::native::AUnaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float> >, std::array<char*, 2ul>)', 40, 35.49)]
compiled: [('aten::mm', 10, 46.24), ('void cutlass::Kernel2<cutlass_80_simt_sgemm_128x32_8x5_nn_align1>(cutlass_80_simt_sgemm_128x32_8x5_nn_align1::Params)', 10, 33.57), ('void cublasLt::splitKreduce_kernel<32, 16, int, float, float, float, float, false, float, float, float, true, false, false, false>(cublasLt::cublasSplitKParams<float>, float const*, float const*, float*, float*, float const*, float const*, float const*, float const*, float*, void*, long, float*, int*, float*, float*, float const*, float const*, float const*, float const*, float const*)', 10, 12.67), ('triton_poi_fused_add_mul_tanh_0', 5, 8.45), ('triton_poi_fused_add_mul_tanh_0', 5, 8.45)]

Amdahl 教学计算：优化占比0.2的部分到4倍，总提速上界=1.176
Amdahl 数字是假设，不是此模型实测占比；计时不含编译、输入准备、网络、排队或反向。
```
<!-- OUTPUT:exercises/03-framework/outputs/25_tuning_loop.txt END -->
