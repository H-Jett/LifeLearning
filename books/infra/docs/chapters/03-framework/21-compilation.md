# 第 21 章 编译栈：从 Python 到 GPU kernel

> 目标：理解 torch.compile 的捕获、守卫、编译与缓存；通过一个真实前向说明首次调用和稳态差别。

## 21.1 编译器想看见一段计算

eager 每个算子各自执行，编译器若得到一段 tensor 计算，可以分析依赖、融合适合的操作、
选择实现与规划中间存储。最终仍可能调用库 GEMM 或产生多个 kernel，不能把“全图”理解为“单 kernel”。[1][2]

```mermaid
flowchart LR
    P["Python / PyTorch"] --> D["Dynamo：捕获与 guards"]
    D --> G["图与算子表示"] --> I["Inductor：优化与生成代码"]
    I --> K["Triton / C++ / 库调用等执行路径"]
```

Dynamo 从 Python 执行中捕获可编译 tensor 工作，Inductor 是本章选择的后端。
训练编译还涉及自动求导及其前后向图转换，不能由本章推理结果直接推断。[1][2]

## 21.2 Guards 与专门化

编译结果常有适用条件，例如 shape、stride、dtype 和某些 Python 状态。
guards 不再满足时，可能重新编译或走其他执行路径。[1][2]
这与“缓存模型输出”不同：同形状换数值仍应执行新计算。本章对此单独验证。

`dynamic=False` 明确使用静态形状专门化；本章依次运行 N=781 和 1024。
`dynamic=True` 尝试生成更通用的动态路径，也不能保证任何输入变化都不再专门化。[1]
真实服务应记录形状分布与重编译次数，不能只测一个 warm shape。

## 21.3 Graph break 与 fullgraph

Python 中不易捕获的动作、依赖 tensor 值的主机控制流等，可能打断图。
默认路线可以编译多个局部区域；`fullgraph=True` 要求整段可捕获，遇到不满足的情况会报错。[1][2]
它适合在明确支持范围内检查完整捕获，不是“让所有 Python 功能自动可编译”的开关。

本章使用 `torch._dynamo.explain` 的本版本诊断，得到 graphs=1、graph_breaks=0。
这是对该函数与输入的捕获诊断，不是对整个应用、反向、生成 kernel 数的证明。
内部诊断接口可能变动，实验日志记录了软件版本。

## 21.4 首次调用与稳态要分开

首次调用可能包含捕获、专门化、代码生成及编译缓存查找，发生在训练或服务的运行路径上。
稳态时间则主要衡量已有可用编译结果的重复调用。
编译开销是否值得，取决于执行次数、收益与缓存命中，不能把首次调用扔掉后只报提速。[1]

本章编译 residual + RMSNorm 的 FP32 参考公式，用 eager 对照结果。
512 行，RTX 5090，torch `2.8.0a0+5228986c39.nv25.05`：

| N | 首次调用（s） | eager（µs） | compiled（µs） | 比值 |
|---:|---:|---:|---:|---:|
| 781 | 2.596 | 45.335 | 30.221 | 1.500 |
| 1024 | 0.186 | 46.170 | 29.608 | 1.559 |

稳态采用同步前后的主机时钟，每轮 100 次、7 轮取中位数，不含输入准备。
首次调用可能使用已有磁盘缓存，不是严格无缓存成本；第二个形状更快编译也不保证所有新形状如此。
与第 16 章手写 kernel 的表格使用不同 M 和计时口径，不能跨表比较谁更快。

## 21.5 XLA 与 TVM：同类问题，不同编译组织

| 栈 | 官方架构中可关注的表示与层 | 本章验证范围 |
|---|---|---|
| PyTorch compile / Inductor | Python 捕获、算子图、代码生成与执行后端 | 实际运行指定 FP32 函数 |
| OpenXLA / XLA | HLO 等表示、图优化、面向目标后端的 lowering | 仅阅读官方架构 |
| Apache TVM | 高层计算表示、底层 tensor 程序与调度/生成路线 | 仅阅读官方架构 |

把它们作为“中间表示 → 优化 → 目标代码”的比较起点。[3][4]
不要把历史 Relay、某个 XLA 默认模式或一份旧性能表当成所有当前实现的定义。
本章没有安装、运行或基准比较 XLA/TVM，不能给出性能排名。

## 21.6 思考题

1. 一张捕获图为什么不等于一个 GPU kernel？
2. 同形状换数值与换 shape，对编译缓存分别意味着什么？
3. 首次调用与 warm 时间各适合回答什么问题？

> 📖 **参考答案**：[Q1](../../qa/21-compilation-qa.md#q1) · [Q2](../../qa/21-compilation-qa.md#q2) · [Q3](../../qa/21-compilation-qa.md#q3)

## 21.7 一手资料

查阅日期：2026-10-12。PyTorch 参考 2.8 文档，实验为日志中的开发构建。

1. [torch.compile API](https://docs.pytorch.org/docs/2.8/generated/torch.compile.html)：fullgraph、dynamic 与缓存行为。
2. [Dynamo Overview](https://docs.pytorch.org/docs/2.8/torch.compiler_dynamo_overview.html) 与 [torch.compiler](https://docs.pytorch.org/docs/2.8/torch.compiler.html)：捕获、guards 与编译链。
3. [OpenXLA architecture](https://openxla.org/xla/architecture)：HLO 与后端组织。
4. [TVM architecture](https://tvm.apache.org/docs/arch/index.html)：计算表示、调度与生成。

## 21.8 附录：代码与真实输出

在本书目录运行 `python scripts/run_exercises.py 21`。

<!-- CODE:exercises/03-framework/21_compile.py START -->
```python
#!/usr/bin/env python
"""第 21 章：torch.compile 的首次调用、shape 专门化与稳态。

仅推理 FP32 小公式，不计输入准备，不比较 XLA/TVM 性能。
"""
from statistics import median
import time
import torch


def workload(x,residual,weight):
    z=x+residual
    return z*torch.rsqrt(z.square().mean(-1,keepdim=True)+1e-5)*weight


def timed(fn):
    for _ in range(20): fn()
    values=[]
    for _ in range(7):
        torch.cuda.synchronize(); start=time.perf_counter()
        for _ in range(100): fn()
        torch.cuda.synchronize()
        values.append((time.perf_counter()-start)*1e6/100)
    return median(values)


def main():
    if not torch.cuda.is_available(): raise RuntimeError("需要 CUDA")
    torch.manual_seed(21)
    print(f"GPU={torch.cuda.get_device_name(0)}, torch={torch.__version__}")
    compiled=torch.compile(workload,backend="inductor",fullgraph=True,dynamic=False)
    with torch.inference_mode():
        for n in [781,1024]:
            x,r=torch.randn(512,n,device="cuda"),torch.randn(512,n,device="cuda")
            w=torch.randn(n,device="cuda")
            torch.cuda.synchronize(); start=time.perf_counter()
            y=compiled(x,r,w); torch.cuda.synchronize()
            first=time.perf_counter()-start
            torch.testing.assert_close(y,workload(x,r,w),rtol=2e-5,atol=3e-6)
            # 相同 shape、更换数值仍应正确，而不是缓存了某个输出。
            changed=x+0.7
            torch.testing.assert_close(compiled(changed,r,w),workload(changed,r,w),rtol=2e-5,atol=3e-6)
            eager,warm=timed(lambda:workload(x,r,w)),timed(lambda:compiled(x,r,w))
            print(f"shape=(512,{n}), first_call_s={first:.3f}, "
                  f"eager_us={eager:.3f}, compiled_us={warm:.3f}, ratio={eager/warm:.3f}")
        explanation=torch._dynamo.explain(workload)(x,r,w)
        print(f"本版本 Dynamo explain: graphs={explanation.graph_count}, "
              f"graph_breaks={explanation.graph_break_count}")
    print("首次调用含可能命中缓存的编译/专门化；不是完全冷缓存成本。")
    print("dynamic=False 为静态形状演示；没有训练反向、所有形状、XLA/TVM 或服务结果。")


if __name__=="__main__": main()
```
<!-- CODE:exercises/03-framework/21_compile.py END -->

<!-- OUTPUT:exercises/03-framework/outputs/21_compile.txt START -->
```text
GPU=NVIDIA GeForce RTX 5090, torch=2.8.0a0+5228986c39.nv25.05
shape=(512,781), first_call_s=2.596, eager_us=45.335, compiled_us=30.221, ratio=1.500
shape=(512,1024), first_call_s=0.186, eager_us=46.170, compiled_us=29.608, ratio=1.559
本版本 Dynamo explain: graphs=1, graph_breaks=0
首次调用含可能命中缓存的编译/专门化；不是完全冷缓存成本。
dynamic=False 为静态形状演示；没有训练反向、所有形状、XLA/TVM 或服务结果。
```
<!-- OUTPUT:exercises/03-framework/outputs/21_compile.txt END -->
