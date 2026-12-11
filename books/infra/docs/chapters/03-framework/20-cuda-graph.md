# 第 20 章 计算图与图捕获：CUDA Graph

> 目标：区分自动求导图、编译器图与 CUDA 执行图；验证捕获后的地址和数据约束，测量重复提交收益。

## 20.1 三种“图”不是一个东西

自动求导图记录求导关系；编译器图用于分析与转换 tensor 计算；CUDA Graph[^cuda-graph]
描述可重放的 GPU 工作及依赖。捕获 eager 调用不会自动把多个数学操作融合为一个 kernel。[1][2]
第 14–17 章的融合改变 kernel 内部工作；本章则减少重复的主机提交开销。

```mermaid
flowchart LR
    E["eager：逐次提交多个操作"] --> C["捕获 GPU 操作与依赖"]
    C --> I["实例化执行图"] --> R["一次 launch 重放工作"]
    R --> R
```

CUDA 提供多种构图与更新机制。本章限定 PyTorch 2.8 的基础 capture/replay，
不把其固定地址使用约束泛化成“底层 CUDA Graph 永远不支持动态更新”。[1][2]

## 20.2 哪些开销能省，哪些不会消失

大量小 kernel 时，Python、框架与驱动提交可能在调用之间留下间隙。
把已知工作捕获后重放，可以减少这些重复提交。
原本很长的 kernel 仍要做同样运算，显存字节也未因此自动减少。[2][3]

建图与实例化要付一次成本；如果只执行一两次，未必能摊销。
捕获还可能保留私有内存池。收益应计入捕获频率、形状数量与生产输入更新的成本。[1]

## 20.3 地址固定，数据可以更新

PyTorch 文档要求 warmup 在 side stream 上，并长期保留捕获时的输入/输出 tensor 引用。[1]
重放使用捕获的地址。因此以下两件事不同：

```text
static_input.copy_(fresh_input)  # 更新同一 storage 的内容
new_input = another_tensor      # 新变量/新分配不改变已捕获地址
```

本章实际检验了 copy_ 后结果随数据改变，而另分配一份 tensor 不会成为 graph 的新输入。
输出也会重用捕获的存储；若要保留旧结果，应复制或由上层管理独立缓冲。
仅把 Python 引用加入一个列表，未必保留旧一轮输出内容。

## 20.4 捕获边界要明确

capture 内不能随意同步、读 `.item()` 或执行依赖主机新数据的动态控制流。
具体哪些分配和操作可捕获，以文档和实际库版本为准。[1]
本章仅捕获固定 shape 的推理 tensor 运算，没有训练、随机采样、通信或动态模型分支。

服务中的变长请求可用 shape bucket 或多份图等工程路线，但会引入额外内存与调度成本。
不能把所有 batch/序列长都强塞进一张图，再忽略 padding 与输入准备。[1][2]

## 20.5 真机：检查语义后才比较时间

练习工作量是一串四轮 `tanh(y+0.1)*0.9`，float32。
先检查 capture 与 eager 一致、copy_ 更新、固定输入/输出地址及输出复用，随后固定同一输入计时。
主机时钟从同步之后到所有重复调用同步完成：7 轮，每轮 200 次，取中位数。
这个口径包括提交及等待，区别于第 13 章图内 GPU Event 计时。

详细数字见本章附录的真实日志。小输入的图重放显著减少重复提交时间；
大输入仍有逐元素读写成本，不能从小输入比值预测大模型收益。
计时不包含 H2D、copy_、capture 和 warmup，因此也不能直接作为动态服务的延迟数字。

## 20.6 思考题

1. CUDA Graph 是否自动把多个 eager kernel 融合？
2. 为什么 copy_ 能更新输入，而另分配一个 tensor 不行？旧输出应怎样保存？
3. 为什么本章计时不等于第 13 章的 GPU 时间，也不等于服务延迟？

> 📖 **参考答案**：[Q1](../../qa/20-cuda-graph-qa.md#q1) · [Q2](../../qa/20-cuda-graph-qa.md#q2) · [Q3](../../qa/20-cuda-graph-qa.md#q3)

## 20.7 一手资料

查阅日期：2026-10-12，实验使用 torch `2.8.0a0+5228986c39.nv25.05`。

1. [PyTorch 2.8 CUDA semantics：CUDA Graphs](https://docs.pytorch.org/docs/2.8/notes/cuda.html#cuda-graphs)：side stream、地址、生命周期与约束。
2. [CUDA 12.9 Programming Guide](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html)：执行图、捕获与更新机制。
3. [NVIDIA：Getting Started with CUDA Graphs](https://developer.nvidia.com/blog/cuda-graphs/)：重复提交开销的机制，不复用旧硬件性能数字。

## 20.8 附录：代码与真实输出

在本书目录运行 `python scripts/run_exercises.py 20`。

<!-- CODE:exercises/03-framework/20_cuda_graph.py START -->
```python
#!/usr/bin/env python
"""第 20 章：CUDA Graph 固定地址、输入更新与端到端重复调用。

仅推理、不训练。计时不含输入更新、捕获与 warmup；同步前后用主机时钟。
"""
from statistics import median
import time
import torch


def workload(x):
    y=x
    for _ in range(4):
        y=torch.tanh(y+0.1)*0.9
    return y


def wall_us(fn):
    for _ in range(20): fn()
    samples=[]
    for _ in range(7):
        torch.cuda.synchronize()
        start=time.perf_counter()
        for _ in range(200): fn()
        torch.cuda.synchronize()
        samples.append((time.perf_counter()-start)*1e6/200)
    return median(samples)


def main():
    if not torch.cuda.is_available(): raise RuntimeError("需要 CUDA")
    torch.manual_seed(20)
    print(f"GPU={torch.cuda.get_device_name(0)}, torch={torch.__version__}")
    with torch.inference_mode():
        for n in [4096,1<<20]:
            static=torch.randn(n,device="cuda")
            side=torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(20): workload(static)
            torch.cuda.current_stream().wait_stream(side)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured_output=workload(static)
            graph.replay(); torch.cuda.synchronize()
            torch.testing.assert_close(captured_output,workload(static))
            input_pointer=static.data_ptr()
            output_pointer=captured_output.data_ptr()
            fresh=torch.full_like(static,2.0)
            static.copy_(fresh)
            graph.replay(); torch.cuda.synchronize()
            torch.testing.assert_close(captured_output,workload(fresh))
            assert static.data_ptr()==input_pointer
            assert captured_output.data_ptr()==output_pointer
            # 另分配张量不会改变 graph 捕获的旧 storage。
            replacement=torch.full_like(static,-2.0)
            graph.replay(); torch.cuda.synchronize()
            assert not torch.allclose(captured_output,workload(replacement))
            held=captured_output.clone()
            static.fill_(1.0)
            graph.replay(); torch.cuda.synchronize()
            assert not torch.allclose(held,captured_output)
            print(f"N={n}: copy_ 更新正确，输入/输出地址保持；新分配不更新 graph；旧结果需 clone")
            eager=wall_us(lambda:workload(static))
            replay=wall_us(graph.replay)
            print(f"  synchronized wall median: eager_us={eager:.3f}, replay_us={replay:.3f}, ratio={eager/replay:.3f}")
    print("固定同一个输入重复调用，未计 H2D/copy_/capture；不代表动态服务或训练吞吐。")


if __name__=="__main__": main()
```
<!-- CODE:exercises/03-framework/20_cuda_graph.py END -->

<!-- OUTPUT:exercises/03-framework/outputs/20_cuda_graph.txt START -->
```text
GPU=NVIDIA GeForce RTX 5090, torch=2.8.0a0+5228986c39.nv25.05
N=4096: copy_ 更新正确，输入/输出地址保持；新分配不更新 graph；旧结果需 clone
  synchronized wall median: eager_us=79.484, replay_us=12.314, ratio=6.455
N=1048576: copy_ 更新正确，输入/输出地址保持；新分配不更新 graph；旧结果需 clone
  synchronized wall median: eager_us=81.847, replay_us=26.648, ratio=3.071
固定同一个输入重复调用，未计 H2D/copy_/capture；不代表动态服务或训练吞吐。
```
<!-- OUTPUT:exercises/03-framework/outputs/20_cuda_graph.txt END -->

[^cuda-graph]: [CUDA Graph](../../glossary.md#cuda-graph)。
