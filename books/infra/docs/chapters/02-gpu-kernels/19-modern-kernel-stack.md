# 第 19 章 NVIDIA 现代 kernel 栈：布局、搬运与协作

> 目标：建立阅读 CUTLASS/CuTe kernel 的路径，理解 TMA 与 warp specialization 的协议。
> 本章实验是布局与流水线的 CPU 状态模型，没有运行 CuTe DSL 或 TMA kernel。

## 19.1 先区分各层负责什么

| 层 | 主要职责 | 读代码时的问题 |
|---|---|---|
| CUDA / PTX | 执行与内存指令、同步机制 | 具体架构支持哪些指令，参与线程与可见性是什么？ |
| CUTLASS | 构造矩阵乘等高性能 kernel 的组件 | tile、collective mainloop、epilogue 怎么组织？ |
| CuTe | 布局、张量与线程/值分配等抽象 | 逻辑坐标怎样映射到存储，谁持有哪些值？ |
| CuTe DSL | 用 Python 表达并编译底层 GPU 程序 | 哪些值是编译期，生成目标与依赖版本是什么？ |

这些层配合使用；不是看到 Python 源文件，就认为在 GPU 上执行 Python 解释器。
CUTLASS/CuTe 的接口与支持范围随版本演化，学习时应记录源码版本与设备。[1][2][3]

## 19.2 Layout：shape 不能决定物理位置

CuTe 的核心 layout 将坐标映射为索引，可进一步组合和分配线程工作。[1]
本章最小模型只实现二维 affine stride：

```text
offset(row,col) = row*stride0 + col*stride1
shape=(3,4), row-major stride=(4,1)
shape=(3,4), column-major stride=(1,3)
```

两者都覆盖 12 个元素，坐标到物理顺序却不同。
更复杂的 kernel 还要区分“张量怎样存”与“哪个线程/哪个寄存器值对应哪个逻辑元素”。
本章用 `offset=thread+32*value`，让 32 个教学线程各持有两个值，验证恰好覆盖 64 个元素。
**它不是任何硬件 MMA 的真实 fragment 布局**；具体 fragment 需按指令与官方实现核对。[1][4]

如果你只盯着矩阵 shape，不看 layout 与线程分配，就会读不懂共享内存重排和 accumulator 的 epilogue。
第 15 章的一组 BM/BN/BK 参数，也不能直接定义所有低层细节。

## 19.3 TMA：发起异步搬运不是完成搬运

CUDA 文档在 compute capability 9.0 引入 TMA[^tma]，用 tensor map 描述多维数组的布局，
支持相应 bulk/tensor 异步搬运。它降低重复地址计算的负担，但带来明确的完成与同步协议。[4]

读取 shared memory 前必须确认相应异步写入完成；重用 buffer 前必须确认消费者不再使用旧内容。
对齐、tensor map、事务完成计数、内存代理之间的可见性，都属于具体 API/指令约束，
不能用“加一个普通 barrier”概括所有路线。[4][5]

```mermaid
flowchart LR
    A["producer：取得可复用 slot"] --> B["发起异步搬运"]
    B --> C["完成协议满足"] --> D["consumer：等待后读取"]
    D --> E["计算完成并释放 slot"] --> A
```

本章不给出未经运行验证的 TMA launch 代码。可以沿官方示例的 tensor map、copy atom、
shared layout、mbarrier 与 load/store 角色逐项阅读，并把每个数据依赖对应到完成条件。[5]

## 19.4 双缓冲：有两份存储，还不等于有正确流水线

两级 pipeline 用 `slot=tile%2` 分配存储，同一 slot 每两块重用一次。
producer 不能覆盖 consumer 正在使用的 tile；consumer 不能读仍在 loading 的 tile。
本章模型规定状态序列：`free → loading → ready → using → free`。

每次释放还递增 generation，用于区分同一个 slot 的不同批数据。
模型展示 `phase=generation%2` 的交替，但真实 mbarrier 的 phase 与等待规则必须按 API 核对，
不能把这个 Python 模型直接翻译成硬件 barrier。[4][5]

预先加载两个 tile，然后消费旧 tile、重用其 slot，可表达流水线的依赖结构。
模型中的 `complete` 是手动事件，没有真实异步延迟，因此它**不能证明搬运与计算重叠**，
也不能测双缓冲的加速比。真实重叠需要时间线、资源预算与数据正确性一起验证。

## 19.5 Warp specialization：把角色分开，也把依赖写清

Warp specialization[^warp-specialization] 给不同 warp 或 warp group 分配不同任务，
例如 producer 发起搬运，consumer 做 MMA，其他角色做输出。[4][5]
这可能减少让所有 warp 都执行同样搬运工作的浪费，但减少了某些角色可用的 warp，增加同步复杂度。
stage 数多也会多占共享内存，仍须回到第 13 章的资源取舍。

阅读一个 kernel 时，为每个共享 buffer 写清生产者、消费者、生命周期与复用条件。
漏 release、错误到达数或 generation/phase 的错误处理，可能造成错误结果或卡住。[5][6]
文档中的调度抽象可帮助表达这些依赖；本章未运行其编译期调度验证功能。

## 19.6 架构与版本：示例名不能当兼容性检查

本机实际查询为 RTX 5090、capability `(12,0)`，Python 环境没有 `cutlass` 模块。
本次核对的官方 `tutorial_tma` 明确写 **SM100**，不能据“都是 Blackwell”就认定可直接在本机运行。[5]
这不等于宣称本机完全没有 TMA，也不等于 CUTLASS 所有组件都只支持 SM100。
应分别核对设备、具体 kernel 指令、编译目标与依赖。

官方 DSL quick start 还要求匹配示例源码和对应安装版本。[3]
升级 wheel、直接追 main，然后复用旧教程片段，是很容易引入接口错位的工程做法。
本章把这些可变条件引用到官方入口，不将今天的安装默认值写成长期规范。

## 19.7 真实运行的模型检查

练习在 CPU 枚举了两种 3×4 布局，确认没有遗漏或重复；
双缓冲模型消费 tile 0…5，对应两个 slot 的 generation 0…2、phase 0/1/0。
模型主动拒绝三个错误：未 ready 就读、覆盖未释放 slot、提前 release。

这些检查证明**模型所定义的状态约束**有效，不能证明 CUDA 内存可见性、真实 mbarrier、事务字节数、
CuTe 接口或 GPU 性能。附录把这一范围写在日志里，不把“可以跑的 Python”包装成 TMA 真机实验。

至此第二部分串起了硬件、profiler、布局资源、经典 kernel、融合与注意力。
下一部分上移到框架层，研究如何捕获、编译与调度这些算子。

## 19.8 思考题

1. shape 相同是否意味着 layout 相同？线程/值映射与物理 stride 又有什么区别？
2. producer 发起搬运后，consumer 能否立即读？何时才可以覆盖旧 slot？
3. 双缓冲模型能否证明异步重叠与 GPU 吞吐？
4. 一个官方 SM100 示例为什么不能仅凭 Blackwell 名称直接用于 SM120？

> 📖 **参考答案**：[Q1](../../qa/19-modern-kernel-stack-qa.md#q1) · [Q2](../../qa/19-modern-kernel-stack-qa.md#q2) · [Q3](../../qa/19-modern-kernel-stack-qa.md#q3) · [Q4](../../qa/19-modern-kernel-stack-qa.md#q4)

## 19.9 一手资料

查阅日期：2026-10-12。基础 layout 参考固定 4.3.3；新 DSL/示例入口以查阅当天页面为准。

1. [CUTLASS 4.3.3 CuTe Layouts](https://docs.nvidia.com/cutlass/4.3.3/media/docs/cpp/cute/01_layout.html)：坐标到索引映射。
2. [CUTLASS 4.3.3 Efficient GEMM](https://docs.nvidia.com/cutlass/4.3.3/media/docs/cpp/efficient_gemm.html)：层级、资源、流水线与 epilogue。
3. [CuTe DSL Quick Start](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/quick_start.html)：示例/安装版本匹配与兼容条件。
4. [CUDA 12.9 Programming Guide](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html)：TMA、异步完成与 spatial partitioning；与官方示例交叉核对。
5. [NVIDIA CuTe DSL TMA tutorial](https://github.com/NVIDIA/cutlass/blob/main/examples/python/CuTeDSL/cute/blackwell/tutorial/tutorial_tma/README.md)：SM100 的分工、barrier 与多 stage 示例。
6. [CUTLASS Task Scheduling Introduction](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/ts_general/ts_introduction.html)：producer/consumer 依赖与协议错误；本章不复现其 API。

## 19.10 附录：模型代码与真实输出

在本书目录运行 `python scripts/run_exercises.py 19`。torch 可选，只用于查询 GPU；核心实验为标准库 CPU 模型。

<!-- CODE:exercises/02-gpu-kernels/19_layout_pipeline.py START -->
```python
#!/usr/bin/env python
"""第 19 章：CPU 布局枚举与双缓冲协议模型；不是 TMA/CuTe kernel。

可选 torch 仅报告真实 GPU 型号。模型验证 acquire/ready/release 与 generation，
不模拟 GPU 内存模型、barrier transaction bytes、真实异步完成或吞吐。
"""
from dataclasses import dataclass
import importlib.util


def layouts():
    rows,cols=3,4
    row_major=[r*cols+c for r in range(rows) for c in range(cols)]
    col_major=[r+c*rows for r in range(rows) for c in range(cols)]
    assert sorted(row_major)==sorted(col_major)==list(range(rows*cols))
    assert row_major!=col_major
    print("shape=(3,4), row-major stride=(4,1):",row_major)
    print("shape=(3,4), col-major stride=(1,3):",col_major)
    # 各个 (thread,value) 共同覆盖一个 8×8 教学 tile，非硬件 MMA fragment。
    mapping={(thread,value):thread+32*value for thread in range(32) for value in range(2)}
    assert set(mapping.values())==set(range(64))
    assert len(set(mapping.values()))==len(mapping)
    print("thread/value 教学映射：32 threads×2 values，无遗漏、无重复覆盖 64 elements")


@dataclass
class Slot:
    generation:int=0
    state:str="free"
    tile:int|None=None


class Pipeline:
    def __init__(self,stages):
        self.slots=[Slot() for _ in range(stages)]

    def acquire(self,tile):
        slot=self.slots[tile%len(self.slots)]
        generation=tile//len(self.slots)
        if slot.state!="free" or slot.generation!=generation:
            raise ValueError("slot 尚未释放或 generation 不匹配")
        slot.state,slot.tile="loading",tile

    def complete(self,tile):
        slot=self.slots[tile%len(self.slots)]
        if slot.state!="loading" or slot.tile!=tile:
            raise ValueError("错误 tile 的完成信号")
        slot.state="ready"

    def consume(self,tile):
        slot=self.slots[tile%len(self.slots)]
        if slot.state!="ready" or slot.tile!=tile:
            raise ValueError("尚未完成或旧 generation 的数据")
        slot.state="using"

    def release(self,tile):
        slot=self.slots[tile%len(self.slots)]
        if slot.state!="using" or slot.tile!=tile:
            raise ValueError("consumer 尚未完成")
        slot.state,slot.tile="free",None
        slot.generation+=1


def protocol():
    pipe=Pipeline(2)
    for tile in [0,1]:
        pipe.acquire(tile); pipe.complete(tile)
    for tile in range(6):
        slot=pipe.slots[tile%2]
        print(f"consume tile={tile} slot={tile%2} generation={slot.generation} phase={slot.generation%2}")
        pipe.consume(tile); pipe.release(tile)
        next_tile=tile+2
        if next_tile<6:
            pipe.acquire(next_tile); pipe.complete(next_tile)
    assert all(s.state=="free" and s.generation==3 for s in pipe.slots)
    invalid=Pipeline(2)
    invalid.acquire(0)
    for fn in [lambda:invalid.consume(0),lambda:invalid.acquire(2),lambda:invalid.release(0)]:
        try: fn()
        except ValueError: pass
        else: raise AssertionError("非法协议顺序必须被拒绝")
    print("未 ready 就读、覆盖未释放 slot、提前 release：模型全部拒绝")


def main():
    if importlib.util.find_spec("torch"):
        import torch
        if torch.cuda.is_available():
            print(f"GPU={torch.cuda.get_device_name(0)}, capability={torch.cuda.get_device_capability(0)}")
    print(f"cutlass Python module available={importlib.util.find_spec('cutlass') is not None}")
    layouts(); protocol()
    print("所有协议与布局验证在 CPU；没有执行 CuTe DSL/TMA，也没有测性能。")


if __name__=="__main__": main()
```
<!-- CODE:exercises/02-gpu-kernels/19_layout_pipeline.py END -->

<!-- OUTPUT:exercises/02-gpu-kernels/outputs/19_layout_pipeline.txt START -->
```text
GPU=NVIDIA GeForce RTX 5090, capability=(12, 0)
cutlass Python module available=False
shape=(3,4), row-major stride=(4,1): [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
shape=(3,4), col-major stride=(1,3): [0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11]
thread/value 教学映射：32 threads×2 values，无遗漏、无重复覆盖 64 elements
consume tile=0 slot=0 generation=0 phase=0
consume tile=1 slot=1 generation=0 phase=0
consume tile=2 slot=0 generation=1 phase=1
consume tile=3 slot=1 generation=1 phase=1
consume tile=4 slot=0 generation=2 phase=0
consume tile=5 slot=1 generation=2 phase=0
未 ready 就读、覆盖未释放 slot、提前 release：模型全部拒绝
所有协议与布局验证在 CPU；没有执行 CuTe DSL/TMA，也没有测性能。
```
<!-- OUTPUT:exercises/02-gpu-kernels/outputs/19_layout_pipeline.txt END -->

[^tma]: [TMA](../../glossary.md#tma)。
[^warp-specialization]: [Warp specialization](../../glossary.md#warp-specialization)。
