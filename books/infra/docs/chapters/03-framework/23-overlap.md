# 第 23 章 调度与重叠：Streams、事件与双缓冲

> 目标：写一条正确的 H2D/计算管线，区分异步提交、真实并行与数据生命周期。

## 23.1 多 stream 提供机会，不能消除依赖

同一 stream 的操作按顺序执行；不同 stream 可并行，但受依赖与硬件资源限制。
两个操作争用同一带宽或计算资源时，多开一个 stream 不保证收益。[1][2]
异步是主机不等待完成；重叠是两个设备工作时间真的交叉，二者不同。

```mermaid
flowchart LR
    H["copy stream：H2D(tile i)"] -->|"ready event"| C["compute stream：使用 tile i"]
    C -->|"finished event"| R["同 slot 下次 H2D"]
```

图中两条边都是正确性要求，不是可以为了“更并行”而删掉的开销。

## 23.2 Pinned 与 non_blocking

Pinned host memory 支持相应的异步搬运路径，`non_blocking=True` 用于尽可能避免主机侧逐次等待。
是否真正与计算重叠，还需要合适的 stream、硬件与独立工作。[1][2][3]
本章提前准备 pinned 源，计时不包含 pinning/数据生成，不能把这部分成本隐含为零。

CPU 源在异步拷贝结束前不能被修改或复用；D2H 的 CPU 目标也不能在完成前直接消费。
“函数返回了”不等于数据已经到达目标。
不同来源和方向有各自语义，不能把一条 H2D 经验推广到所有 copy。[3]

## 23.3 双缓冲怎样防覆盖

本章有两份 GPU input buffer，batch i 用 `i%2`。
copy stream 在覆盖 slot 前等待它上一轮的 compute finished 事件；
compute stream 在消费 slot 前等待本轮 copy ready 事件。
最后主 stream 等待两条 side stream，再使用输出。

所有 CPU batches 与 GPU buffers 的引用都保留到管线结束，避免中途复用或释放。
这条实现利用显式等待与生命周期，不声称 `record_stream` 是唯一正确方案。[1][4]
`record_stream` 通知 allocator 其他 stream 仍在使用存储，**它本身不建立算子的数据依赖**；
事件/wait 仍是另一个问题。

## 23.4 测量要计提交，也要验证结果

练习 8 batches，每个 4 MiB，做 8 轮 `z=0.99*z+0.01` 后求和。
串行与双 stream 的结果逐位相同，还用闭式结果检查，避免两个实现共享同一个逻辑错误。
两条路径都提前准备数据，计时覆盖一次管线的提交、事件、计算及同步完成。

RTX 5090、torch `2.8.0a0+5228986c39.nv25.05`：串行中位时间 1.083 ms，
管线 1.444 ms，比值 0.750，**这次多流更慢**。额外事件/提交与资源竞争都是待验证的解释，
没有时间线不能把差值全部归因于某一个因素。
功能测试不能替代时间线证明；本实验未测硬件重叠比例。
实际推理/训练还要把 CPU 解码、下一批准备、D2H 与消费者速度算进去。

## 23.5 调度优化先看关键路径

若拷贝与计算理想重叠，稳态每批受较慢阶段限制，而非简单相加；填充和排空仍有成本。
这是理想分析，真实 API 提交、资源竞争与同步可能让时间更长。
如果总在每个小操作后全设备 synchronize，即使有多个 stream，也可能失去重叠机会。[1][2]

先看时间线定位空闲与依赖，再改 stream/事件；不要用错误输出或竞争读写换取看似好看的时间。

## 23.6 思考题

1. non_blocking=True 是否保证 copy 与计算重叠？
2. 双缓冲为什么既要 ready，也要 finished 事件？
3. record_stream 与 wait_event 分别解决什么？

> 📖 **参考答案**：[Q1](../../qa/23-overlap-qa.md#q1) · [Q2](../../qa/23-overlap-qa.md#q2) · [Q3](../../qa/23-overlap-qa.md#q3)

## 23.7 一手资料

查阅日期：2026-10-12。API 与本机 2.8 构建实际运行交叉检查。

1. [PyTorch 2.8 CUDA streams](https://docs.pytorch.org/docs/2.8/notes/cuda.html#cuda-streams)：顺序、跨 stream 等待与生命周期。
2. [CUDA 12.9 Best Practices Guide](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-best-practices-guide/index.html)：搬运/计算重叠条件。
3. [PyTorch pinned/non_blocking 教程](https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html)：数据方向与生命周期；页面版本可能更新，本章只跑日志中的版本。
4. [record_stream API](https://docs.pytorch.org/docs/2.8/generated/torch.Tensor.record_stream.html)：allocator 使用追踪与显式同步的区别。

## 23.8 附录：代码与真实输出

在本书目录运行 `python scripts/run_exercises.py 23`。

<!-- CODE:exercises/03-framework/23_overlap.py START -->
```python
#!/usr/bin/env python
"""第 23 章：pinned CPU 源、双 GPU buffer、event 依赖的 H2D/计算。

真实 CUDA 多流功能实验；不推断实际重叠比例。数据准备不计时，管线提交计时。
"""
from statistics import median
import time
import torch


def compute(x):
    y=x
    for _ in range(8): y=y*0.99+0.01
    return y.sum()


def serial(batches,buffers):
    outputs=[]
    for i,source in enumerate(batches):
        target=buffers[i%2]
        target.copy_(source,non_blocking=True)
        outputs.append(compute(target))
    torch.cuda.synchronize()
    return torch.stack(outputs)


def pipeline(batches,buffers,copy_stream,compute_stream):
    main=torch.cuda.current_stream()
    copy_stream.wait_stream(main); compute_stream.wait_stream(main)
    available=[None,None]
    outputs=[]
    for i,source in enumerate(batches):
        slot=i%2
        ready,finished=torch.cuda.Event(),torch.cuda.Event()
        with torch.cuda.stream(copy_stream):
            if available[slot] is not None: copy_stream.wait_event(available[slot])
            buffers[slot].copy_(source,non_blocking=True)
            ready.record()
        with torch.cuda.stream(compute_stream):
            compute_stream.wait_event(ready)
            outputs.append(compute(buffers[slot]))
            finished.record()
        available[slot]=finished
    main.wait_stream(copy_stream); main.wait_stream(compute_stream)
    torch.cuda.synchronize()
    return torch.stack(outputs)


def timed(fn):
    fn()
    times=[]
    for _ in range(7):
        torch.cuda.synchronize(); start=time.perf_counter()
        result=fn(); torch.cuda.synchronize()
        times.append((time.perf_counter()-start)*1e3)
    return result,median(times)


def main():
    if not torch.cuda.is_available(): raise RuntimeError("需要 CUDA")
    n=1<<20
    print(f"GPU={torch.cuda.get_device_name(0)}, torch={torch.__version__}")
    batches=[torch.full((n,),float(i+1),pin_memory=True) for i in range(8)]
    buffers=[torch.empty(n,device="cuda") for _ in range(2)]
    copy_stream,compute_stream=torch.cuda.Stream(),torch.cuda.Stream()
    eager,eager_ms=timed(lambda:serial(batches,buffers))
    overlap,overlap_ms=timed(lambda:pipeline(batches,buffers,copy_stream,compute_stream))
    torch.testing.assert_close(overlap,eager,rtol=0,atol=0)
    # 独立的闭式变换结果：8 次 z<-0.99*z+0.01。
    expected=torch.tensor([n*(1+(i)*0.99**8) for i in range(8)],device="cuda")
    torch.testing.assert_close(overlap,expected,rtol=2e-6,atol=1.0)
    print("8 batches×4MiB，pinned 源全程保留，double buffer/event 依赖结果通过")
    print(f"synchronized wall: serial_ms={eager_ms:.3f}, pipeline_ms={overlap_ms:.3f}, ratio={eager_ms/overlap_ms:.3f}")
    print("没有时间线/硬件重叠计数；结果不能证明每次拷贝与计算都发生重叠，也不含 CPU 数据准备。")


if __name__=="__main__": main()
```
<!-- CODE:exercises/03-framework/23_overlap.py END -->

<!-- OUTPUT:exercises/03-framework/outputs/23_overlap.txt START -->
```text
GPU=NVIDIA GeForce RTX 5090, torch=2.8.0a0+5228986c39.nv25.05
8 batches×4MiB，pinned 源全程保留，double buffer/event 依赖结果通过
synchronized wall: serial_ms=1.083, pipeline_ms=1.444, ratio=0.750
没有时间线/硬件重叠计数；结果不能证明每次拷贝与计算都发生重叠，也不含 CPU 数据准备。
```
<!-- OUTPUT:exercises/03-framework/outputs/23_overlap.txt END -->
