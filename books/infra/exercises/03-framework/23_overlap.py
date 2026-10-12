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
