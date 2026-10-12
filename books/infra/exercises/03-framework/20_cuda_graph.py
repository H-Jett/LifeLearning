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
