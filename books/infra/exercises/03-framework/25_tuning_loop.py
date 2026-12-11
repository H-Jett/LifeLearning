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
