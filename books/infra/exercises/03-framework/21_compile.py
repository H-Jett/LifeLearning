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
