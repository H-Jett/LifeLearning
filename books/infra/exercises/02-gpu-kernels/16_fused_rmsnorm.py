#!/usr/bin/env python
"""第 16 章：有 stride 支持、自动调优的 residual + RMSNorm 前向。

输入 CUDA 二维 float32，权重连续一维；不提供 autograd，不改变输入。
调优与编译在计时前完成。固定 eps=1e-5，与 FP32 PyTorch 公式对照。
"""
from statistics import median
import time
import torch
import triton
import triton.language as tl


@triton.autotune(configs=[triton.Config({},num_warps=w) for w in [1,4,8]],
                 key=["M","N","SX0","SX1","SR0","SR1"])
@triton.jit
def fused(X,R,W,Y,M:tl.constexpr,N:tl.constexpr,SX0:tl.constexpr,SX1:tl.constexpr,
          SR0:tl.constexpr,SR1:tl.constexpr,BLOCK:tl.constexpr,EPS:tl.constexpr):
    row=tl.program_id(0)
    col=tl.arange(0,BLOCK)
    x=tl.load(X+row*SX0+col*SX1,mask=col<N,other=0.0)
    r=tl.load(R+row*SR0+col*SR1,mask=col<N,other=0.0)
    z=x+r
    inv=tl.rsqrt(tl.sum(z*z,0)/N+EPS)
    weight=tl.load(W+col,mask=col<N,other=0.0)
    tl.store(Y+row*N+col,z*inv*weight,mask=col<N)


def apply(x,r,w,eps=1e-5):
    if x.ndim!=2 or x.shape!=r.shape or w.shape!=(x.shape[1],):
        raise ValueError("需要 X/R[M,N] 和 W[N]")
    if any(t.dtype!=torch.float32 or not t.is_cuda or t.device!=x.device for t in [x,r,w]):
        raise ValueError("需要同设备 CUDA float32")
    if any(t.requires_grad for t in [x,r,w]):
        raise ValueError("教学实现只有前向，没有 autograd")
    if not w.is_contiguous() or not 1<=x.shape[1]<=8192 or x.shape[0]<1 or eps<=0:
        raise ValueError("连续 W、非空输入、N<=8192、eps>0")
    y=torch.empty(x.shape,device=x.device,dtype=x.dtype)
    fused[(x.shape[0],)](x,r,w,y,*x.shape,*x.stride(),*r.stride(),
                         triton.next_power_of_2(x.shape[1]),eps)
    return y


def reference(x,r,w):
    z=x+r
    return z*torch.rsqrt(z.square().mean(-1,keepdim=True)+1e-5)*w


def timed(fn):
    for _ in range(10): fn()
    torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(100): fn()
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    results=[]
    for _ in range(7):
        a.record(); graph.replay(); b.record(); b.synchronize()
        results.append(a.elapsed_time(b)/100)
    return median(results)


def main():
    if not torch.cuda.is_available(): raise RuntimeError("需要 CUDA")
    torch.manual_seed(16)
    print(f"GPU={torch.cuda.get_device_name(0)}, torch={torch.__version__}, triton={triton.__version__}")
    for n in [1,33,781]:
        for strided in [False,True]:
            x=torch.randn(7,n*2 if strided else n,device="cuda")
            if strided: x=x[:,::2]
            r=torch.zeros_like(x) if n==1 else torch.randn(7,n,device="cuda")
            w=torch.randn(n,device="cuda")
            saved=x.clone()
            y=apply(x,r,w)
            torch.testing.assert_close(y,reference(x,r,w),rtol=2e-5,atol=3e-6)
            torch.testing.assert_close(x,saved,rtol=0,atol=0)
            print(f"N={n}, x_stride={x.stride()}: correctness + input-preservation passed")
    print("\nM=4096,连续 float32；cold 秒包含调优/编译，warm 为 Graph GPU 时间")
    zero=torch.zeros(3,33,device="cuda")
    torch.testing.assert_close(apply(zero,zero,torch.ones(33,device="cuda")),zero,rtol=0,atol=0)
    for n in [1024,4096]:
        x,r=torch.randn(4096,n,device="cuda"),torch.randn(4096,n,device="cuda")
        w=torch.ones(n,device="cuda")
        start=time.perf_counter(); y=apply(x,r,w); torch.cuda.synchronize()
        cold=time.perf_counter()-start
        torch.testing.assert_close(y,reference(x,r,w),rtol=2e-5,atol=3e-6)
        base,custom=timed(lambda:reference(x,r,w)),timed(lambda:apply(x,r,w))
        print(f"N={n} best={fused.best_config} cold_s={cold:.3f} "
              f"torch_ms={base:.6f} fused_ms={custom:.6f} ratio={base/custom:.3f}")
    print("验证的是同一 FP32 公式的前向；没有训练反向、torch.compile 对照或生产形状覆盖。")


if __name__=="__main__": main()
