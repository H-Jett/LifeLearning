#!/usr/bin/env python
"""第 17 章：单头 FP32 的简版分块在线注意力前向。

仅连续 CUDA Q/K/V[N,D]，self-attention，支持 causal，D=32/64。
不支持 dropout、反向、GQA、任意 attention mask；不是优化版 FlashAttention。
"""
import math
import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def attention(Q,K,V,O,N:tl.constexpr,D:tl.constexpr,CAUSAL:tl.constexpr,
              BM:tl.constexpr,BN:tl.constexpr):
    rows=tl.program_id(0)*BM+tl.arange(0,BM)
    dims=tl.arange(0,D)
    keys=tl.arange(0,BN)
    q=tl.load(Q+rows[:,None]*D+dims[None,:],mask=rows[:,None]<N,other=0.0)
    m=tl.full((BM,),-float("inf"),tl.float32)
    l=tl.zeros((BM,),tl.float32)
    acc=tl.zeros((BM,D),tl.float32)
    for start in range(0,N,BN):
        cols=start+keys
        k=tl.load(K+cols[None,:]*D+dims[:,None],mask=cols[None,:]<N,other=0.0)
        v=tl.load(V+cols[:,None]*D+dims[None,:],mask=cols[:,None]<N,other=0.0)
        scores=tl.dot(q,k,input_precision="ieee")*(D**-0.5)
        valid=cols[None,:]<N
        if CAUSAL: valid=valid & (cols[None,:]<=rows[:,None])
        scores=tl.where(valid,scores,-float("inf"))
        new_m=tl.maximum(m,tl.max(scores,1))
        alpha=tl.exp(m-new_m)
        p=tl.exp(scores-new_m[:,None])
        l=l*alpha+tl.sum(p,1)
        acc=acc*alpha[:,None]+tl.dot(p,v,input_precision="ieee")
        m=new_m
    result=acc/l[:,None]
    tl.store(O+rows[:,None]*D+dims[None,:],result,mask=rows[:,None]<N)


def custom(q,k,v,causal):
    n,d=q.shape
    if d not in [32,64] or n<1 or any(t.shape!=q.shape or t.dtype!=torch.float32
        or not t.is_contiguous() or not t.is_cuda for t in [q,k,v]):
        raise ValueError("需要同形连续 CUDA FP32 [N,D]，N>0，D=32/64")
    out=torch.empty_like(q)
    attention[(triton.cdiv(n,16),)](q,k,v,out,n,d,causal,16,32,num_warps=4)
    return out


def reference(q,k,v,causal):
    logits=q@k.T/math.sqrt(q.shape[-1])
    if causal:
        logits=logits.masked_fill(torch.ones_like(logits,dtype=torch.bool).triu(1),-float("inf"))
    return logits.softmax(-1)@v


def memory(fn):
    fn(); torch.cuda.synchronize()
    base=torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    output=fn(); torch.cuda.synchronize()
    return output,torch.cuda.max_memory_allocated()-base


def main():
    if not torch.cuda.is_available(): raise RuntimeError("需要 CUDA")
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32=False
    print(f"GPU={torch.cuda.get_device_name(0)}, torch={torch.__version__}, triton={triton.__version__}")
    for n in [1,33,67,128]:
        for d in [32,64]:
            q,k,v=[torch.randn(n,d,device="cuda") for _ in range(3)]
            for causal in [False,True]:
                out=custom(q,k,v,causal)
                truth=reference(q.double(),k.double(),v.double(),causal).float()
                torch.testing.assert_close(out,truth,rtol=3e-4,atol=3e-5)
                assert torch.isfinite(out).all()
    print("N=1/33/67/128，D=32/64，双向/因果：全部与 float64 对照通过")
    # 因果性：改变未来 V，第一条 query 的输出不应变化。
    q,k,v=[torch.randn(67,32,device="cuda") for _ in range(3)]
    altered=v.clone(); altered[1:]+=100
    torch.testing.assert_close(custom(q,k,v,True)[0],custom(q,k,altered,True)[0],rtol=0,atol=0)
    print("未来 V 扰动不影响首 query：通过")
    print("\n单次前向新增 PyTorch allocated 峰值；不是总显存/保留缓存")
    for n in [512,1024]:
        q,k,v=[torch.randn(n,64,device="cuda") for _ in range(3)]
        baseline,base_bytes=memory(lambda:reference(q,k,v,False))
        fused,fused_bytes=memory(lambda:custom(q,k,v,False))
        torch.testing.assert_close(fused,baseline,rtol=3e-4,atol=3e-5)
        print(f"N={n}, dense_peak={base_bytes}B, online_peak={fused_bytes}B, "
              f"one_score_matrix={n*n*4}B")
    print("只验证前向与分块存储；没有实现或测量 FlashAttention-2/3 的完整优化。")


if __name__=="__main__": main()
