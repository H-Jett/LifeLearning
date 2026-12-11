#!/usr/bin/env python
"""第 18 章：INT8/FP8 输入的 Triton dot 与独立反量化矩阵乘对照。

每张矩阵一个静态 scale，128×128 演示；不训练、不测性能。
输出 PTX 操作码检查实际计算类型；FP8 存储不保证原生 FP8 MMA。
"""
import torch
import triton
import triton.language as tl


@triton.jit
def quant_gemm(A,B,C,N:tl.constexpr,INTEGER:tl.constexpr,
               SCALE:tl.constexpr,BLOCK:tl.constexpr):
    rows=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    cols=tl.program_id(1)*BLOCK+tl.arange(0,BLOCK)
    ks=tl.arange(0,BLOCK)
    acc=tl.zeros((BLOCK,BLOCK),tl.int32 if INTEGER else tl.float32)
    for start in range(0,N,BLOCK):
        a=tl.load(A+rows[:,None]*N+(start+ks[None,:]))
        b=tl.load(B+(start+ks[:,None])*N+cols[None,:])
        acc+=tl.dot(a,b)
    tl.store(C+rows[:,None]*N+cols[None,:],acc.to(tl.float32)*SCALE)


def quantize(x,kind):
    maximum=127.0 if kind=="int8" else torch.finfo(torch.float8_e4m3fn).max
    scale=x.abs().max().item()/maximum
    if scale==0: scale=1.0
    if kind=="int8":
        q=(x/scale).round().clamp(-127,127).to(torch.int8)
    else:
        q=(x/scale).clamp(-maximum,maximum).to(torch.float8_e4m3fn)
    return q,scale


def main():
    if not torch.cuda.is_available(): raise RuntimeError("需要 CUDA")
    torch.manual_seed(18)
    torch.backends.cuda.matmul.allow_tf32=False
    print(f"GPU={torch.cuda.get_device_name(0)}, capability={torch.cuda.get_device_capability(0)}")
    print(f"torch={torch.__version__}, triton={triton.__version__}")
    n=128
    for name in ["normal","outlier"]:
        a,b=torch.randn(n,n,device="cuda"),torch.randn(n,n,device="cuda")
        if name=="outlier": a[0,0]=a.abs().max()*100
        truth=a.double()@b.double()
        norm=truth.norm().item()
        print(f"\ncase={name}, full_fp32_bytes={(a.numel()+b.numel())*4}")
        for dtype in [torch.float16,torch.bfloat16]:
            out=(a.to(dtype)@b.to(dtype)).float()
            relative=(out.double()-truth).norm().item()/norm
            print(f"{str(dtype):18} relative_L2={relative:.6f}")
        for kind in ["int8","fp8"]:
            qa,sa=quantize(a,kind); qb,sb=quantize(b,kind)
            out=torch.empty(n,n,device="cuda")
            compiled=quant_gemm[(n//32,n//32)](qa,qb,out,n,kind=="int8",sa*sb,32,num_warps=4)
            dequant=(qa.double()*sa) @ (qb.double()*sb)
            torch.testing.assert_close(out.double(),dequant,rtol=2e-4,atol=2e-4)
            relative=(out.double()-truth).norm().item()/norm
            zeros=(qa.float()==0).float().mean().item()
            print(f"{kind:18} relative_L2={relative:.6f} scale_a={sa:.6f} "
                  f"zero_fraction_a={zeros:.4f} input_bytes={qa.numel()+qb.numel()}")
            opcodes=sorted({line.strip().split()[0] for line in compiled.asm['ptx'].splitlines()
                            if line.strip().startswith('mma.sync')})
            print(f"  PTX matrix_opcodes={opcodes}")
    zeros=torch.zeros(n,n,device="cuda")
    for kind in ["int8","fp8"]:
        q,s=quantize(zeros,kind)
        assert s==1 and (q.float()==0).all()
    print("\nINT8/FP8 dot 与独立反量化 float64 参考、全零 scale 边界全部通过。")
    print("仅静态 per-tensor 教学量化；没有性能、训练收敛、动态 scaling 或 weight-only 结论。")


if __name__=="__main__": main()
