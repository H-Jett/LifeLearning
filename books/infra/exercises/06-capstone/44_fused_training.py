"""FP32 Triton residual+RMSNorm前后向，接入小MLP训练并比较完整step。

仅连续二维CUDA FP32，一阶梯度；dw用每行partial再torch.sum，不是最优实现。
"""
import statistics
import time
import torch
from torch.autograd.function import once_differentiable
import triton
import triton.language as tl


@triton.jit
def forward_kernel(X,R,W,Y,INV,N:tl.constexpr,EPS:tl.constexpr,BLOCK:tl.constexpr):
    row=tl.program_id(0); columns=tl.arange(0,BLOCK)
    value=tl.load(X+row*N+columns,columns<N,0)+tl.load(R+row*N+columns,columns<N,0)
    weight=tl.load(W+columns,columns<N,0)
    inverse=tl.rsqrt(tl.sum(value*value,0)/N+EPS)
    tl.store(Y+row*N+columns,value*inverse*weight,columns<N)
    tl.store(INV+row,inverse)


@triton.jit
def backward_kernel(X,R,W,INV,G,DX,DWP,N:tl.constexpr,BLOCK:tl.constexpr):
    row=tl.program_id(0); columns=tl.arange(0,BLOCK)
    value=tl.load(X+row*N+columns,columns<N,0)+tl.load(R+row*N+columns,columns<N,0)
    weight=tl.load(W+columns,columns<N,0); gradient=tl.load(G+row*N+columns,columns<N,0)
    inverse=tl.load(INV+row)
    weighted=gradient*weight
    correction=tl.sum(weighted*value,0)/N
    dx=inverse*weighted-value*inverse*inverse*inverse*correction
    tl.store(DX+row*N+columns,dx,columns<N)
    tl.store(DWP+row*N+columns,gradient*value*inverse,columns<N)


class FusedRMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,residual,weight):
        if x.ndim!=2 or residual.shape!=x.shape or weight.shape!=(x.shape[1],):
            raise ValueError('requires matching 2D inputs and 1D weight')
        if any(not z.is_cuda or z.device!=x.device or z.dtype!=torch.float32 or not z.is_contiguous() for z in (x,residual,weight)):
            raise ValueError('requires contiguous CUDA float32')
        m,n=x.shape
        if not 1<=n<=4096 or m<1: raise ValueError('unsupported shape')
        output=torch.empty_like(x); inverse=torch.empty(m,device=x.device,dtype=torch.float32)
        forward_kernel[(m,)](x,residual,weight,output,inverse,n,1e-6,triton.next_power_of_2(n))
        ctx.save_for_backward(x,residual,weight,inverse)
        return output
    @staticmethod
    @once_differentiable
    def backward(ctx,gradient):
        x,residual,weight,inverse=ctx.saved_tensors
        m,n=x.shape; gradient=gradient.contiguous()
        dx=torch.empty_like(x); partial=torch.empty_like(x)
        backward_kernel[(m,)](x,residual,weight,inverse,gradient,dx,partial,n,triton.next_power_of_2(n))
        dw=partial.sum(dim=0)
        return dx,dx,dw


def reference(x,residual,weight):
    return torch.nn.functional.rms_norm(x+residual,(x.shape[1],),weight,eps=1e-6)


def validate():
    torch.manual_seed(440)
    for m,n in ((1,1),(3,33),(4,256)):
        x=torch.randn(m,n,device='cuda',requires_grad=True)
        r=torch.randn_like(x,requires_grad=True); w=torch.randn(n,device='cuda',requires_grad=True)
        for zero in (False,True):
            xx=(torch.zeros_like(x) if zero else x.detach()).requires_grad_(True)
            rr=(torch.zeros_like(r) if zero else r.detach()).requires_grad_(True)
            actual=FusedRMS.apply(xx,rr,w); expected=reference(xx,rr,w)
            g=torch.randn_like(actual)
            a=torch.autograd.grad(actual,(xx,rr,w),g)
            b=torch.autograd.grad(expected,(xx,rr,w),g)
            torch.testing.assert_close(actual,expected,rtol=1e-4,atol=3e-5)
            for left,right in zip(a,b): torch.testing.assert_close(left,right,rtol=1e-4,atol=3e-5)
    inputs=(torch.randn(2,8,device='cuda',requires_grad=True),torch.randn(2,8,device='cuda',requires_grad=True),
            torch.randn(8,device='cuda',requires_grad=True))
    assert torch.autograd.gradcheck(FusedRMS.apply,inputs,eps=1e-3,atol=2e-3,rtol=2e-2)
    print('forward and dx/dresidual/dweight: N=1/33/256, random/zero; FP32 finite-difference gradcheck passed')


class Model(torch.nn.Module):
    def __init__(self,fused):
        super().__init__(); self.fused=fused
        self.projection=torch.nn.Linear(256,256); self.weight=torch.nn.Parameter(torch.ones(256))
        self.output=torch.nn.Linear(256,256)
    def forward(self,x):
        h=self.projection(x)
        h=FusedRMS.apply(h,x,self.weight) if self.fused else reference(h,x,self.weight)
        return self.output(torch.nn.functional.gelu(h))


def benchmark(fused):
    torch.manual_seed(44)
    model=Model(fused).cuda(); x=torch.randn(512,256,device='cuda'); target=torch.randn_like(x)
    optimizer=torch.optim.SGD(model.parameters(),lr=1e-3,foreach=False)
    def step(verify=False):
        optimizer.zero_grad(set_to_none=True)
        output=model(x); loss=(output-target).square().mean(); loss.backward()
        if verify:
            checked=(output.detach().cpu(),torch.cat([p.grad.flatten() for p in model.parameters()]).detach().cpu())
        optimizer.step()
        if verify: return checked+(torch.cat([p.detach().flatten() for p in model.parameters()]).cpu(),)
    checked=step(True)
    for _ in range(10): step()
    times=[]
    for _ in range(5):
        torch.cuda.synchronize(); begin=time.perf_counter()
        for _ in range(30): step()
        torch.cuda.synchronize(); times.append((time.perf_counter()-begin)*1000/30)
    median=statistics.median(times)
    print(f'full model train step fused={fused}: median wall ms={median:.4f}')
    return checked,median


def main():
    torch.backends.cuda.matmul.allow_tf32=False
    print(f'torch={torch.__version__}, triton={triton.__version__}, GPU={torch.cuda.get_device_name(0)}')
    validate()
    truth,t0=benchmark(False); actual,t1=benchmark(True)
    for a,b in zip(actual,truth): torch.testing.assert_close(a,b,rtol=1e-3,atol=1e-5)
    print(f'model output/gradient/one SGD update match; baseline/fused ratio={t0/t1:.3f}')
    print('基线为PyTorch residual+F.rms_norm；双方均eager、FP32、一阶训练。无compile/AMP/多GPU或长期质量结论。')


if __name__=='__main__': main()
