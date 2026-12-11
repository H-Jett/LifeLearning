"""自拟面试练习：strided masked softmax；空有效行约定输出0，不含反向。"""
import torch
import triton
import triton.language as tl


@triton.jit
def kernel(X,M,Y,N:tl.constexpr,XS0:tl.constexpr,XS1:tl.constexpr,
           MS0:tl.constexpr,MS1:tl.constexpr,BLOCK:tl.constexpr):
    row=tl.program_id(0); col=tl.arange(0,BLOCK); inside=col<N
    valid=tl.load(M+row*MS0+col*MS1,inside,other=0).to(tl.int1)
    x=tl.load(X+row*XS0+col*XS1,inside,other=0)
    score=tl.where(valid,x,-float('inf'))
    has_valid=tl.sum(valid.to(tl.int32),0)>0
    maximum=tl.where(has_valid,tl.max(score,0),0.)
    numerator=tl.where(valid,tl.exp(score-maximum),0.)
    denominator=tl.sum(numerator,0)
    result=numerator/tl.where(has_valid,denominator,1.)
    tl.store(Y+row*N+col,result,inside)


def softmax(x,mask):
    if x.ndim!=2 or mask.shape!=x.shape or x.dtype!=torch.float32 or mask.dtype!=torch.bool:
        raise ValueError('require 2D float32 x and same-shape bool mask')
    if not x.is_cuda or mask.device!=x.device or not 1<=x.shape[1]<=2048:
        raise ValueError('require same CUDA device and 1<=N<=2048')
    if any(s<0 for s in (*x.stride(),*mask.stride())):
        raise ValueError('negative strides unsupported')
    # 调用者保证所有输入分数有限；不执行额外GPU同步检查。
    y=torch.empty(x.shape,device=x.device,dtype=x.dtype)
    if x.shape[0]:
        kernel[(x.shape[0],)](x,mask,y,x.shape[1],*x.stride(),*mask.stride(),
                              BLOCK=triton.next_power_of_2(x.shape[1]),num_warps=4)
    return y


def reference(x,mask):
    any_valid=mask.any(1,keepdim=True)
    scores=x.double().masked_fill(~mask,-torch.inf)
    safe=torch.where(any_valid,scores,torch.zeros_like(scores))
    return torch.softmax(safe,1).masked_fill(~mask,0).float()


def main():
    torch.manual_seed(48)
    print(f'GPU={torch.cuda.get_device_name()}; torch={torch.__version__}; triton={triton.__version__}')
    for rows,columns,layout in [(3,1,'contiguous'),(7,33,'slice'),(5,257,'transpose'),
                                (4,2048,'contiguous'),(0,33,'contiguous')]:
        if layout=='slice':
            x=torch.randn(rows,columns*2,device='cuda')[:,::2]
            mask=(torch.rand(rows,columns*2,device='cuda')>.3)[:,::2]
        elif layout=='transpose':
            x=torch.randn(columns,rows,device='cuda').T
            mask=(torch.rand(columns,rows,device='cuda')>.3).T
        else:
            x=torch.randn(rows,columns,device='cuda')
            mask=torch.rand(rows,columns,device='cuda')>.3
        x.mul_(20)
        if rows: mask[0]=False
        before=x.clone(); mask_before=mask.clone()
        y=softmax(x,mask); expected=reference(x,mask)
        torch.testing.assert_close(y,expected,rtol=2e-5,atol=2e-6)
        assert torch.isfinite(y).all() and torch.equal(x,before) and torch.equal(mask,mask_before)
        if rows:
            torch.testing.assert_close(y.sum(1),mask.any(1).float(),rtol=2e-5,atol=2e-6)
            assert not y[0].any()
        error=(y-expected).abs().max().item() if y.numel() else 0.
        print(f'shape={[rows,columns]}, layout={layout}, x_stride={x.stride()}, mask_stride={mask.stride()}, max_error={error:.3e}; finite/row_sum/all-masked/input-unchanged PASS')
    try: softmax(torch.randn(2,4),torch.ones(2,4,dtype=torch.bool))
    except ValueError: print('CPU contract rejection PASS')
    else: raise AssertionError('CPU accepted')
    print('本章自拟规格，不是平台原题提交；仅前向功能验证，无性能排名/反向/NaN或Inf输入支持。')


if __name__=='__main__': main()
