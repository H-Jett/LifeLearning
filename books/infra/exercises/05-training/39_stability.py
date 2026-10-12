"""CPU：全局范数裁剪、非有限梯度拦截、异常反向与同配置复现。"""
import torch


def parameters():
    p=torch.nn.Parameter(torch.tensor([0.])); q=torch.nn.Parameter(torch.tensor([0.]))
    p.grad=torch.tensor([3.]); q.grad=torch.tensor([4.])
    return p,q


def replay(seed):
    torch.manual_seed(seed)
    model=torch.nn.Sequential(torch.nn.Linear(3,8),torch.nn.Dropout(0.3),torch.nn.Linear(8,1))
    optimizer=torch.optim.Adam(model.parameters(),lr=0.01)
    losses=[]
    for _ in range(4):
        x=torch.randn(5,3); target=torch.randn(5,1)
        optimizer.zero_grad(set_to_none=True)
        loss=(model(x)-target).square().mean(); loss.backward(); optimizer.step()
        losses.append(loss.item())
    return losses,torch.cat([p.detach().flatten() for p in model.parameters()])


class BadBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x): return x.clone()
    @staticmethod
    def backward(ctx,gradient): return gradient*float('nan')


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    p,q=parameters()
    before=torch.nn.utils.clip_grad_norm_([p,q],1.0,error_if_nonfinite=True)
    after=torch.cat([p.grad,q.grad]).norm()
    torch.testing.assert_close(before,torch.tensor(5.))
    torch.testing.assert_close(after,torch.tensor(1.),rtol=1e-6,atol=1e-6)
    print(f'global clip: returned preclip_norm={before.item():.6f}, after_norm={after.item():.6f}')
    p,q=parameters()
    for parameter in (p,q): torch.nn.utils.clip_grad_norm_([parameter],1.0)
    separate=torch.cat([p.grad,q.grad]).norm().item()
    assert separate>1.4
    print(f'per-parameter clip is different: combined_norm={separate:.6f}')
    p,q=parameters(); p.grad.mul_(10); q.grad.mul_(10)
    torch.nn.utils.clip_grad_norm_([p,q],1.0)
    p.grad.div_(10); q.grad.div_(10)
    print(f'wrong clip-before-unscale, scale=10: final_norm={torch.cat([p.grad,q.grad]).norm().item():.6f}, desired=1')
    parameter=torch.nn.Parameter(torch.tensor([1.]))
    optimizer=torch.optim.SGD([parameter],lr=0.1)
    parameter.grad=torch.tensor([float('nan')])
    preserved=parameter.detach().clone()
    try:
        torch.nn.utils.clip_grad_norm_([parameter],1.0,error_if_nonfinite=True)
    except RuntimeError:
        print('non-finite norm rejected; optimizer.step was not called')
    else: raise AssertionError('NaN should be rejected')
    torch.testing.assert_close(parameter,preserved,rtol=0,atol=0)
    try:
        with torch.autograd.detect_anomaly(check_nan=True):
            BadBackward.apply(parameter).sum().backward()
    except RuntimeError as error:
        assert 'returned nan' in str(error)
        print('anomaly detection caught intentionally bad backward despite finite forward')
    else: raise AssertionError('bad backward should fail')
    a,b=replay(39),replay(39)
    assert a[0]==b[0]; torch.testing.assert_close(a[1],b[1],rtol=0,atol=0)
    c=replay(40); assert c[0]!=a[0]
    print('same CPU seed/config: 4-step losses and final weights match exactly; changed seed differs')
    print('仅 CPU 功能和同版本复现；无 GPU 跨版本确定性、真实 loss spike 或长期稳定性结论。')


if __name__=='__main__': main()
