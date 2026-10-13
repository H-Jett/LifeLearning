"""解析1D CFG采样和随机zero-conv/LoRA梯度；不运行真实图像编辑。"""
import torch
from torch import nn
from torch.nn import functional as F


def cfg():
    torch.manual_seed(31); dtype=torch.float64; count=20000
    beta=torch.cat([torch.zeros(1,dtype=dtype),torch.linspace(.0001,.1,200,dtype=dtype)])
    bar=(1-beta).cumprod(0); initial=torch.randn(count,dtype=dtype)
    means=torch.tensor([-1.,1.],dtype=dtype); std=.25
    for strength in [0.,1.,3.,7.]:
        x=initial.clone()
        for t in range(200,0,-1):
            variance=bar[t]*std**2+1-bar[t]
            centered=x[:,None]-bar[t].sqrt()*means
            weights=(-centered.square()/(2*variance)).softmax(-1)
            eps_by_class=(1-bar[t]).sqrt()/variance*centered
            unconditional=(weights*eps_by_class).sum(-1)
            conditional=eps_by_class[:,1]
            eps=unconditional+strength*(conditional-unconditional)
            x0=(x-(1-bar[t]).sqrt()*eps)/bar[t].sqrt()
            x=bar[t-1].sqrt()*x0+(1-bar[t-1]).sqrt()*eps  # DDIM eta=0, adjacent grid
        assert torch.isfinite(x).all()
        print(f'analytic CFG w={strength:g}, condition=positive-class: mean={x.mean().item():.6f}, std={x.std().item():.6f}, positive_fraction={(x>0).float().mean().item():.6f}, within_positive_center_radius_.5={(abs(x-1)<.5).float().mean().item():.6f}')
    print('条件分布真实mean=1,std=.25；CFG采样场为已知Gaussian混合的解析式，不是训练好的图像网络。')


def adapters():
    torch.manual_seed(31); base=nn.Linear(8,8).double().requires_grad_(False)
    trunk=nn.Linear(4,8).double(); zero=nn.Linear(8,8).double()
    nn.init.zeros_(zero.weight); nn.init.zeros_(zero.bias)
    x=torch.randn(3,8,dtype=torch.float64); c=torch.randn(3,4,dtype=torch.float64); target=torch.randn_like(x)
    before=base.weight.detach().clone()
    out=base(x)+zero(trunk(c).tanh()); identity=(out-base(x)).abs().max().item()
    F.mse_loss(out,target).backward()
    first=trunk.weight.grad.norm().item(); gate=zero.weight.grad.norm().item()
    assert identity==0 and first==0 and gate>0 and base.weight.grad is None
    print(f'toy zero-projection control: base_output_error={identity}, initial_trunk_grad={first}, zero_projection_grad={gate:.6f}')
    torch.optim.SGD(list(trunk.parameters())+list(zero.parameters()),lr=.1).step()
    trunk.zero_grad(set_to_none=True); zero.zero_grad(set_to_none=True)
    F.mse_loss(base(x)+zero(trunk(c).tanh()),target).backward()
    later=trunk.weight.grad.norm().item(); assert later>0 and torch.equal(before,base.weight)
    print(f'after one projection update: trunk_grad={later:.6f}, frozen_base_unchanged=True; not complete ControlNet')
    a=nn.Parameter(torch.randn(2,8,dtype=torch.float64)*.02); b=nn.Parameter(torch.zeros(8,2,dtype=torch.float64))
    adapted=base(x)+(x@a.T)@b.T
    F.mse_loss(adapted,target).backward()
    assert a.grad.norm()==0 and b.grad.norm()>0
    print(f'LoRA B=0 initialization: A_grad_norm={a.grad.norm().item()}, B_grad_norm={b.grad.norm().item():.6f}, adapter_params={a.numel()+b.numel()} vs full_weight={base.weight.numel()}')


def main():
    torch.set_num_threads(1); cfg(); adapters()
    print('编辑强度/掩码/VAE/文本条件未复现；没有ControlNet或LoRA图像训练、真实图片美观/约束指标或推理加速数据。')


if __name__=='__main__': main()
