"""独立有限和、分段导数和解析SGD评分。"""
import argparse
import importlib.util
from pathlib import Path
import sys
import numpy as np
import torch


def load(path):
    spec=importlib.util.spec_from_file_location('reader',path); r=importlib.util.module_from_spec(spec); spec.loader.exec_module(r); return r


def check_gae(r):
    rewards=torch.tensor([1.,2.,3.,4.],dtype=torch.float64)
    values=torch.tensor([.5,.6,.7,.8],dtype=torch.float64,requires_grad=True)
    next_values=torch.tensor([.6,5.,.8,0.],dtype=torch.float64)
    terminated=torch.tensor([False,False,False,True]); ended=torch.tensor([False,True,False,True])
    for lam in (0.,.95,1.):
        d=np.array([1.04,5.9,3.02,3.2]); expected=[]
        for t in range(4):
            total=0.
            for k in range(t,4):
                total+=(.9*lam)**(k-t)*d[k]
                if ended[k]: break
            expected.append(total)
        a,target=r.gae(rewards,values,next_values,terminated,ended,.9,lam)
        torch.testing.assert_close(a,torch.tensor(expected,dtype=values.dtype))
        torch.testing.assert_close(target,a+values.detach())
        assert not a.requires_grad and not target.requires_grad


def check_boundary(r):
    for terminal in (True,False):
        args=[torch.tensor([x],dtype=torch.float64) for x in (2.,.6,5.)]
        a,target=r.gae(*args,torch.tensor([terminal]),torch.tensor([True]),.9,.95)
        expected=2. if terminal else 6.5
        assert abs(target.item()-expected)<1e-12


def fixture(r,masked):
    ratio=torch.tensor([[.5,.9,1.1,1.5],[.5,.9,1.1,1.5]],dtype=torch.float64)
    new=ratio.log().requires_grad_(); old=torch.zeros_like(new,requires_grad=True)
    advantage=torch.tensor([[1.]*4,[-1.]*4],dtype=torch.float64,requires_grad=True)
    mask=torch.ones_like(new,dtype=torch.bool)
    if masked: mask[0,0]=False; mask[1,3]=False
    loss=r.clip_loss(new,old,advantage,mask,.2)
    # 正优势超过上界、负优势低于下界进入常数分支。
    active=((advantage>0)&(ratio<1.2))|((advantage<0)&(ratio>.8))
    selected=torch.where(active,ratio*advantage,torch.where(advantage>0,1.2*advantage,.8*advantage))
    expected=-selected.detach()[mask].mean()
    torch.testing.assert_close(loss,expected)
    grads=torch.autograd.grad(loss,(new,old,advantage),allow_unused=True)
    want=-ratio*advantage.detach()*active*mask/mask.sum()
    torch.testing.assert_close(grads[0],want)
    assert all(x is None or x.abs().sum()==0 for x in grads[1:])
    if masked:
        try: r.clip_loss(new,old,advantage,torch.zeros_like(mask),.2)
        except ValueError: pass
        else: raise AssertionError('empty mask must fail')


def check_loss(r): fixture(r,False); fixture(r,True)


def check_step(r):
    theta=torch.nn.Parameter(torch.tensor(0.,dtype=torch.float64)); theta.grad=torch.full_like(theta,100.)
    actions=torch.tensor([0.,1.,1.],dtype=torch.float64); old=torch.full((3,),-np.log(2),dtype=torch.float64)
    advantage=torch.tensor([-1.,1.,2.],dtype=torch.float64); mask=torch.tensor([True,True,False])
    loss=r.ppo_step(theta,actions,old,advantage,mask,.2,.2)
    assert abs(loss)<1e-12 and abs(theta.item()-.1)<1e-12


def score(r):
    torch.set_num_threads(1); total=0
    for name,fn in [('GAE finite sums',check_gae),('termination/truncation',check_boundary),('clip gradients/mask/detach',check_loss),('one SGD',check_step)]:
        try: fn(r)
        except Exception as e: print(f'❌ {name}: {type(e).__name__}: {e}')
        else: total+=25; print(f'✅ {name}:25/25')
    print(f'Score:{total}/100'); return 0 if total==100 else 1


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--solution',default=str(Path(__file__).with_name('ppo.py')))
    args=p.parse_args(); sys.exit(score(load(args.solution)))
