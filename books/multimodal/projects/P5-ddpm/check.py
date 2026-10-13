"""解析真源+真实小图片DDPM训练与采样评分，不下载数据/权重。"""
import argparse
import copy
import importlib.util
import os
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def load(path):
    spec=importlib.util.spec_from_file_location('reader_ddpm',path)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module


def close(a,b): torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)


def check_schedule(reader):
    b,a,bar=reader.schedule(8,.001,.1)
    expected=np.r_[0.,np.linspace(.001,.1,8)]
    assert b.dtype==a.dtype==bar.dtype==torch.float64 and b.device.type=='cpu'
    close(b,torch.from_numpy(expected)); close(a,torch.from_numpy(1-expected))
    close(bar,torch.from_numpy(np.cumprod(1-expected)))
    for args in [(0,.01,.1),(2,0.,.1),(2,.2,.1),(2,.1,1.)]:
        try: reader.schedule(*args)
        except ValueError: pass
        else: raise AssertionError('invalid schedule must fail')


def check_forward(reader):
    torch.manual_seed(50)
    x=torch.randn(2,1,3,4,dtype=torch.float64,requires_grad=True); noise=torch.randn_like(x)
    bar=torch.tensor([1.,.9,.6,.2],dtype=torch.float64); t=torch.tensor([1,3])
    got=reader.q_sample(x,t,noise,bar)
    ref=torch.stack([bar[i].sqrt()*row+(1-bar[i]).sqrt()*eps for i,row,eps in zip(t,x,noise)])
    close(got,ref)
    expected_grad=torch.stack([torch.full_like(row,bar[i].sqrt()) for i,row in zip(t,x)])
    close(torch.autograd.grad(got.sum(),x)[0],expected_grad)


def constants(steps=100,dtype=torch.float64):
    b=torch.cat([torch.zeros(1,dtype=dtype),torch.linspace(.0001,.12,steps,dtype=dtype)])
    a=1-b; return b,a,a.cumprod(0)


def check_reverse(reader):
    torch.manual_seed(51); b,a,bar=constants()
    x0=torch.randn(2,1,3,4,dtype=torch.float64); xt=torch.randn_like(x0); noise=torch.randn_like(x0)
    for t in [1,15,100]:
        eps=(xt-bar[t].sqrt()*x0)/(1-bar[t]).sqrt()
        c0=bar[t-1].sqrt()*b[t]/(1-bar[t]); ct=a[t].sqrt()*(1-bar[t-1])/(1-bar[t])
        var=b[t]*(1-bar[t-1])/(1-bar[t])
        ref=c0*x0+ct*xt+(var.sqrt()*noise if t>1 else 0)
        close(reader.ddpm_step(xt,t,eps,b,a,bar,noise),ref)
    close(reader.ddpm_step(xt,1,eps,b,a,bar,noise),reader.ddpm_step(xt,1,eps,b,a,bar,noise*100))


class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(72,256),nn.SiLU(),nn.Linear(256,256),nn.SiLU(),nn.Linear(256,64))
    def forward(self,x,t):
        phase=(t.to(x.dtype)/100)[:,None]*torch.tensor([1.,2.,4.,8.],device=x.device,dtype=x.dtype)[None,:]*torch.pi
        return self.net(torch.cat([x.flatten(1),phase.sin(),phase.cos()],1)).reshape_as(x)


def check_update(reader):
    torch.set_num_threads(1); torch.manual_seed(52)
    model=Denoiser().double(); reference=copy.deepcopy(model)
    images=torch.randn(12,1,8,8,dtype=torch.float64); b,a,bar=constants()
    state=torch.random.get_rng_state()
    index=torch.randint(len(images),(128,)); t=torch.randint(1,101,(128,)); x=images[index]; noise=torch.randn_like(x)
    shape=(-1,1,1,1); xt=bar[t].sqrt().reshape(shape)*x+(1-bar[t]).sqrt().reshape(shape)*noise
    optimizer=torch.optim.Adam(reference.parameters(),lr=.001)
    optimizer.zero_grad(set_to_none=True); loss=F.mse_loss(reference(xt,t),noise); loss.backward(); optimizer.step()
    torch.random.set_rng_state(state)
    history=reader.train(model,images,b,a,bar,1,.001)
    assert len(history)==1 and abs(history[0]-loss.detach().item())<1e-6
    for p,q in zip(model.parameters(),reference.parameters()): close(p,q)


def prototypes():
    p=torch.full((4,1,8,8),-1.)
    p[0,:,:,0:4]=1.; p[1,:,0:4,:]=1.
    p[2,0]=(torch.arange(8)[:,None]+torch.arange(8)[None,:]).remainder(2)*2-1
    p[3,:,0,:]=1.; p[3,:,-1,:]=1.; p[3,:,:,0]=1.; p[3,:,:,-1]=1.
    return p


@torch.inference_mode()
def sample(reader,model,b,a,bar):
    model.eval(); torch.manual_seed(530)
    x=torch.randn(256,1,8,8,device=next(model.parameters()).device)
    for t in range(100,0,-1):
        eps=model(x,torch.full((len(x),),t,device=x.device,dtype=torch.long))
        noise=torch.randn_like(x) if t>1 else torch.zeros_like(x)
        x=reader.ddpm_step(x,t,eps,b,a,bar,noise)
    assert torch.isfinite(x).all(); return x


def check_learning(reader):
    torch.set_num_threads(1); torch.manual_seed(53)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    proto=prototypes().to(device)
    images=proto.repeat_interleave(16,0)+.02*torch.randn(64,1,8,8,device=device)
    b,a,bar=[v.to(device=device,dtype=torch.float32) for v in constants()]
    model=Denoiser().to(device)
    history=reader.train(model,images,b,a,bar,4000,.001)
    assert len(history)==4000 and all(np.isfinite(history))
    generated=sample(reader,model,b,a,bar)
    mse=(generated[:,None]-proto[None,:]).square().mean((2,3,4)); nearest,mode=mse.min(1)
    within=(nearest<.2).float().mean().item(); counts=torch.bincount(mode,minlength=4).tolist()
    print(f'    actual device={device}, steps=4000: first_loss={history[0]:.6f}, last_loss={history[-1]:.6f}, mean_nearest_prototype_MSE={nearest.mean().item():.6f}, fraction_MSE_below_.2={within:.6f}, mode_counts={counts}')
    assert within>.7 and min(counts)>=12
    if os.environ.get('MM_P5_SAVE_PREVIEW')=='1':
        path=Path(__file__).resolve().parents[2]/'.exercise-artifacts'; path.mkdir(exist_ok=True)
        np.savez(path/'p5_samples.npz',prototypes=proto.cpu().numpy(),generated=generated.cpu().numpy())
        print('    saved .exercise-artifacts/p5_samples.npz; controlled patterns, not natural image quality')


def score(reader):
    total=0
    for name,check in [('schedule',check_schedule),('q_sample/gradient',check_forward),('reverse/last-noise',check_reverse),
                        ('one Adam update',check_update),('actual pattern training/sampling',check_learning)]:
        try: check(reader)
        except Exception as error: print(f'❌ {name}: {type(error).__name__}: {error}')
        else: total+=20; print(f'✅ {name}: 20/20')
    print(f'Score: {total}/100'); return 0 if total==100 else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--solution',default=str(Path(__file__).with_name('ddpm.py')))
    args=parser.parse_args(); sys.exit(score(load(args.solution)))
