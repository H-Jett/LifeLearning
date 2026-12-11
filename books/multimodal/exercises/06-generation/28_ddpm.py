"""DDPM解析验证与真实GPU四模式2D数据训练/采样；不是图像生成质量复现。"""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def schedules(steps=100,dtype=torch.float32):
    beta=torch.cat([torch.zeros(1,dtype=dtype),torch.linspace(.0001,.12,steps,dtype=dtype)])
    alpha=1-beta; bar=alpha.cumprod(0)
    return beta,alpha,bar


class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(10,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,2))
    def forward(self,x,t):
        phase=(t.float()/100)[:,None]*torch.tensor([1.,2.,4.,8.],device=x.device)[None,:]*torch.pi
        return self.net(torch.cat([x,phase.sin(),phase.cos()],-1))


def data(count,device):
    centers=torch.tensor([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]],device=device)
    return centers[torch.randint(0,4,(count,),device=device)]+.15*torch.randn(count,2,device=device)


@torch.inference_mode()
def sample(model,beta,alpha,bar,count=4000):
    g=torch.Generator(device='cuda').manual_seed(280)
    x=torch.randn(count,2,device='cuda',generator=g)
    for t in range(100,0,-1):
        predicted=model(x,torch.full((count,),t,device='cuda',dtype=torch.long))
        mean=(x-beta[t]/(1-bar[t]).sqrt()*predicted)/alpha[t].sqrt()
        variance=beta[t]*(1-bar[t-1])/(1-bar[t])
        noise=torch.randn(x.shape,device=x.device,generator=g) if t>1 else torch.zeros_like(x)
        x=mean+variance.sqrt()*noise
    assert torch.isfinite(x).all()
    return x


def metrics(x):
    centers=torch.tensor([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]],device=x.device)
    distance=((x[:,None]-centers[None,:])**2).sum(-1).sqrt()
    best,index=distance.min(-1)
    return best.mean().item(),(best<.4).float().mean().item(),torch.bincount(index,minlength=4).float().div(len(x)).tolist()


def analytic():
    torch.manual_seed(28); beta,alpha,bar=schedules(dtype=torch.float64)
    x0=torch.tensor([.3,-.4],dtype=torch.float64)
    t=20; samples=100000
    trajectory=x0.expand(samples,2).clone()
    for step in range(1,t+1): trajectory=alpha[step].sqrt()*trajectory+beta[step].sqrt()*torch.randn_like(trajectory)
    mean=bar[t].sqrt()*x0; variance=1-bar[t]
    assert (trajectory.mean(0)-mean).abs().max()<.01 and (trajectory.var(0)-variance).abs().max()<.01
    print(f'forward t={t}: expected_mean={mean.tolist()}, empirical_mean={trajectory.mean(0).tolist()}, expected_variance={variance.item():.6f}, empirical_variance={trajectory.var(0).tolist()}')
    xt=torch.tensor([.7,-.2],dtype=torch.float64)
    post_var=beta[t]*(1-bar[t-1])/(1-bar[t])
    post_mean=beta[t]*bar[t-1].sqrt()/(1-bar[t])*x0+(1-bar[t-1])*alpha[t].sqrt()/(1-bar[t])*xt
    precision=1/(1-bar[t-1])+alpha[t]/beta[t]
    independent=(bar[t-1].sqrt()*x0/(1-bar[t-1])+alpha[t].sqrt()*xt/beta[t])/precision
    assert (post_mean-independent).abs().max()<1e-12 and abs(post_var.item()-1/precision.item())<1e-12
    true_epsilon=(xt-bar[t].sqrt()*x0)/(1-bar[t]).sqrt()
    eps_mean=(xt-beta[t]/(1-bar[t]).sqrt()*true_epsilon)/alpha[t].sqrt()
    print(f'posterior mean vs Gaussian precision max_error={(post_mean-independent).abs().max().item():.3e}, epsilon_form_error={(eps_mean-post_mean).abs().max().item():.3e}, posterior_variance={post_var.item():.6f}; true_epsilon uses known x0, not a learned predictor')
    assert (eps_mean-post_mean).abs().max()<1e-12


def main():
    torch.set_num_threads(1); analytic(); torch.manual_seed(28)
    beta,alpha,bar=[t.cuda() for t in schedules()]
    model=Denoiser().cuda(); optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    heldout=data(4096,'cuda'); times=torch.randint(1,101,(4096,),device='cuda')
    noise=torch.randn_like(heldout); noised=bar[times,None].sqrt()*heldout+(1-bar[times,None]).sqrt()*noise
    with torch.no_grad(): before=F.mse_loss(model(noised,times),noise).item()
    untrained=sample(model,beta,alpha,bar)
    history=[]
    for step in range(2500):
        x=data(256,'cuda'); t=torch.randint(1,101,(256,),device='cuda'); eps=torch.randn_like(x)
        xt=bar[t,None].sqrt()*x+(1-bar[t,None]).sqrt()*eps
        optimizer.zero_grad(set_to_none=True); loss=F.mse_loss(model(xt,t),eps)
        loss.backward(); optimizer.step()
        if step%100==0: history.append([step,loss.detach().item()])
    with torch.no_grad(): after=F.mse_loss(model(noised,times),noise).item()
    trained=sample(model,beta,alpha,bar); reference=data(4000,'cuda')
    print(f'actual GPU={torch.cuda.get_device_name()}, torch={torch.__version__}; FP32 2D MLP, T=100, alpha_bar_T={bar[-1].item():.6f}, steps=2500, batch=256, Adam=.001')
    print(f'fixed heldout noise MSE before={before:.6f}, after={after:.6f}')
    for name,values in [('real_reference',reference),('untrained_sample',untrained),('trained_sample',trained)]:
        distance,inside,occupancy=metrics(values)
        print(f'{name}: nearest_center_distance_mean={distance:.6f}, within_radius_.4_fraction={inside:.6f}, nearest_mode_fractions={occupancy}')
    assert after<before and metrics(trained)[1]>.65
    path=Path('.exercise-artifacts'); path.mkdir(exist_ok=True)
    np.savez(path/'mm28_samples.npz',reference=reference.cpu().numpy(),untrained=untrained.cpu().numpy(),trained=trained.cpu().numpy(),history=np.array(history))
    print('样本保存到.exercise-artifacts/mm28_samples.npz供绘图；四模式二维数据不是自然图片，没有FID/文字条件/图像质量复现。')


if __name__=='__main__': main()
