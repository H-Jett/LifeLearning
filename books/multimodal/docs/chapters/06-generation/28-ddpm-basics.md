# 第28章 · 扩散基础：加噪、目标与反向采样

扩散训练时知道干净数据和加入的噪声；生成时只有当前带噪状态，必须用学到的预测走回数据分布。把这两种条件混在一起，很容易用已知答案完成“去噪”，却误称模型学会了生成。

## 28.1 前向过程有闭式采样

定义`beta_t`在0和1之间，`alpha_t=1-beta_t`，`alpha_bar_t=alpha_1 × ... × alpha_t`，并令`alpha_bar_0=1`。一步前向为：

```text
x_t = sqrt(alpha_t) * x_(t-1) + sqrt(beta_t) * z_t
z_t ~ N(0,I)，各步独立
```

递推展开后，干净信号系数为`sqrt(alpha_bar_t)`。独立高斯噪声项的方差递推为`alpha_t × (1-alpha_bar_(t-1)) + beta_t = 1-alpha_bar_t`，所以：

```text
x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1-alpha_bar_t) * epsilon
epsilon ~ N(0,I)
```

训练可以直接抽任意t构造x_t，无需真的跑完前t步。`alpha_t`是单步保留比例，`alpha_bar_t`是累计比例，二者不能替换。信噪比可写`alpha_bar_t/(1-alpha_bar_t)`，schedule和数据尺度共同决定模型在各t看到的难度。

实测固定`x_0=[.3,-.4]`，真实逐步加噪20次、100000个轨迹：期望均值约`[.266880,-.355840]`，经验均值`[.266699,-.354816]`；理论方差.208613，经验两个维度.209039/.210431。误差是有限采样偏差。

## 28.2 已知x_0时的高斯后验

训练数据中的x_0已知，`q(x_(t-1)|x_t,x_0)`可解析计算。以本章下标约定：

```text
posterior_var_t = beta_t * (1-alpha_bar_(t-1)) / (1-alpha_bar_t)
c0 = beta_t * sqrt(alpha_bar_(t-1)) / (1-alpha_bar_t)
ct = sqrt(alpha_t) * (1-alpha_bar_(t-1)) / (1-alpha_bar_t)
posterior_mean = c0*x_0 + ct*x_t
```

可以独立核对：先验`x_(t-1)|x_0`的方差为`1-alpha_bar_(t-1)`，观测`x_t|x_(t-1)`的噪声方差为beta_t。将高斯的二次项配方，后验精度为`1/(1-alpha_bar_(t-1)) + alpha_t/beta_t`，再取倒数和相应加权均值。

练习从一开始用FP64构造schedule，与这个精度推导比较，均值误差`1.110e−16`；t=20的后验方差.021037。先用FP32计算累计量再cast到FP64，不会恢复已经丢掉的精度，不能拿它要求FP64级代数误差。

这个后验**条件里有x_0**。生成时不知道x_0，无条件反向分布一般并不由这一个已知x_0的高斯表示；网络和有限步高斯采样是近似建模，不能把解析后验检查称为生成模型的质量证明。

## 28.3 用预测噪声参数化均值

训练时epsilon是我们自己抽的，模型输入只有x_t和t，目标为预测epsilon：

```text
L_simple = E[ mean((epsilon - epsilon_theta(x_t,t))^2) ]
predicted_x0 = (x_t - sqrt(1-alpha_bar_t)*epsilon_theta) / sqrt(alpha_bar_t)
mu_theta = (x_t - beta_t/sqrt(1-alpha_bar_t)*epsilon_theta) / sqrt(alpha_t)
```

这是DDPM简化噪声MSE目标，不能直接称为全部变分界的每项及权重。本例对batch和两个坐标取mean，t均匀采样1到T。条件不同、时间权重不同会改变目标，后续也有预测x_0或其他参数化的方案。

将已知x_0反推出的**真实epsilon**代入均值式，与上一节后验均值误差`1.110e−16`。它证明等式，不代表网络已经预测出了真实epsilon。模型只看带噪状态时，原始噪声可能存在条件不确定性，MSE不必降到0；还需直接检查生成分布。

## 28.4 从噪声采样

本例使用`posterior_var_t`作固定方差，从N(0,I)抽x_T，再从T递减到1：

```text
x_(t-1) = mu_theta(x_t,t) + sqrt(posterior_var_t)*z
t>1时 z~N(0,I)；t=1时不加额外噪声
```

网络每步读取**当前**x_t和当前t。训练用的干净样本和epsilon标签不能传进采样器。最后一步的方差按本约定为0；不同方差策略、剪裁、schedule与预测类型必须与实现一起记录。

```mermaid
flowchart LR
    X[干净训练数据x0] --> N[抽t与噪声：直接构造xt]
    N --> M[网络预测epsilon]
    M --> L[噪声MSE更新参数]
    Z[独立标准高斯xT] --> S[递减t：网络均值加采样噪声]
    S --> O[生成样本及分布检验]
```

Diffusers固定版本源码也区分prediction_type、variance_type与clip_sample等设置；本章手写实现，不运行该scheduler，不能声称其默认配置与本例相同。

## 28.5 真机训练：四模式二维数据

数据是四个中心`(±1,±1)`等概率选择，再加标准差.15的独立高斯扰动。MLP输入2维x_t和8维时间sin/cos编码，两层hidden128，输出2维噪声；RTX 5090、FP32、Adam lr=.001、batch256、2500步。

本书为这个小任务设置T=100、beta从.0001线性增到.12，`alpha_bar_T=.001907`。终端仍保留小量信号，N(0,I)是近似初始先验，不是精确等同前向终端分布。这不是原论文CIFAR图像配方。

固定4096个留出干净样本、t与噪声，MSE从1.034532降到.257024。采样前后使用相同初始噪声与过程噪声种子，各4000个样本：

| 分布 | 到最近中心平均距离 | 半径.4内比例 |
|---|---:|---:|
| 独立真实数据参考 | .187413 | 97.300% |
| 未训练网络采样 | 42.077511 | .050% |
| 已训练网络采样 | .205836 | 92.575% |

训练后的最近中心占比分别约24.925%、22.525%、26.725%、25.825%，不是精确四等分；边缘还有过渡样本。这两个指标不足以证明整个密度匹配，但比只看训练loss多验证了模式位置与覆盖。

![第28章保存的真实样本：数据、未训练与已训练DDPM](figures/ch28_ddpm_samples.png)

绘图直接读取保存的真实样本。为统一坐标只显示`[-3,3]²`，各图标出了落在窗口内的比例；未训练样本大多在窗口外，并未通过裁图隐藏为“没有样本”。这是二维数据的训练闭环，不是自然图片、FID或文字生成质量复现。

## 28.6 思考题

1. 为什么训练可以直接生成任意t的带噪样本，而不跑前t步？
2. 已知x_0算出的后验和生成时的反向模型有何区别？
3. 噪声MSE下降后，还应检查采样的什么性质？

> 📖 **参考答案**：[Q1](../../qa/28-ddpm-basics-qa.md#q1) · [Q2](../../qa/28-ddpm-basics-qa.md#q2) · [Q3](../../qa/28-ddpm-basics-qa.md#q3)

## 28.7 参考资料

查阅日期：2026-10-13。公式使用本章明确的1到T下标，实验参数单独定义。

- [DDPM原论文](https://arxiv.org/pdf/2006.11239)与[作者实现](https://github.com/hojonathanho/diffusion/blob/master/diffusion_tf/diffusion_utils.py)：前向、后验、噪声参数化与简化目标；未复现论文图像结果。
- [Diffusers v0.35.1 DDPM scheduler源码](https://github.com/huggingface/diffusers/blob/v0.35.1/src/diffusers/schedulers/scheduling_ddpm.py)：独立实现的参数化/方差与配置分支，仅查阅未运行。

## 附录：代码与真实输出

运行本章后，`python exercises/06-generation/plot_28_ddpm.py`从忽略的中间样本生成图。

<!-- CODE:exercises/06-generation/28_ddpm.py START -->
```python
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
```
<!-- CODE:exercises/06-generation/28_ddpm.py END -->

<!-- OUTPUT:exercises/06-generation/outputs/28_ddpm.txt START -->
```text
forward t=20: expected_mean=[0.26687985958158933, -0.35583981277545246], empirical_mean=[0.266698501181347, -0.3548158347830491], expected_variance=0.208613, empirical_variance=[0.20903941197213669, 0.21043065696966487]
posterior mean vs Gaussian precision max_error=1.110e-16, epsilon_form_error=1.110e-16, posterior_variance=0.021037; true_epsilon uses known x0, not a learned predictor
actual GPU=NVIDIA GeForce RTX 5090, torch=2.8.0a0+5228986c39.nv25.05; FP32 2D MLP, T=100, alpha_bar_T=0.001907, steps=2500, batch=256, Adam=.001
fixed heldout noise MSE before=1.034532, after=0.257024
real_reference: nearest_center_distance_mean=0.187413, within_radius_.4_fraction=0.973000, nearest_mode_fractions=[0.24275001883506775, 0.25300002098083496, 0.25550001859664917, 0.2487500160932541]
untrained_sample: nearest_center_distance_mean=42.077511, within_radius_.4_fraction=0.000500, nearest_mode_fractions=[0.2225000113248825, 0.24575001001358032, 0.24650001525878906, 0.2852500081062317]
trained_sample: nearest_center_distance_mean=0.205836, within_radius_.4_fraction=0.925750, nearest_mode_fractions=[0.24925000965595245, 0.2252500057220459, 0.2672500014305115, 0.25824999809265137]
样本保存到.exercise-artifacts/mm28_samples.npz供绘图；四模式二维数据不是自然图片，没有FID/文字条件/图像质量复现。
```
<!-- OUTPUT:exercises/06-generation/outputs/28_ddpm.txt END -->
