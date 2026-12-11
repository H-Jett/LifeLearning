"""解析Gaussian denoiser/velocity比较步长误差；没有学出的图像网络或速度结论。"""
import torch


def main():
    torch.set_num_threads(1); torch.manual_seed(29)
    dtype=torch.float64; count=40000
    standard=torch.randn(count,2,dtype=dtype); sigma=torch.tensor([.5,2.],dtype=dtype)
    beta=torch.cat([torch.zeros(1,dtype=dtype),torch.linspace(.0001,.02,1000,dtype=dtype)])
    bar=(1-beta).cumprod(0)
    print(f'CPU float64 analytic Gaussian, samples={count}, target_std={sigma.tolist()}, alpha_bar_T={bar[-1].item():.8f}; same initial noise for all runs')
    for eta in [0.,1.]:
        for nfe in [1000,100,20,5,1]:
            times=torch.linspace(1000,1,nfe).round().long().tolist()
            assert len(set(times))==nfe
            x=standard.clone(); generator=torch.Generator().manual_seed(290)
            for index,t in enumerate(times):
                s=times[index+1] if index+1<len(times) else 0
                variance=bar[t]*sigma.square()+1-bar[t]
                # E[epsilon|x_t]，是已知目标分布的解析条件均值，不读取某个真实x0。
                epsilon=(1-bar[t]).sqrt()/variance*x
                x0=(x-(1-bar[t]).sqrt()*epsilon)/bar[t].sqrt()
                stochastic_variance=eta**2*(1-bar[s])/(1-bar[t])*(1-bar[t]/bar[s])
                direction=(1-bar[s]-stochastic_variance).clamp_min(0).sqrt()*epsilon
                noise=torch.randn(x.shape,dtype=dtype,generator=generator) if s>0 and eta>0 else torch.zeros_like(x)
                x=bar[s].sqrt()*x0+direction+stochastic_variance.clamp_min(0).sqrt()*noise
            std=x.std(0); rel=((std-sigma).abs()/sigma).max().item()
            print(f'DDIM analytic eta={eta:g}, NFE={nfe}: empirical_std={std.tolist()}, max_relative_std_error={rel:.6f}')
    # Flow Matching：独立Gaussian端点的线性插值，解析E[x1-x0|x_t]。
    # 这里t=0噪声、t=1数据，和上方离散扩散时间方向相反。
    for nfe in [1000,100,20,5,1]:
        x=standard.clone(); dt=1/nfe
        for step in range(nfe):
            t=step/nfe; var=(1-t)**2+t*t*sigma.square()
            velocity=(t*sigma.square()-(1-t))/var*x
            x=x+dt*velocity
        std=x.std(0); rel=((std-sigma).abs()/sigma).max().item()
        print(f'Flow analytic independent-endpoint path + Euler NFE={nfe}: empirical_std={std.tolist()}, max_relative_std_error={rel:.6f}')
        assert torch.isfinite(x).all()
    print('NFE按每次解析场调用计，不含CFG双条件/额外网络；未训练Flow Matching/蒸馏/Consistency网络，未测真实图像质量或计算时延。')
    print('一维边缘std只是受限诊断；终端先验有小近似偏差，有限样本也有统计误差，不能当精确密度复现。')


if __name__=='__main__': main()
