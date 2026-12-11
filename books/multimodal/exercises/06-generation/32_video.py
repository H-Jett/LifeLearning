"""CPU受控运动视频、时间因果卷积及attention预算，不生成真实视频模型。"""
import torch
from torch import nn
from torch.nn import functional as F


def main():
    torch.set_num_threads(1); torch.manual_seed(32); dtype=torch.float64
    clean=torch.zeros(8,8,8,dtype=dtype)
    for t in range(8): clean[t,3,t]=1
    independent=clean+.1*torch.randn_like(clean)
    base_noise=.1*torch.randn(8,8,dtype=dtype)
    coherent=torch.stack([clean[t]+base_noise.roll(t,1) for t in range(8)])
    static=clean[:1].expand_as(clean).clone()
    # roll给受控周期边界运动定义精确warp；不是估计真实光流。
    def report(name,video):
        raw=(video[1:]-video[:-1]).square().mean().item()
        motion=(video[1:]-video[:-1].roll(1,2)).square().mean().item()
        error=(video-clean).square().mean().item()
        columns=video[:,3].argmax(-1)
        trajectory=(columns-torch.arange(8)).abs().double().mean().item()
        print(f'{name}: raw_adjacent_MSE={raw:.6f}, known_warp_MSE={motion:.6f}, reference_MSE={error:.6f}, peak_column_trajectory_MAE={trajectory:.6f}')
        return motion
    report('clean moving point',clean); noisy=report('independent noise',independent)
    stable=report('motion-coherent noise',coherent); report('static first frame repeated',static)
    assert stable<1e-20 and noisy>.01
    smoothed=F.conv3d(F.pad(independent[None,None],(0,0,0,0,1,1),mode='replicate'),
                      torch.ones(1,1,3,1,1,dtype=dtype)/3)[0,0]
    report('temporal mean3, blur baseline',smoothed)

    # 因果卷积机制：只对时间左侧padding，空间仍为对称padding。
    layer=nn.Conv3d(1,2,3,bias=False).double()
    x=torch.randn(1,1,8,8,8,dtype=dtype); changed=x.clone(); changed[:,:,5:]+=10
    causal=lambda tensor:layer(F.pad(tensor,(1,1,1,1,2,0)))
    noncausal=lambda tensor:layer(F.pad(tensor,(1,1,1,1,1,1)))
    causal_error=(causal(x)[:,:,:5]-causal(changed)[:,:,:5]).abs().max().item()
    future_error=(noncausal(x)[:,:,:5]-noncausal(changed)[:,:,:5]).abs().max().item()
    assert causal_error==0 and future_error>1e-6
    print(f'actual Conv3d future perturbation t>=5: causal_prefix_t0_to4_error={causal_error}, symmetric_padding_prefix_error={future_error:.6f}; not full causal VAE')
    # 同一视频token数，比较score条目代理，不等价两种模型。
    t=8; spatial=64
    joint=(t*spatial)**2
    factored=t*spatial**2+spatial*t**2
    print(f'ANALYTICAL attention T={t}, spatial_tokens={spatial}: joint_score_entries={joint}, spatial_then_temporal_entries={factored}; factorized attention changes connectivity, not exact same operator')
    frames=49; spatial_factor=8; temporal_factor=4; h=w=128
    latent_t=1+(frames-1)//temporal_factor; latent_h=h//spatial_factor; latent_w=w//spatial_factor
    print(f'TOY declared first-frame-preserving compression: pixels=[49,128,128], latent_grid=[{latent_t},{latent_h},{latent_w}], positions={latent_t*latent_h*latent_w}; formula assumes F=1+k*4, not a specific model config')
    print('未运行视频VAE、CogVideoX/Wan/VideoDDPM、长视频生成、光流网络、FVD或采样性能；周期warp是人为已知运动。')


if __name__=='__main__': main()
