# 第32章 · 视频生成：时间建模与一致性

把图像生成循环逐帧独立运行，可以得到单帧合理的画面，却未必得到同一个对象的连续动作。视频模型要同时处理空间、时间、条件与长期状态；“没有闪烁”也不能替代正确运动。

## 32.1 视频latent多了时间维

常见张量布局为`[B,C,T,H,W]`，具体库也可能将T放到别处。时空自动编码器[^video-vae]可以压缩空间和时间，但首帧、padding、帧数对齐与分块状态必须按实际实现核对。

本章声明一个**人工预算约定**：空间压缩8倍，首帧保留，后续每4帧映射到一个时间位置，仅接受`F=1+4k`。49帧、128×128输入对应`[13,16,16]`latent网格，共3328个位置；还未乘通道或做latent patchify。它不是某个checkpoint的完整配置，不能直接套到任意视频VAE。

CogVideoX论文与作者实现采用3D causal VAE等设计，Wan2.1也提供时空VAE源码。本文按原论文/指定仓库介绍，不声称后续全部版本参数相同，更不把压缩率当作重构几乎无损的证明。

## 32.2 因果编码不等于整段生成只能逐帧

时间因果卷积使某时刻特征不读取未来输入。练习用实际Conv3d，kernel3，对时间只左padding2，空间对称padding1；将t>=5的输入加10，输出t=0…4最大变化0。时间对称padding的同层最大变化5.984548，因为t=4会读t=5。

这是卷积局部因果机制，不是完整VAE。完整模型的norm、attention、下采样、边界、分块cache也要保持对应契约；只改一层padding不能证明整网因果。它更不意味着去噪器一定用相同mask：视频diffusion可以联合更新一段带噪视频的所有帧，编码器因果性与采样时间顺序是不同问题。

```mermaid
flowchart LR
    F[原始视频与帧时间] --> V[时空编码及边界状态]
    V --> L[带噪时空latent]
    C[文本、参考帧或其他条件] --> D[时间与空间联合预测器]
    L --> D
    D --> S[采样更新及视频解码]
```

## 32.3 空间与时间attention怎样付账

令latent每帧N个空间token、T帧，完整时空attention的score数量每头为`(TN)²`。一种factorized方式先每帧做空间attention，再每个空间位置做时间attention，主要条目为`T×N² + N×T²`。

T=8、N=64时，完整为262144，factorized为36864。这是score条目代理，**不是耗时测量**，两种结构也不是同一算子的精确等价实现；投影、MLP、位置、通信和多轮交互还要另计。原始Video Diffusion Models论文讨论适应视频的空间/时间结构，CogVideoX则采用视频Transformer等设计，不应将所有视频模型归为一种分解attention。

帧数、latent时间压缩和patch大小一起影响序列。限制文字prompt长度不能限制视频生成的全部成本；同时增加分辨率、帧数、采样步数会增加多个方向的工作。

## 32.4 受控实验：静止画面可以“零闪烁”

生成一个8帧8×8视频，亮点沿同一行从第0列走到第7列。为精确定义运动，使用周期roll作为已知warp；它不是光流网络估计，也不适用于一般真实镜头。

比较相邻帧直接MSE、按已知运动warp后的MSE，以及相对干净视频的MSE和亮点轨迹误差：

| 视频 | 直接相邻MSE | warp后MSE | 参考MSE | 轨迹MAE（列） |
|---|---:|---:|---:|---:|
| 干净运动 | .031250 | 0 | 0 | 0 |
| 独立帧噪声 | .052440 | .019940 | .009669 | 0 |
| 跟随运动的噪声 | .048157 | 0 | .008030 | 0 |
| 重复第一帧 | 0 | .031250 | .027344 | 3.5 |
| 时间均值3的模糊基线 | .005819 | .008428 | .012863 | .75 |

干净视频因为运动，直接帧差不为0。重复首帧的直接差为0，却完全不按任务运动；均值平滑减少帧差，同时模糊细节、偏移轨迹。跟随运动的噪声warp误差为0，但每帧仍有噪声，不能因此宣布视觉质量完美。

这几个机制反例说明一致性、运动和单帧质量需分别验收。没有运行VideoDDPM、CogVideoX、Wan、FVD或真实长视频生成，表中都是受控合成输入与明确操作。

## 32.5 长视频的局部接缝与全局漂移

一种工程设计是将较长视频分成带重叠的窗口，把上一段末尾帧/latent作为下一段条件。需明确重叠区域是重新生成还是固定，是否共用噪声、位置怎样延续、VAE分块状态怎样传递。单纯把两个独立clip在像素上拼接，不会自动保留运动状态。

窗口重叠有助于局部约束，但不能保证很久以前的人物身份、物体、场景和动作目标仍一致。短窗口逐步生成还可能累积误差。关键帧、长程条件、参考memory等是可研究的设计手段，不是本章已验证能消除漂移的结果。

评测应同时检查对象身份、运动轨迹、条件遵循、局部闪烁、长程变化与单帧细节；镜头切换本来就应有明显变化，不能强迫所有帧平滑。若使用学习视频指标，还须固定实现、采样FPS、时长和样本数，不把不同协议的分数直接比较。

## 32.6 思考题

1. 为何一层Conv3d的未来扰动测试通过，还不能证明完整视频VAE因果？
2. factorized score条目更少，为什么不能直接称为相同模型的加速？
3. 为什么重复首帧能击败“帧差最小”指标，却不是正确视频？

> 📖 **参考答案**：[Q1](../../qa/32-video-generation-qa.md#q1) · [Q2](../../qa/32-video-generation-qa.md#q2) · [Q3](../../qa/32-video-generation-qa.md#q3)

## 32.7 参考资料

查阅日期：2026-10-13。只讲原理与指定实现，不报模型时长/质量榜单。

- [Video Diffusion Models v2](https://arxiv.org/html/2204.03458v2)：视频时空骨干、条件生成与扩展。
- [CogVideoX论文v2](https://arxiv.org/html/2408.06072v2)与[作者仓库](https://github.com/zai-org/CogVideo)：视频Transformer与3D causal VAE；未运行官方模型。
- [Wan2.1 VAE源码](https://github.com/Wan-Video/Wan2.1/blob/main/wan/modules/vae.py)：另一个时空实现，main为查阅时状态，未运行。

[^video-vae]: [时空自动编码器](../../glossary.md#video-vae)。

## 附录：代码与真实输出

<!-- CODE:exercises/06-generation/32_video.py START -->
```python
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
```
<!-- CODE:exercises/06-generation/32_video.py END -->

<!-- OUTPUT:exercises/06-generation/outputs/32_video.txt START -->
```text
clean moving point: raw_adjacent_MSE=0.031250, known_warp_MSE=0.000000, reference_MSE=0.000000, peak_column_trajectory_MAE=0.000000
independent noise: raw_adjacent_MSE=0.052440, known_warp_MSE=0.019940, reference_MSE=0.009669, peak_column_trajectory_MAE=0.000000
motion-coherent noise: raw_adjacent_MSE=0.048157, known_warp_MSE=0.000000, reference_MSE=0.008030, peak_column_trajectory_MAE=0.000000
static first frame repeated: raw_adjacent_MSE=0.000000, known_warp_MSE=0.031250, reference_MSE=0.027344, peak_column_trajectory_MAE=3.500000
temporal mean3, blur baseline: raw_adjacent_MSE=0.005819, known_warp_MSE=0.008428, reference_MSE=0.012863, peak_column_trajectory_MAE=0.750000
actual Conv3d future perturbation t>=5: causal_prefix_t0_to4_error=0.0, symmetric_padding_prefix_error=5.984548; not full causal VAE
ANALYTICAL attention T=8, spatial_tokens=64: joint_score_entries=262144, spatial_then_temporal_entries=36864; factorized attention changes connectivity, not exact same operator
TOY declared first-frame-preserving compression: pixels=[49,128,128], latent_grid=[13,16,16], positions=3328; formula assumes F=1+k*4, not a specific model config
未运行视频VAE、CogVideoX/Wan/VideoDDPM、长视频生成、光流网络、FVD或采样性能；周期warp是人为已知运动。
```
<!-- OUTPUT:exercises/06-generation/outputs/32_video.txt END -->
