"""自定义共享时间轴的张量实验；不是Qwen TMRoPE复现。"""
import torch


def temporal_rope(x, seconds):
    phase=seconds[:,None]*torch.tensor([1.,10.],dtype=x.dtype)
    pairs=x.reshape(-1,2,2); a,b=pairs.unbind(-1)
    return torch.stack([a*phase.cos()-b*phase.sin(),a*phase.sin()+b*phase.cos()],-1).flatten(1)


def main():
    torch.set_num_threads(1); torch.manual_seed(36)
    # 1秒，音频40Hz，视频4Hz，每帧4个patch。约定半开区间[0,1)。
    audio_times=torch.arange(40,dtype=torch.float64)/40
    video_times=(torch.arange(4,dtype=torch.float64)/4).repeat_interleave(4)
    times=torch.cat([audio_times,video_times]); kinds=['audio']*40+['video']*16
    order=torch.argsort(times,stable=True)
    assert torch.all(times[order][1:]>=times[order][:-1])
    print(f'actual CPU timeline: audio=40, video=4x4 patches, fused_length={len(order)}, time_range=[{times.min():.3f},{times.max():.3f}] seconds')
    print('first interleaved records:',[(kinds[i],round(times[i].item(),3)) for i in order[:8]])
    x=torch.randn(56,4,dtype=torch.float64); q=x[:1].expand_as(x)
    # 同时平移q、k的物理时间：旋转内积只依赖时间差。
    original=(temporal_rope(q,times)*temporal_rope(x,times+.125)).sum(-1)
    shifted=(temporal_rope(q,times+7)*temporal_rope(x,times+7+.125)).sum(-1)
    error=(original-shifted).abs().max().item(); assert error<1e-12
    print(f'common clock shift invariance max_error={error:.3e}')
    # 用每种模态自身索引冒充秒数，会改变跨模态位置关系。
    wrong_times=torch.cat([torch.arange(40),torch.arange(4).repeat_interleave(4)]).double()
    query=torch.ones(1,4,dtype=torch.float64)
    good=(temporal_rope(query,torch.tensor([.5]))*temporal_rope(x,times)).sum(-1)
    bad=(temporal_rope(query,torch.tensor([.5]))*temporal_rope(x,wrong_times)).sum(-1)
    print(f'negative control local index as seconds: attention_logit_max_error={(good-bad).abs().max().item():.6f}')
    # 这里仅有时间两频率；真实视觉还需空间坐标、padding与模态边界。
    print('尚未运行Omni权重、输入编码器、Talker、codec或波形生成；所有rate/频率都是本实验设定。')


if __name__=='__main__': main()
