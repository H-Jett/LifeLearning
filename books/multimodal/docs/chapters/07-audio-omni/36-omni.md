# 第36章 · Omni：统一骨干与模态边界

## 36.1 四种输入不等于四种输出

文本LLM处理离散ID；Omni还需把视觉patch、声学窗口映射到共享骨干的宽度。视频可能携带音轨：只送帧会丢声音证据，只送转录会丢环境声与说话方式。共享骨干不等于共享所有预处理、tokenizer与输出头。

```mermaid
flowchart LR
 T[文本ID] --> B[理解骨干]
 I[图像或视频帧] --> V[视觉编码与连接器] --> B
 A[音频或视频音轨] --> E[音频编码与时间轴] --> B
 B --> X[文本输出]
 B --> S[语音生成模块] --> C[codec解码与波形]
```

判断全模态能力，先列输入/输出矩阵：能读图片、听语音、看视频，是否能写文字、说话、画图？**理解四种输入不推出四种输出**。某一路可能经外部ASR/TTS串接，也可能直接训练连续特征或codec，需要查看实现。

## 36.2 两个固定版本的例子

Qwen2.5-Omni的[报告v1](https://arxiv.org/abs/2503.20215v1)与[作者仓库](https://github.com/QwenLM/Qwen2.5-Omni)描述Thinker负责理解与文本生成，Talker接收其表示生成语音token，再解码波形；音视频输入采用分块与时间对齐位置编码TMRoPE[^tm]。这些材料不是原生图像输出能力的依据。

Qwen3-Omni的[报告](https://arxiv.org/abs/2509.17765)与[作者说明](https://github.com/QwenLM/Qwen3-Omni)描述Thinker–Talker的MoE结构，语音采用多codebook预测与因果卷积解码。这里讨论这两个报告版本，不称为当前最新模型，不把报告的延迟或榜单当成本机复现。不同语音解码器不能因名字都叫Omni就相互套用。

## 36.3 对齐的是物理时间

文字token、音频帧、视频帧索引不是同一单位。假设1秒音频输出40个位置，视频4帧且每帧4patch，融合长度为56。同一视频帧的patch时间相同、空间坐标不同。音频位置20和视频帧2都对应0.5秒，不能直接拿20和2比较。

CPU练习构造以上时间轴，稳定排序，再用两频率时间旋转验证内积只依赖时间差。公共时钟平移误差3.331e−16；把各模态自身索引当秒数，logit误差7.690731。它验证单位与相对时间机制，**未复现TMRoPE坐标分段、官方帧率或真实模型**。

实际管线应保存原始时间戳、音轨起点、裁剪区间、padding mask、模态边界及同时间的稳定顺序。可变帧率视频应使用解码时间戳；裁剪后同步更新两路。位置编码不能自动修复内容已错位的音轨。

## 36.4 怎样验收融合与流式输出

| 层 | 独立检查 | 先定位 |
|---|---|---|
| 输入 | 混合模态、缺音轨、乱序时间 | processor、采样、占位符、长度 |
| 理解 | 两路各自提供必要证据的题 | 消融、反事实替换与分组评测 |
| 输出 | 文本、语音、同时输出 | 模态任务选择、停止条件、codec |
| 流式 | 首字、首包、首个可听声音、打断 | 编码窗口、生成、解码、播放缓冲 |

平均分不能替代模态依赖测试。若所有题都能由转录回答，未证明非语音声学理解；若只看画面就能答，未证明音视频融合。共享训练还要记录各任务loss、采样比例、冻结范围，检查梯度与数据规模是否掩盖其它任务。

> 本章只运行时间旋转与排序，未下载Omni权重，未测声学质量、融合能力或实时服务容量。

## 36.5 思考题

1. 能理解视频是否一定能生成视频？如何核实？
2. 两路各自从0编号，为什么仍可能错位？
3. 怎样构造必须依赖音频与视频的题？

> 📖 **参考答案**：[Q1](../../qa/36-omni-qa.md#q1) · [Q2](../../qa/36-omni-qa.md#q2) · [Q3](../../qa/36-omni-qa.md#q3)

## 36.6 代码与实际输出

在本书目录运行 `python scripts/run_exercises.py 36`。

<!-- CODE:exercises/07-audio-omni/36_omni_alignment.py START -->
```python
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
```
<!-- CODE:exercises/07-audio-omni/36_omni_alignment.py END -->

<!-- OUTPUT:exercises/07-audio-omni/outputs/36_omni_alignment.txt START -->
```text
actual CPU timeline: audio=40, video=4x4 patches, fused_length=56, time_range=[0.000,0.975] seconds
first interleaved records: [('audio', 0.0), ('video', 0.0), ('video', 0.0), ('video', 0.0), ('video', 0.0), ('audio', 0.025), ('audio', 0.05), ('audio', 0.075)]
common clock shift invariance max_error=3.331e-16
negative control local index as seconds: attention_logit_max_error=7.690731
尚未运行Omni权重、输入编码器、Talker、codec或波形生成；所有rate/频率都是本实验设定。
```
<!-- OUTPUT:exercises/07-audio-omni/outputs/36_omni_alignment.txt END -->

[^tm]: [时间对齐位置编码](../../glossary.md#time-aligned-position)。

参考资料为上述两份报告与两个作者仓库，查阅日期2026-10-13。结构经报告和作者说明核对，数值预算为本章设定。
