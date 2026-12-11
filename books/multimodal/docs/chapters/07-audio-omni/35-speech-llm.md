# 第35章 · Speech LLM：流式、打断与延迟预算

把ASR、文本LLM、TTS串起来就能做语音对话，但实时交互还需要决定何时回应、怎样持续播放、怎样在用户打断时处理旧结果。模块能流式返回，不等于整个体验已经低延迟。

## 35.1 级联与直接语音建模

级联路径将输入语音先转为文本，再生成文本答案、合成语音。它便于单独调试各组件，但文字中间表示可能丢失语调和非语言声音；等待每段结束再启动下一段也会累积延迟。

直接Speech LLM可以接收语音表示并预测可解码音频单元，模型仍可能使用文本作为辅助监督或与语音并行的流，不能将“端到端”理解为不含encoder/codec或绝不含文本。

Moshi原论文与作者实现描述多流语音/文本和full-duplex对话；Mini-Omni论文研究另一种流式语音交互路线。这些是指定公开工作的架构/目标，不是本章已测质量、延迟或当前排名。

```mermaid
flowchart LR
    M[连续输入音频] --> E[语音表征与流状态]
    E --> L[语言/语音联合模型]
    L --> C[音频单元与codec解码]
    C --> B[播放队列]
    M --> I[新输入与打断检测]
    I --> B
```

## 35.2 音频单元的时间预算

神经codec[^codec]把波形编码成可解码的表示，离散方案可能每帧包含多个codebook索引。语义与声学内容、帧率、码本数、生成顺序和解码器共同决定音质与序列预算；log-mel特征和codec ID不是同一种输入。

**人工预算**：10秒音频、每秒50帧、每帧8个code，共4000个离散索引。全部序列化可能产生4000个位置；若多个codebook用并行头，则主时间序列可以是500个位置，但仍要预测4000个code，并考虑头间依赖/延迟。它不是EnCodec或Moshi配置复现，更不是8倍速度实测。

EnCodec论文和作者实现提供神经音频压缩；Moshi使用其自己的Mimi等组件。不要将任意codec的ID直接送入另一模型或decoder，词表、采样率、帧布局和状态需匹配。

## 35.3 流式需要保留边界状态

真实CPU float64因果Conv1d，kernel3、dilation2，感受野需要4个历史输入位置。整段17个位置一次处理，与按`[3,5,2,7]`、17个单位置或整段分块计算，最大误差为0到`1.776e−15`。

若每个chunk都清空历史，误差6.948972。分块仅改变执行布局时应保留语义；边界状态、position、attention/KV、codec缓存和音频采样连续性都需按模块验证。

这个测试不是语音encoder或TTS复现。Whisper式center STFT、整块最大log能量归一化、encoder读取范围等还可能引入前视；不能因一个因果卷积可以分块就宣布任意离线ASR原样成为实时模型。算法需要的lookahead也要计入延迟。

## 35.4 打断不仅是暂停播放器

给每次回答分配generation/session版本。新输入需要中断旧回答时，提升版本、丢弃尚未播放的旧buffer，拒绝之后到达的旧版本结果，并让新回答接入当前播放状态。

实际内存状态测试：先播放`already-played`，另一个旧chunk还在buffer；打断后丢弃1个buffer chunk，随后拒绝1个迟到旧结果，新版本播放`new-turn-audio`。最终播放记录只有已播放旧chunk与新chunk。

这验证输出版本与队列，**没有停止模型计算**，也没有麦克风或真实打断耗时。已经播放的声音无法撤回；同时发起旧任务与新任务还可能竞争计算资源，输出过滤不等于释放全部计算成本。

VAD、语义结束点和用户是否打断也不是同一判定。双向说话还需要处理输入/输出音频重叠、回声与时间对齐；本章没有实现这些功能。不要从队列状态机直接推出full-duplex模型能力。

## 35.5 先明确延迟起点

可以从用户开始说话、用户结束说话或检测到结束点算到首个可播放音频。三种数字不同。文本TTFT也不等于首音频可听：还需音频生成首chunk、codec、传输和播放buffer。

本书**假设串行预算**：chunk等待80ms、结束点等待240ms、ASR40ms、LLM首输出50ms、音频首chunk30ms、网络10ms、播放buffer40ms，合计490ms。全部为人为预算，**没有实测这些模块**；有重叠时应按关键路径重算，不能把阶段时间全部简单相加。

整体实时性还看持续速率与尾延迟。RTF常按处理耗时/音频时长定义，必须写清范围；平均处理快于实时，也可能因首chunk等待、排队或一次长停顿导致不好的交互。较大播放buffer可缓解抖动，却增加可听延迟与打断后剩余声音，需按实际体验权衡。

## 35.6 怎样评测语音交互

分别核对内容正确、语音可懂度、声音连续性、条件遵循、首音频延迟、播放停顿和打断响应。用固定音频、长度与语种分布，保留失败/超时以及已经播放和被丢弃的量。

本章未训练Speech LLM、未测真实RTF、codec质量或服务SLO。已测范围只有因果卷积分块数值、会话队列状态；token与延迟数字均明确为人工预算。

## 35.7 思考题

1. 分块计算为什么不能在每个chunk都从零开始？
2. 拒绝旧版本输出是否就证明打断停止了旧计算？
3. 首文本TTFT为什么不能直接当作首音频可听延迟？

> 📖 **参考答案**：[Q1](../../qa/35-speech-llm-qa.md#q1) · [Q2](../../qa/35-speech-llm-qa.md#q2) · [Q3](../../qa/35-speech-llm-qa.md#q3)

## 35.8 参考资料

查阅日期：2026-10-13。不复制论文声称的延迟/质量数值。

- [Moshi论文v1](https://arxiv.org/html/2410.00037v1)与[作者仓库](https://github.com/kyutai-labs/moshi)：流式codec、多流与语音文本建模，未运行官方模型。
- [Mini-Omni论文](https://arxiv.org/abs/2408.16725)：流式语音交互的另一设计；未复现。
- [EnCodec论文](https://arxiv.org/abs/2210.13438)与[作者仓库](https://github.com/facebookresearch/encodec)：神经音频codec，不将本书人工码率当它的默认配置。

[^codec]: [神经音频codec](../../glossary.md#audio-codec)。

## 附录：代码与真实输出

<!-- CODE:exercises/07-audio-omni/35_streaming_speech.py START -->
```python
"""CPU因果卷积分块正确性、会话打断状态及人工延迟/token账本。"""
import torch
from torch.nn import functional as F


def streaming(x,weight,chunks,reset=False):
    # kernel3 dilation2需保存4个历史输入，输出与当前chunk等长。
    state=torch.zeros(x.shape[0],x.shape[1],4,dtype=x.dtype)
    pieces=[]; offset=0
    for size in chunks:
        if reset: state.zero_()
        current=x[:,:,offset:offset+size]; combined=torch.cat([state,current],-1)
        pieces.append(F.conv1d(combined,weight,dilation=2))
        state=combined[:,:,-4:].clone(); offset+=size
    assert offset==x.shape[-1]
    return torch.cat(pieces,-1)


class Session:
    def __init__(self): self.generation=0; self.buffer=[]; self.played=[]; self.stale=0
    def result(self,generation,chunk):
        if generation!=self.generation: self.stale+=1; return
        self.buffer.append(chunk)
    def play_one(self):
        if self.buffer: self.played.append(self.buffer.pop(0))
    def interrupt(self):
        self.generation+=1; discarded=len(self.buffer); self.buffer.clear(); return discarded


def main():
    torch.set_num_threads(1); torch.manual_seed(35)
    x=torch.randn(1,4,17,dtype=torch.float64); w=torch.randn(6,4,3,dtype=torch.float64)
    full=F.conv1d(F.pad(x,(4,0)),w,dilation=2)
    for chunks in [[3,5,2,7],[1]*17,[17]]:
        got=streaming(x,w,chunks); error=(got-full).abs().max().item()
        assert error<1e-12
        print(f'actual CPU causal Conv1d chunks={chunks}, output={list(got.shape)}, whole_vs_stream_max_error={error:.3e}')
    wrong=(streaming(x,w,[3,5,2,7],True)-full).abs().max().item()
    assert wrong>1e-3; print(f'negative control reset history at each chunk: output_error={wrong:.6f}')
    session=Session(); session.result(0,'already-played'); session.play_one()
    session.result(0,'buffered-old'); dropped=session.interrupt()
    session.result(0,'late-old-result'); session.result(1,'new-turn-audio'); session.play_one()
    assert session.played==['already-played','new-turn-audio'] and dropped==1 and session.stale==1
    print(f'actual in-memory interruption: generation={session.generation}, discarded_buffer_chunks={dropped}, stale_result_drops={session.stale}, played={session.played}')
    print('这里只处理版本/播放队列，不停止任何模型计算；已播放音频无法撤回。无麦克风/codec/TTS模型或真实打断延迟。')
    stages={'chunk_wait':.08,'endpoint_wait':.24,'ASR_compute':.04,'LLM_first':.05,
            'audio_first_chunk_compute':.03,'network':.01,'playback_buffer':.04}
    print(f'HYPOTHETICAL serial latency seconds={stages}, sum={sum(stages.values()):.3f}; declared budget, NOT measured')
    frame_rate=50; codebooks=8; duration=10
    print(f'DECLARED codec budget: duration={duration}s, frames/s={frame_rate}, codebooks={codebooks}, total_discrete_codes={duration*frame_rate*codebooks}; serialization={duration*frame_rate*codebooks} positions vs parallel_codebook_heads={duration*frame_rate} time positions')
    print('codebook预算不是EnCodec/Moshi配置复现；未训练Speech LLM、测语音质量/真实RTF/音视频同步或服务SLO。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/07-audio-omni/35_streaming_speech.py END -->

<!-- OUTPUT:exercises/07-audio-omni/outputs/35_streaming_speech.txt START -->
```text
actual CPU causal Conv1d chunks=[3, 5, 2, 7], output=[1, 6, 17], whole_vs_stream_max_error=0.000e+00
actual CPU causal Conv1d chunks=[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], output=[1, 6, 17], whole_vs_stream_max_error=1.776e-15
actual CPU causal Conv1d chunks=[17], output=[1, 6, 17], whole_vs_stream_max_error=0.000e+00
negative control reset history at each chunk: output_error=6.948972
actual in-memory interruption: generation=1, discarded_buffer_chunks=1, stale_result_drops=1, played=['already-played', 'new-turn-audio']
这里只处理版本/播放队列，不停止任何模型计算；已播放音频无法撤回。无麦克风/codec/TTS模型或真实打断延迟。
HYPOTHETICAL serial latency seconds={'chunk_wait': 0.08, 'endpoint_wait': 0.24, 'ASR_compute': 0.04, 'LLM_first': 0.05, 'audio_first_chunk_compute': 0.03, 'network': 0.01, 'playback_buffer': 0.04}, sum=0.490; declared budget, NOT measured
DECLARED codec budget: duration=10s, frames/s=50, codebooks=8, total_discrete_codes=4000; serialization=4000 positions vs parallel_codebook_heads=500 time positions
codebook预算不是EnCodec/Moshi配置复现；未训练Speech LLM、测语音质量/真实RTF/音视频同步或服务SLO。
```
<!-- OUTPUT:exercises/07-audio-omni/outputs/35_streaming_speech.txt END -->
