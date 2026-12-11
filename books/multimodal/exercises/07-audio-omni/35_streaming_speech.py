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
