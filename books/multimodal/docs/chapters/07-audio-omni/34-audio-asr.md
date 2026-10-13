# 第34章 · 语音表征与ASR：从波形到文本

音频进入模型前不能只看“有多少字节”。采样率、通道、幅值、特征窗口和模型下采样决定了物理含义及序列长度，类似图像里的resize与patchify，但时间轴更敏感。

## 34.1 波形样本还不是语言token

单声道波形是一列数，采样率说明每秒有多少样本。正确重采样需要变换序列及相应滤波；将sampling_rate字段改为目标值并不完成重采样。多通道混合、PCM缩放和时间裁剪也应按输入契约处理。

同一段样本若实际录制率为8kHz却声明16kHz，解释的时长减半、频率加倍。练习只计算这个物理关系，没有运行重采样器。HF本例16000Hz extractor收到8000声明会抛ValueError，不会自动调整波形。

ASR是将语音转为文本，不等于识别任意声音事件、生成语音或理解说话者所有意图；后续Speech LLM再接入这些不同目标。

## 34.2 STFT与log-mel

STFT[^stft]对滑动短窗作频谱，保留时间局部性。功率谱经mel滤波矩阵聚合到感知频率带，再作对数与模型特定后处理。它仍是连续特征，不是文本词表ID；普通log-mel也没有保留全部波形相位。

```mermaid
flowchart LR
    W[采样率明确的波形] --> S[窗口与hop：STFT功率]
    S --> M[mel滤波与log后处理]
    M --> E[语音encoder与下采样]
    E --> D[文本decoder]
```

本例Whisper接口参数：16000Hz、n_fft400、hop160、Hann窗、80个mel带、30秒窗口。窗口25ms、hop10ms、FFT相邻频点40Hz。频点间距并不保证任意声音可以无误差分辨40Hz差异，还与窗函数、时长和频谱有关。

center padding使边界计算涉及额外样本，取帧数量时要按实际源码。Whisper处理删除末STFT帧，30秒输入得到3000个mel位置；不能简单用任何STFT库默认shape替代。

## 34.3 Whisper的特征后处理有明确公式

本例功率经mel后clip下限1e−10，取log10，再将最小值限制在该样本最大log能量以下8，最后`(logmel+4)/4`。这是一套具体模型契约，不是所有ASR通用归一化。

1秒、幅值.3的440Hz合成正弦补零至30秒，真实HF特征shape`[1,80,3000]`；attention_mask标记100个有效位置。独立torch.stft、功率及后处理与实际接口最大误差0；**mel矩阵来自HF接口**，没有独立验证滤波器构造。

主FFT频点为440Hz。归一化后范围`[-.672720,1.327280]`，并非严格`[-1,1]`。补零部分经对数和动态下限后也不一定是全零特征，不能用“特征为0的位置”反推音频长度。

本章固定80带，原作者源码同时列出80/128带的滤波资源；不同Whisper版本/配置需核对`num_mel_bins`。不要把一个实例参数说成全部checkpoint都相同。

## 34.4 Whisper：语音encoder与文本decoder

原始Whisper论文采用encoder-decoder Transformer，语音特征经卷积前端与encoder，再由decoder结合任务/语言等token预测文本。它与“视觉encoder+decoder-only LLM”的常见VLM接法不同。

真实HF随机tiny配置：hidden32、各一层encoder/decoder、4 heads。使用上节特征，encoder输出`[1,1500,32]`，文本decoder给定3个位置得到`[1,3,32]`logits，全部有限。卷积stride2将3000变为1500；这验证结构与接口，不下载权重，也不证明ASR能力。

只输入1秒波形，固定窗口路径仍执行相应shape。attention_mask提供长度信息，不能从有效标记100就推断encoder只计算100/2个位置；具体mask如何使用按实现核对。本例没有比较变长kernel或长音频分块性能。

文本前缀、语言/任务token、时间戳、停止与解码配置都会改变转写。随机decoder的数值输出不能作为真实语音示例，本文没有生成假转写。

## 34.5 真正评测ASR时要固定什么

同一音频的参考转写与模型输出需要同一文本规范。按词或字符分割，是否忽略标点/大小写、数字怎样归一化，都会改变编辑距离。常见WER按词的替换、删除、插入总数除参考词数；中文CER等协议按字符，但具体benchmark脚本才是复现口径。

需分别报告语种、噪声、说话者、时长及样本数，保留空音频、无语音和失败。静音上的额外文字、漏掉短词、时间戳偏差与整段转写错误不是同一指标。模型能处理多语言不等于当前输入语种自动判定正确。

本章没有真实语音、转写、WER/CER、语言识别或流式延迟实测；已验证的范围为特征数值、采样率契约和随机tiny模型shape。下一章继续讨论实时交互需要的分块与打断。

## 34.6 思考题

1. 为什么修改采样率字段不能替代重采样？
2. log-mel归一化后为什么未必落在[-1,1]，补零部分也未必为0？
3. 有效音频1秒，为什么本例encoder仍输出1500个位置？

> 📖 **参考答案**：[Q1](../../qa/34-audio-asr-qa.md#q1) · [Q2](../../qa/34-audio-asr-qa.md#q2) · [Q3](../../qa/34-audio-asr-qa.md#q3)

## 34.7 参考资料

查阅日期：2026-10-13。HF接口固定4.55.2；作者main为查阅时状态。

- [Whisper原论文](https://arxiv.org/abs/2212.04356)与[作者audio.py](https://github.com/openai/whisper/blob/main/whisper/audio.py)：语音结构与具体音频处理，不引用规模或质量排名。
- [HF特征提取4.55.2](https://github.com/huggingface/transformers/blob/v4.55.2/src/transformers/models/whisper/feature_extraction_whisper.py)：本章实际运行接口；另以独立STFT/后处理核对。

[^stft]: [STFT](../../glossary.md#stft)。

## 附录：代码与真实输出

<!-- CODE:exercises/07-audio-omni/34_audio_features.py START -->
```python
"""CPU合成音频：真实Whisper特征接口、独立STFT/归一化及随机tiny前向。"""
import numpy as np
import torch
import transformers
from transformers import WhisperFeatureExtractor,WhisperConfig,WhisperForConditionalGeneration


def main():
    torch.set_num_threads(1); torch.manual_seed(34); sr=16000
    time=np.arange(sr,dtype=np.float32)/sr
    waveform=(.3*np.sin(2*np.pi*440*time)).astype(np.float32)
    extractor=WhisperFeatureExtractor(feature_size=80,sampling_rate=sr,n_fft=400,hop_length=160,chunk_length=30)
    result=extractor(waveform,sampling_rate=sr,return_tensors='pt',return_attention_mask=True)
    features=result.input_features
    padded=torch.zeros(1,sr*30); padded[0,:sr]=torch.from_numpy(waveform)
    spectrum=torch.stft(padded,n_fft=400,hop_length=160,window=torch.hann_window(400),return_complex=True)
    power=spectrum[:,:,:-1].abs().square()
    mel=torch.from_numpy(extractor.mel_filters).float().T@power
    logmel=mel.clamp_min(1e-10).log10()
    logmel=torch.maximum(logmel,logmel.amax((1,2),keepdim=True)-8.)
    reference=(logmel+4.)/4.
    error=(reference-features).abs().max().item(); assert error<2e-6
    frequency=spectrum[:,:,:100].abs().square().mean((0,2)).argmax().item()*sr/400
    assert frequency==440 and features.shape==(1,80,3000)
    print(f'torch={torch.__version__}, transformers={transformers.__version__}; CPU, 1s synthetic 440Hz sine, no speech recording')
    print(f'actual WhisperFeatureExtractor: shape={list(features.shape)}, attention_mask_shape={list(result.attention_mask.shape)}, marked_valid_frames={int(result.attention_mask.sum())}, independent_STFT_logmel_max_error={error:.3e}, dominant_FFT_bin_Hz={frequency}')
    print(f'window=25ms, hop=10ms, FFT frequency_spacing=40Hz; normalized_logmel_range=[{features.min().item():.6f},{features.max().item():.6f}], not guaranteed [-1,1]')
    try: extractor(waveform,sampling_rate=8000)
    except ValueError: print('declared sampling_rate=8000 rejected by 16000Hz extractor; it does not resample automatically')
    else: raise AssertionError('mismatched sampling rate accepted')
    wrong_label=extractor(waveform,sampling_rate=sr).input_features[0]
    # 字节不变而实际录制率8000的话，440Hz数字样本会被当成880Hz；仅算物理解释。
    print('ANALYTICAL relabeling: recording at 8000Hz but declaring16000 doubles interpreted frequency and halves duration; no actual resampler used')
    config=WhisperConfig(vocab_size=32,num_mel_bins=80,d_model=32,encoder_layers=1,decoder_layers=1,
                         encoder_attention_heads=4,decoder_attention_heads=4,encoder_ffn_dim=64,decoder_ffn_dim=64,
                         max_source_positions=1500,max_target_positions=16,pad_token_id=0,bos_token_id=1,
                         eos_token_id=2,decoder_start_token_id=1,suppress_tokens=[],begin_suppress_tokens=[])
    config._attn_implementation='eager'
    model=WhisperForConditionalGeneration(config).eval()
    with torch.no_grad():
        encoded=model.model.encoder(features,attention_mask=result.attention_mask).last_hidden_state
        output=model(input_features=features,attention_mask=result.attention_mask,decoder_input_ids=torch.tensor([[1,4,5]])).logits
    assert encoded.shape==(1,1500,32) and output.shape==(1,3,32) and torch.isfinite(output).all()
    print(f'actual random tiny Whisper: encoder_hidden={list(encoded.shape)}, decoder_logits={list(output.shape)}; same feature frame count, conv downsample by2')
    print('随机模型无ASR能力；未下载Whisper权重、转写语音、测WER/语言识别/流式或音频质量。mel滤波矩阵取实际HF接口，独立核对的是STFT与后处理。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/07-audio-omni/34_audio_features.py END -->

<!-- OUTPUT:exercises/07-audio-omni/outputs/34_audio_features.txt START -->
```text
torch=2.8.0a0+5228986c39.nv25.05, transformers=4.55.2; CPU, 1s synthetic 440Hz sine, no speech recording
actual WhisperFeatureExtractor: shape=[1, 80, 3000], attention_mask_shape=[1, 3000], marked_valid_frames=100, independent_STFT_logmel_max_error=0.000e+00, dominant_FFT_bin_Hz=440.0
window=25ms, hop=10ms, FFT frequency_spacing=40Hz; normalized_logmel_range=[-0.672720,1.327280], not guaranteed [-1,1]
declared sampling_rate=8000 rejected by 16000Hz extractor; it does not resample automatically
ANALYTICAL relabeling: recording at 8000Hz but declaring16000 doubles interpreted frequency and halves duration; no actual resampler used
actual random tiny Whisper: encoder_hidden=[1, 1500, 32], decoder_logits=[1, 3, 32]; same feature frame count, conv downsample by2
随机模型无ASR能力；未下载Whisper权重、转写语音、测WER/语言识别/流式或音频质量。mel滤波矩阵取实际HF接口，独立核对的是STFT与后处理。
```
<!-- OUTPUT:exercises/07-audio-omni/outputs/34_audio_features.txt END -->
