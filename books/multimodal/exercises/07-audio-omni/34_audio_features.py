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
