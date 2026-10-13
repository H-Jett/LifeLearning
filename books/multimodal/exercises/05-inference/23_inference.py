"""真实随机tiny HF LLaVA：prefill/cache decode与KV字节，不测语义或服务SLO。"""
import statistics
import torch
import transformers
from transformers import CLIPVisionConfig,LlamaConfig,LlavaConfig,LlavaForConditionalGeneration


def measure(fn,warm=5,repeats=5,steps=20):
    for _ in range(warm): fn()
    values=[]
    for _ in range(repeats):
        begin=torch.cuda.Event(enable_timing=True); end=torch.cuda.Event(enable_timing=True)
        begin.record()
        for _ in range(steps): fn()
        end.record(); end.synchronize(); values.append(begin.elapsed_time(end)/steps)
    return statistics.median(values)


@torch.inference_mode()
def trial(size):
    torch.manual_seed(23)
    vision=CLIPVisionConfig(image_size=size,patch_size=8,hidden_size=32,intermediate_size=64,
                           num_hidden_layers=2,num_attention_heads=4,attention_dropout=0.)
    language=LlamaConfig(vocab_size=64,hidden_size=64,intermediate_size=128,num_hidden_layers=2,
                         num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=512,pad_token_id=0)
    cfg=LlavaConfig(vision_config=vision.to_dict(),text_config=language.to_dict(),image_token_index=63,
                    image_seq_length=(size//8)**2,vision_feature_layer=-2,vision_feature_select_strategy='default')
    cfg._attn_implementation='eager'
    model=LlavaForConditionalGeneration(cfg).cuda().eval()
    n=(size//8)**2; ids=torch.tensor([[1]+[63]*n+[4,5,6]],device='cuda')
    pixels=torch.randn(1,3,size,size,device='cuda'); mask=torch.ones_like(ids)
    def prefill(): return model(input_ids=ids,pixel_values=pixels,attention_mask=mask,use_cache=True)
    def visual(): return model.get_image_features(pixels,vision_feature_layer=-2,vision_feature_select_strategy='default')
    features=torch.stack(visual()); assert features.shape==(1,n,64)
    out=prefill(); cache=out.past_key_values
    keys=[layer.keys for layer in cache.layers]; values=[layer.values for layer in cache.layers]
    actual=sum(t.numel()*t.element_size() for t in keys+values)
    expected=2*2*2*16*len(ids[0])*4
    assert actual==expected and cache.get_seq_length()==n+4
    token=torch.tensor([[8]],device='cuda')
    updated=model(input_ids=token,attention_mask=torch.ones(1,n+5,device='cuda',dtype=torch.long),
                  past_key_values=cache,use_cache=True)
    full=model(input_ids=torch.cat([ids,token],1),pixel_values=pixels,
               attention_mask=torch.ones(1,n+5,device='cuda',dtype=torch.long),use_cache=False)
    err=(updated.logits[:,-1]-full.logits[:,-1]).abs().max().item()
    assert err<1e-5 and cache.get_seq_length()==n+5
    print(f'size={size}, visual_tokens={n}, prefix_length={n+4}, projected_features={list(features.shape)}, KV_tensor_bytes={actual}, analytical_bytes={expected}, cached_vs_full_next_logits_error={err:.3e}')
    vision_ms=measure(visual); full_ms=measure(prefill)
    # 8次强制token decode，每组先重新prefill；只计decode CUDA事件窗口。
    timings=[]
    for repetition in range(6):
        current=prefill().past_key_values
        start=torch.cuda.Event(enable_timing=True); stop=torch.cuda.Event(enable_timing=True)
        start.record()
        for step in range(8):
            model(input_ids=token,attention_mask=torch.ones(1,n+5+step,device='cuda',dtype=torch.long),
                  past_key_values=current,use_cache=True)
        stop.record(); stop.synchronize()
        if repetition: timings.append(start.elapsed_time(stop)/8)
    print(f'  actual batch1 CUDA events: visual_plus_connector_median_ms={vision_ms:.3f}, full_prefill_median_ms={full_ms:.3f}, forced8_decode_avg_ms_median={statistics.median(timings):.3f}')
    print('  两个prefill计时是独立调用，不能相加；decode强制固定普通token，不是生成质量/HTTP TTFT。')


def main():
    torch.set_num_threads(1); torch.backends.cuda.matmul.allow_tf32=False
    print(f'GPU={torch.cuda.get_device_name()}, torch={torch.__version__}, transformers={transformers.__version__}; FP32, eager, random tiny HF LLaVA, DynamicCache')
    for size in [32,64,128]: trial(size)
    print('KV字节仅统计实际K/V tensor，不含视觉特征、logits、输入、allocator缓存与服务调度开销。')


if __name__=='__main__': main()
