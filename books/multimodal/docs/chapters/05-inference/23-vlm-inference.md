# 第23章 · VLM推理特征

一句“这张图写了什么”只有少量文本token，却可能带来大量视觉token。对采用视觉embedding插入LLM的结构，服务容量规划应把图片预算转成实际序列和内存，而不是只数文字长度。

## 23.1 首token前发生了什么

```mermaid
flowchart LR
    R[请求入队与取图] --> D[解码和预处理]
    D --> V[视觉编码与连接器]
    V --> P[混合序列prefill]
    P --> T[首个答案token]
    T --> G[后续decode]
```

端到端TTFT[^ttft]从约定的请求起点算到首token可见，包含排队、取图、CPU解码、H2D、视觉部分、LLM prefill以及输出链路。单次模型forward耗时不等于HTTP TTFT；首个流式响应片段也未必含答案token。

在LLaVA式插入架构中，LLM序列长是文本加最终视觉token和模板token。图像原始patch数与最终视觉token数未必相同，要沿连接器跟踪。Q-Former固定query、动态merge、多视图和cross-attention模型需要各自预算；下面的公式限定普通全上下文decoder self-attention缓存。

## 23.2 视觉token也进入KV账本

普通全上下文、非量化、无共享/分片的K/V张量payload为：

`2 × layers × batch × KV_heads × head_dim × cached_length × bytes_per_element`。

这里应使用**KV heads**，不是query heads。视觉序列作为decoder前缀时同样占cached length。输出越长，缓存继续增长；prefix共享、窗口attention、量化及分片改变实际布局，不能把该式当所有引擎的完整显存公式。

还要另记视觉特征、权重、临时激活、logits和allocator缓存。跨模态attention的视觉memory可能另有K/V状态，不能将其简单算成插入式前缀。若只压缩视觉编码阶段的中间token而没有减少LLM输入长度，也不会按同样比例减少decoder KV。

## 23.3 Decode仍读取视觉上下文

prefill完成后，普通文本decode通常不需重跑视觉塔：新token通过LLM attention读已缓存的视觉上下文。省去了历史token的重复投影和视觉前向，不等于历史上下文免费；长K/V仍要被读取，并影响容量和attention开销。

续算时attention_mask要覆盖过去加当前长度，position/cache位置要与模型契约一致。多图、视频和M-RoPE还需保留正确位置信息。不要把未验证的普通文本cache示例直接套进另一模型。

## 23.4 真机：缓存字节和数值对齐

实验使用HF4.55.2随机tiny LLaVA：CLIP两层hidden32、Llama两层hidden64、query heads4、KV heads2、head_dim16，FP32、batch1、eager。patch=8，文字与模板合计4个位置。

| 边长 | 视觉token | prefill长度 | 实际K/V字节 | 解析式字节 | 续算与完整重算logits最大误差 |
|---|---:|---:|---:|---:|---:|
| 32 | 16 | 20 | 10240 | 10240 | 8.941e−8 |
| 64 | 64 | 68 | 34816 | 34816 | 8.941e−8 |
| 128 | 256 | 260 | 133120 | 133120 | 5.960e−8 |

直接统计`cache.layers`中的keys与values张量元素字节，验证公式。强制续算一个普通token 8，与“原图和完整前缀加这个token”重新forward对齐；同时验证cache长度增加1。这里不采用随机模型生成的答案来证明语义能力。

固定版本`get_image_features`返回按图像分组的列表；本例一张图，在计时外stack成`[1,N,64]`检查shape。`DynamicCache`可原地增长，下一次独立试验要重新prefill，不能无意复用已增长的对象。

## 23.5 真机计时的边界

CUDA events分别计视觉塔加连接器、完整prefill，以及8次强制普通token decode的平均。prefill先预热5次，测5组各20次；decode每组建立新cache，首组丢弃、后5组取中位。

| 边长 | 视觉加连接器 ms | 完整prefill ms | 每次decode平均 ms |
|---|---:|---:|---:|
| 32 | .738 | 5.165 | 3.631 |
| 64 | .745 | 5.176 | 3.644 |
| 128 | .748 | 5.190 | 3.654 |

两种prefill范围是独立调用，完整prefill已经包含视觉部分，不能相加。这些小模型时间几乎不随长度改变，不能声称实测了生产VLM的长序列延迟增长；KV字节增长则已直接验证。CUDA事件窗口在这种多次小kernel、CPU发起调用的路径中也可能包含GPU等待后续launch的间隙，不能解释成纯矩阵计算时间。

本例不含下载、图像解码、网络、排队或并发；不测HTTP TTFT、goodput或质量。实际服务需在代表性图片/帧数、文本、输出长度分布下测延迟分位数和容量，再用同样协议比较缓存与部署方案。

## 23.6 思考题

1. 文本只有十几个token，为什么请求仍可能耗尽上下文预算？
2. decode不重跑视觉塔，为什么视觉token仍有成本？
3. 本例prefill时间几乎不变，能否推出分辨率对生产延迟无影响？

> 📖 **参考答案**：[Q1](../../qa/23-vlm-inference-qa.md#q1) · [Q2](../../qa/23-vlm-inference-qa.md#q2) · [Q3](../../qa/23-vlm-inference-qa.md#q3)

## 23.7 参考资料

查阅日期：2026-10-13。接口与实验固定transformers4.55.2。

- [HF LLaVA源码](https://github.com/huggingface/transformers/blob/v4.55.2/src/transformers/models/llava/modeling_llava.py)：视觉插入与cache传递。
- [HF cache源码](https://github.com/huggingface/transformers/blob/v4.55.2/src/transformers/cache_utils.py)：DynamicLayer实际张量布局与增长；字节公式另经实验验证。
- [LLaVA原始论文](https://arxiv.org/abs/2304.08485)：视觉连接语言的架构背景，不以本章随机模型复现论文质量。

[^ttft]: [TTFT](../../glossary.md#ttft)。

## 附录：代码与真实输出

<!-- CODE:exercises/05-inference/23_inference.py START -->
```python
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
```
<!-- CODE:exercises/05-inference/23_inference.py END -->

<!-- OUTPUT:exercises/05-inference/outputs/23_inference.txt START -->
```text
GPU=NVIDIA GeForce RTX 5090, torch=2.8.0a0+5228986c39.nv25.05, transformers=4.55.2; FP32, eager, random tiny HF LLaVA, DynamicCache
size=32, visual_tokens=16, prefix_length=20, projected_features=[1, 16, 64], KV_tensor_bytes=10240, analytical_bytes=10240, cached_vs_full_next_logits_error=8.941e-08
  actual batch1 CUDA events: visual_plus_connector_median_ms=0.738, full_prefill_median_ms=5.165, forced8_decode_avg_ms_median=3.631
  两个prefill计时是独立调用，不能相加；decode强制固定普通token，不是生成质量/HTTP TTFT。
size=64, visual_tokens=64, prefix_length=68, projected_features=[1, 64, 64], KV_tensor_bytes=34816, analytical_bytes=34816, cached_vs_full_next_logits_error=8.941e-08
  actual batch1 CUDA events: visual_plus_connector_median_ms=0.745, full_prefill_median_ms=5.176, forced8_decode_avg_ms_median=3.644
  两个prefill计时是独立调用，不能相加；decode强制固定普通token，不是生成质量/HTTP TTFT。
size=128, visual_tokens=256, prefix_length=260, projected_features=[1, 256, 64], KV_tensor_bytes=133120, analytical_bytes=133120, cached_vs_full_next_logits_error=5.960e-08
  actual batch1 CUDA events: visual_plus_connector_median_ms=0.748, full_prefill_median_ms=5.190, forced8_decode_avg_ms_median=3.654
  两个prefill计时是独立调用，不能相加；decode强制固定普通token，不是生成质量/HTTP TTFT。
KV字节仅统计实际K/V tensor，不含视觉特征、logits、输入、allocator缓存与服务调度开销。
```
<!-- OUTPUT:exercises/05-inference/outputs/23_inference.txt END -->
