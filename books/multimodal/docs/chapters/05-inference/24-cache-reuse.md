# 第24章 · 缓存与复用：相同图片不等于相同前缀

用户围绕同一张图追问，视觉特征可能复用，LLM前缀也可能复用，但两者的命中条件不同。先说清缓存在哪个计算边界，才能设计正确的键。

## 24.1 区分三类缓存

| 缓存对象 | 主要依赖 | 可能省去的工作 |
|---|---|---|
| 解码/预处理结果 | 图片内容、尺寸/裁剪/增强与processor版本 | CPU读取、解码或预处理 |
| 视觉或连接器特征 | 上述内容、视觉权重/选层；若已投影还依赖连接器 | 视觉前向或视觉加投影 |
| LLM prefix K/V[^prefix] | 完整合法前缀、视觉内容/顺序、位置、LM及adapter和布局 | 已匹配前缀的LLM prefill |

表中视觉特征假定视觉提取不依赖问题文本，如本例LLaVA；文本条件化提取器还要将该条件计入键。缓存对象和依赖不同，不能用同一个“图片ID”覆盖整个计算图。

```mermaid
flowchart LR
    P[图片内容与processor] --> V[视觉特征键]
    V --> E[视觉特征]
    E --> K[视觉加文本前缀身份]
    T[模板、位置、LM与adapter] --> K
    K --> C[prefix K/V]
    C --> D[独立请求后缀]
```

## 24.2 视觉缓存键需要覆盖计算依赖

URL或文件名可能指向变化的内容；不同图片又可能产生相同占位符token。因此缓存不能只按URL文字或`<image>`序列命中。

本例按预处理后像素的shape、dtype、连续字节与metadata构造SHA256。metadata记录视觉/连接器revision、processor、选层、特征选择和namespace。生产中需要由实际固定模型与配置产生这些身份，不能让字符串标签长期不随权重更新。

这是本例的一种键设计：如果缓存预处理前的文件，则还要将真实解码、颜色空间、resize/裁剪等依赖纳入；如果已用规范化像素作内容身份，处理历史是否另纳入取决于输出契约。随机增强改变输入，训练中不能为了命中率偷偷固定增强。服务内的namespace需遵守约定的复用范围。

模型更新后必须让依赖该权重的缓存失效。缓存投影前特征与投影后特征的失效范围不同，接入LoRA也要看adapter注入位置。

## 24.3 真机：占位相同，图片不同

CPU FP32随机tiny HF LLaVA，16×16图、4个视觉token。请求为A图/问题1、A图/问题2、B图/问题1；A/B使用相反的实际像素张量，文字问题不影响视觉提取。

视觉缓存计数3次请求、1次命中、2次未命中；替换缓存特征后的logits与重新运行视觉塔完全一致，误差均0。两张图片的占位token ID完全相同，但内容键不同；故意把A特征放进B请求，logits最大误差0.417785。

metadata的视觉revision、连接器revision、processor、选层与namespace分别变化时，键均变化。这是键失效的测试，未实际改权重再做数值实验。缓存中特征payload共1024字节；字典没有容量限制、淘汰或并发实现，不能直接当生产缓存。

为对齐而运行的参考重算不计在“缓存请求3次”内，所以不能说整个脚本只调用两次视觉塔。命中计数也不是代表性服务命中率，更不是实测加速比。

## 24.4 Prefix依赖前面的所有上下文

即使当前图片相同，如果system prompt、问题在图片之前的内容、图像顺序或位置不同，图片所在位置的LLM K/V也可能不同。对于插入式因果decoder，一段K/V依赖它前面的合法上下文；同一图片的视觉特征更容易复用，整段K/V则需要匹配完整前缀。

多图时可分别缓存独立视觉特征，再按`[A,B]`或`[B,A]`组合；组合顺序不能忽略。视频还涉及帧采样、时间与grid。相同token ID列表不能表示所有这些模态身份。vLLM查阅时的设计文档也将多模态内容hash等信息放入prefix block身份，并使用父块身份保留前文依赖；本章未运行该引擎。

实际cache保存的是“已经计算到哪”，不一定包含最后一个已采样但尚未forward的token。多轮续算要核对渲染后的模板、历史截断和实际cached length，不能把显示给用户的聊天记录长度直接当cache长度。

## 24.5 真机：两条追问分支

实验先为同一图片的`BOS + 4个视觉位置`计算长度5的K/V，再接两种各长度2的问题后缀。每条分支deepcopy自己的DynamicCache，attention_mask覆盖长度7；两条分支相对完整重算的后缀logits误差分别为`2.980e−8`、`5.960e−8`，原始cache仍为5，各分支为7。

这验证共享逻辑前缀后的独立续算。deepcopy**实际复制了张量**，没有实现零复制页共享、引用计数或引擎APC。直接让两个请求修改同一个动态cache，会让后缀串到一起；生产共享缓存应保持公共前缀的语义不可变，并单独管理可写尾部。

## 24.6 复用是否划算，需要按窗口测

视觉缓存可能省计算，却增加特征storage、hash、传输和淘汰成本；prefix缓存占用的页也会影响新请求可用容量。应同时测缓存命中率、被复用token数、有效内存、TTFT与尾延迟，区分冷缓存、热缓存和新图/重复图的混合分布。

APC主要跳过共享prefill，仍要生成新token，不应把命中当作所有decode工作消失。本章没有任何时延、并发或vLLM/SGLang缓存性能复现。

## 24.7 思考题

1. 同一图片换一个问题，何时可以复用视觉特征，却不能复用图片所在位置的K/V？
2. 为什么缓存投影后的特征需要考虑连接器revision？
3. 将同一DynamicCache传给两个追问分支会有什么问题？

> 📖 **参考答案**：[Q1](../../qa/24-cache-reuse-qa.md#q1) · [Q2](../../qa/24-cache-reuse-qa.md#q2) · [Q3](../../qa/24-cache-reuse-qa.md#q3)

## 24.8 参考资料

查阅日期：2026-10-13。引擎latest页面仅表示查阅时设计，未固定或运行引擎版本。

- [HF4.55.2 LLaVA](https://github.com/huggingface/transformers/blob/v4.55.2/src/transformers/models/llava/modeling_llava.py)与[cache源码](https://github.com/huggingface/transformers/blob/v4.55.2/src/transformers/cache_utils.py)：实际特征接口与动态状态，另由本章实验验证。
- [vLLM prefix缓存设计](https://docs.vllm.ai/en/latest/design/prefix_caching/)与[功能说明](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/)：依赖前缀的块身份、模态hash与prefill复用边界。

[^prefix]: [Prefix caching](../../glossary.md#prefix-caching)。

## 附录：代码与真实输出

<!-- CODE:exercises/05-inference/24_caching.py START -->
```python
"""CPU真实tiny HF LLaVA：视觉缓存键与独立prefix分支，未实现引擎APC。"""
import copy
import hashlib
import json
import torch
import transformers
from transformers import CLIPVisionConfig,LlamaConfig,LlavaConfig,LlavaForConditionalGeneration


def feature_key(pixels,metadata):
    array=pixels.detach().cpu().contiguous().numpy()
    header={'shape':list(array.shape),'dtype':str(array.dtype),**metadata}
    return hashlib.sha256(json.dumps(header,sort_keys=True).encode()+array.tobytes()).hexdigest()


class FeatureCache:
    def __init__(self): self.storage={}; self.hits=0; self.misses=0
    def get(self,key,compute):
        if key in self.storage: self.hits+=1
        else: self.misses+=1; self.storage[key]=compute()
        return self.storage[key]


@torch.inference_mode()
def main():
    torch.set_num_threads(1); torch.manual_seed(24)
    v=CLIPVisionConfig(image_size=16,patch_size=8,hidden_size=16,intermediate_size=32,
                      num_hidden_layers=2,num_attention_heads=2,attention_dropout=0.)
    l=LlamaConfig(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
                 num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=32,pad_token_id=0)
    config=LlavaConfig(vision_config=v.to_dict(),text_config=l.to_dict(),image_token_index=63,
                       image_seq_length=4,vision_feature_layer=-2,vision_feature_select_strategy='default')
    config._attn_implementation='eager'
    model=LlavaForConditionalGeneration(config).eval()
    a=torch.randn(1,3,16,16); b=-a
    metadata={'vision_revision':'tiny-seed24','projector_revision':'tiny-seed24','processor':'synthetic-fixed',
              'feature_layer':-2,'select':'default','namespace':'demo'}
    key_a=feature_key(a,metadata); key_b=feature_key(b,metadata)
    assert key_a!=key_b
    changed=[]
    for field,value in [('vision_revision','new'),('projector_revision','new'),('processor','new'),
                        ('feature_layer',-1),('namespace','other')]:
        other=dict(metadata); other[field]=value
        assert feature_key(a,other)!=key_a; changed.append(field)
    prefix=torch.tensor([[1,63,63,63,63]])
    def visual(pixels): return torch.cat(model.get_image_features(pixels,-2,'default'),0)
    def full(pixels,suffix):
        ids=torch.cat([prefix,suffix],1)
        return model(input_ids=ids,pixel_values=pixels,attention_mask=torch.ones_like(ids),use_cache=False).logits
    def cached_features(pixels,suffix,features):
        ids=torch.cat([prefix,suffix],1); embedded=model.get_input_embeddings()(ids).clone()
        embedded[ids==63]=features
        return model(inputs_embeds=embedded,attention_mask=torch.ones_like(ids),use_cache=False).logits
    cache=FeatureCache(); results=[]
    for pixels,suffix in [(a,torch.tensor([[2,3]])),(a,torch.tensor([[4,5]])),(b,torch.tensor([[2,3]]))]:
        key=feature_key(pixels,metadata)
        features=cache.get(key,lambda:visual(pixels))
        err=(cached_features(pixels,suffix,features)-full(pixels,suffix)).abs().max().item()
        assert err<1e-6; results.append(err)
    bad=(cached_features(b,torch.tensor([[2,3]]),cache.storage[key_a])-full(b,torch.tensor([[2,3]]))).abs().max().item()
    assert bad>1e-5
    print(f'torch={torch.__version__}, transformers={transformers.__version__}; CPU FP32, random tiny HF, actual pixels and model forward')
    print(f'visual cache: requests=3, hits={cache.hits}, misses={cache.misses}, exact_vs_recompute_errors={results}')
    print(f'two images have identical placeholder IDs=True, different_content_keys={key_a!=key_b}, wrong_image_feature_logits_error={bad:.6f}')
    print(f'key invalidation checks={changed}; metadata labels not actual weight-change experiments')
    print(f'feature tensor payload bytes={sum(t.numel()*t.element_size() for t in cache.storage.values())}; unbounded teaching dictionary, no eviction policy')
    # 同图同前缀，两个不同问题分支；DynamicCache会原地增长，先复制每个分支。
    original=model(input_ids=prefix,pixel_values=a,attention_mask=torch.ones_like(prefix),use_cache=True).past_key_values
    errors=[]; lengths=[]
    for suffix in [torch.tensor([[2,3]]),torch.tensor([[4,5]])]:
        branch=copy.deepcopy(original)
        logits=model(input_ids=suffix,past_key_values=branch,
                     attention_mask=torch.ones(1,7,dtype=torch.long),use_cache=True).logits
        err=(logits-full(a,suffix)[:,-2:]).abs().max().item()
        assert err<1e-6; errors.append(err); lengths.append(branch.get_seq_length())
    assert original.get_seq_length()==5 and lengths==[7,7]
    print(f'actual KV prefix branches: original_length={original.get_seq_length()}, branch_lengths={lengths}, logits_errors={errors}')
    print('copy.deepcopy复制K/V作隔离，未实现共享页/refcount/零复制；参考重算另跑，命中计数不代表整个程序只调用两次视觉塔。')
    print('未运行vLLM/SGLang APC、时延/并发或命中率工作负载压测；无随机模型语义质量结论。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/05-inference/24_caching.py END -->

<!-- OUTPUT:exercises/05-inference/outputs/24_caching.txt START -->
```text
torch=2.8.0a0+5228986c39.nv25.05, transformers=4.55.2; CPU FP32, random tiny HF, actual pixels and model forward
visual cache: requests=3, hits=1, misses=2, exact_vs_recompute_errors=[0.0, 0.0, 0.0]
two images have identical placeholder IDs=True, different_content_keys=True, wrong_image_feature_logits_error=0.417785
key invalidation checks=['vision_revision', 'projector_revision', 'processor', 'feature_layer', 'namespace']; metadata labels not actual weight-change experiments
feature tensor payload bytes=1024; unbounded teaching dictionary, no eviction policy
actual KV prefix branches: original_length=5, branch_lengths=[7, 7], logits_errors=[2.9802322387695312e-08, 5.960464477539063e-08]
copy.deepcopy复制K/V作隔离，未实现共享页/refcount/零复制；参考重算另跑，命中计数不代表整个程序只调用两次视觉塔。
未运行vLLM/SGLang APC、时延/并发或命中率工作负载压测；无随机模型语义质量结论。
```
<!-- OUTPUT:exercises/05-inference/outputs/24_caching.txt END -->
