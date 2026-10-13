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
