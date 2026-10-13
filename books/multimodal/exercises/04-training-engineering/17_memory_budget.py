"""GPU FP32 tiny HF LLaVA训练峰值；预算不等于生产VLM容量规划。"""
import torch
import transformers
from transformers import CLIPVisionConfig,LlamaConfig,LlavaConfig,LlavaForConditionalGeneration


def trial(size,freeze_vision):
    torch.manual_seed(17)
    vision=CLIPVisionConfig(image_size=size,patch_size=8,hidden_size=64,intermediate_size=128,
                           num_hidden_layers=2,num_attention_heads=4,attention_dropout=0.)
    text=LlamaConfig(vocab_size=64,hidden_size=64,intermediate_size=128,num_hidden_layers=2,
                     num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=512,
                     attention_dropout=0.,pad_token_id=0)
    cfg=LlavaConfig(vision_config=vision.to_dict(),text_config=text.to_dict(),image_token_index=63,
                    image_seq_length=(size//8)**2,vision_feature_layer=-2,vision_feature_select_strategy='default')
    cfg._attn_implementation='eager'
    model=LlavaForConditionalGeneration(cfg).cuda().train()
    model.vision_tower.requires_grad_(not freeze_vision)
    n=(size//8)**2; ids=torch.tensor([[1]+[63]*n+[7,8,9]]*2,device='cuda')
    labels=torch.full_like(ids,-100); labels[:,-2:]=ids[:,-2:]
    pixels=torch.randn(2,3,size,size,device='cuda'); attention=torch.ones_like(ids)
    optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=.001,foreach=False)
    def step():
        optimizer.zero_grad(set_to_none=True)
        loss=model(input_ids=ids,pixel_values=pixels,attention_mask=attention,labels=labels,use_cache=False).loss
        loss.backward(); optimizer.step()
        return loss.detach()
    step(); optimizer.zero_grad(set_to_none=True); torch.cuda.synchronize()
    param_bytes=sum(p.numel()*p.element_size() for p in model.parameters())
    grad_budget=sum(p.numel()*p.element_size() for p in model.parameters() if p.requires_grad)
    moment_bytes=sum(t.numel()*t.element_size() for state in optimizer.state.values()
                     for key,t in state.items() if key in ('exp_avg','exp_avg_sq'))
    torch.cuda.reset_peak_memory_stats()
    start=torch.cuda.memory_allocated(); loss=step(); torch.cuda.synchronize()
    peak=torch.cuda.max_memory_allocated(); reserved=torch.cuda.max_memory_reserved()
    assert torch.isfinite(loss) and peak>=start
    parts={name:sum(p.numel()*p.element_size() for p in getattr(model,name).parameters())
           for name in ('vision_tower','multi_modal_projector','language_model','lm_head')}
    actual_grad=sum(p.grad.numel()*p.grad.element_size() for p in model.parameters() if p.grad is not None)
    # 选倒数第二层特征会令最后视觉block无梯度；预算与实际需分开。
    assert actual_grad<=grad_budget
    print(f'size={size}, patches={n}, language_sequence={n+4}, freeze_vision={freeze_vision}: param_bytes={param_bytes}, grad_if_all_trainable_used={grad_budget}, actual_grad_bytes={actual_grad}, Adam_moment_bytes={moment_bytes}, part_bytes={parts}')
    print(f'  FP32 batch=2 full_step: start_allocated_MiB={start/2**20:.3f}, peak_allocated_MiB={peak/2**20:.3f}, peak_reserved_MiB={reserved/2**20:.3f}, loss={loss.item():.6f}; effective_targets=4')
    return peak-start


def main():
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required for actual memory measurement')
    torch.set_num_threads(1); torch.backends.cuda.matmul.allow_tf32=False
    print(f'GPU={torch.cuda.get_device_name()}, torch={torch.__version__}, transformers={transformers.__version__}; FP32, eager attention, random tiny models')
    for size,freeze in [(32,False),(64,False),(128,False),(128,True)]:
        trial(size,freeze)
    print('每次trial函数结束释放对象，但allocator reserved可保留前次缓存；allocated与reserved不得混用。')
    print('无AMP/checkpoint/offload/分布式，未测生产模型容量或吞吐；随机loss不代表语义质量。')


if __name__=='__main__': main()
