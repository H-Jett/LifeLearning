"""真实HF小VLM的视觉/语言weight-only INT8存储；forward反量化为FP32，无INT8 kernel。"""
import copy
import torch
import transformers
from torch import nn
from torch.nn import functional as F
from transformers import CLIPVisionConfig,LlamaConfig,LlavaConfig,LlavaForConditionalGeneration


def quantize(weight,per_row):
    scale=weight.abs().amax(-1,keepdim=True) if per_row else weight.abs().max()
    scale=(scale/127).clamp_min(1e-12)
    q=(weight/scale).round().clamp(-127,127).to(torch.int8)
    return q,scale


class StoredInt8Linear(nn.Module):
    def __init__(self,linear):
        super().__init__()
        q,s=quantize(linear.weight.detach(),True)
        self.register_buffer('qweight',q); self.register_buffer('scale',s)
        self.register_buffer('bias',None if linear.bias is None else linear.bias.detach().clone())
    def forward(self,x): return F.linear(x,self.qweight.float()*self.scale,self.bias)


def replace_linears(module):
    count=0
    for name,child in list(module.named_children()):
        if isinstance(child,nn.Linear):
            setattr(module,name,StoredInt8Linear(child)); count+=1
        else: count+=replace_linears(child)
    return count


def payload(module):
    return sum(t.numel()*t.element_size() for t in list(module.parameters())+list(module.buffers()))


@torch.inference_mode()
def main():
    torch.set_num_threads(1); torch.manual_seed(26)
    weight=torch.randn(4,16)*torch.tensor([.01,.1,1.,10.])[:,None]
    for per_row in [False,True]:
        q,s=quantize(weight,per_row); error=((q.float()*s)-weight).square().mean(-1).sqrt()
        relative=error/weight.square().mean(-1).sqrt()
        print(f'controlled row scales: per_row={per_row}, per_row_relative_RMSE={relative.tolist()}, stored_weight_plus_scale_bytes={q.numel()+s.numel()*4}, original_FP32_bytes={weight.numel()*4}')
    calibrated_scale=torch.tensor(1./127)
    shifted=torch.linspace(-20,20,401)
    integer=(shifted/calibrated_scale).round().clamp(-127,127)
    saturation=(shifted.abs()>1).float().mean().item()
    print(f'ANALYTICAL toy activation calibration range=[-1,1], evaluation range=[-20,20], out_of_range_fraction={saturation:.6f}, dequantized_max={(integer*calibrated_scale).abs().max().item()}')
    v=CLIPVisionConfig(image_size=16,patch_size=8,hidden_size=16,intermediate_size=32,
                      num_hidden_layers=2,num_attention_heads=2,attention_dropout=0.)
    l=LlamaConfig(vocab_size=32,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
                 num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=32,pad_token_id=0)
    cfg=LlavaConfig(vision_config=v.to_dict(),text_config=l.to_dict(),image_token_index=31,
                    image_seq_length=4,vision_feature_layer=-2,vision_feature_select_strategy='default')
    cfg._attn_implementation='eager'
    model=LlavaForConditionalGeneration(cfg).eval()
    ids=torch.tensor([[1,31,31,31,31,2,3],[1,31,31,31,31,4,5]])
    pixels=torch.randn(2,3,16,16)
    args={'input_ids':ids,'pixel_values':pixels,'attention_mask':torch.ones_like(ids),'use_cache':False}
    reference=model(**args).logits; full_bytes=payload(model)
    print(f'actual CPU FP32 tiny HF LLaVA, torch={torch.__version__}, transformers={transformers.__version__}, model_tensor_payload_bytes={full_bytes}')
    for name in ['vision_only','language_only','vision_connector_language']:
        quantized=copy.deepcopy(model); replaced=0
        if name in ('vision_only','vision_connector_language'): replaced+=replace_linears(quantized.vision_tower)
        if name=='vision_connector_language': replaced+=replace_linears(quantized.multi_modal_projector)
        if name in ('language_only','vision_connector_language'):
            replaced+=replace_linears(quantized.language_model)
            # 输出头本身是Linear，不是它的子模块。
            quantized.lm_head=StoredInt8Linear(quantized.lm_head); replaced+=1
        output=quantized(**args).logits
        err=(output-reference).abs().max().item(); rel=(output-reference).norm()/reference.norm()
        assert torch.isfinite(output).all() and err<.1
        agree=(output[:,-1].argmax(-1)==reference[:,-1].argmax(-1)).float().mean().item()
        print(f'{name}: replaced_linears={replaced}, tensor_payload_bytes={payload(quantized)}, logits_max_error={err:.6f}, logits_relative_L2={rel.item():.6f}, two_last_position_argmax_agreement={agree:.2f}')
    print('weight-only存储：保留conv、embedding、norm等原dtype；每次forward反量化到FP32并创建临时权重，未运行原生INT8算子。')
    print('payload不含临时反量化、allocator、KV或并行副本；两样本随机logits一致率不等于视觉任务质量、端侧容量或速度。未复现AWQ/SmoothQuant。')


if __name__=='__main__': main()
