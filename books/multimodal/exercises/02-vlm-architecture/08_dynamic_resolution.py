"""真实Qwen2-VL processor/随机视觉塔；另验跨样本隔离attention数学。"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import sample_image
import torch
import torch.nn.functional as F
import transformers
from transformers import Qwen2VLImageProcessor
from transformers.models.qwen2_vl.configuration_qwen2_vl import Qwen2VLVisionConfig
from transformers.models.qwen2_vl.modeling_qwen2_vl import Qwen2VisionTransformerPretrainedModel


def main():
    torch.manual_seed(8); torch.set_num_threads(1)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    p=14; merge=2; factor=p*merge; low=factor*factor; high=low*64
    processor=Qwen2VLImageProcessor(patch_size=p,merge_size=merge,temporal_patch_size=2,
                                   min_pixels=low,max_pixels=high)
    cfg=Qwen2VLVisionConfig(depth=2,embed_dim=32,hidden_size=48,num_heads=4,mlp_ratio=2,
                           patch_size=p,spatial_merge_size=merge,temporal_patch_size=2)
    cfg._attn_implementation='eager'
    model=Qwen2VisionTransformerPretrainedModel(cfg).to(device).eval()
    image=sample_image(verbose=False)
    print(f'transformers={transformers.__version__}; vision device={device}; random depth=2 embed=32 output=48, eager attention')
    print(f'explicit patch={p}, spatial_merge={merge}, temporal_patch=2, pixels=[{low},{high}]')
    for width,height in [(56,56),(112,56),(224,112),(1000,500)]:
        enc=processor(images=image.resize((width,height)),return_tensors='pt')
        t,h,w=enc.image_grid_thw[0].tolist(); patches=t*h*w; final=patches//merge**2
        assert t==1 and h%merge==0 and w%merge==0
        assert enc.pixel_values.shape==(patches,3*2*p*p)
        assert low<=h*p*w*p<=high
        with torch.no_grad(): output=model(enc.pixel_values.to(device),enc.image_grid_thw.to(device))
        assert output.shape==(final,48) and torch.isfinite(output).all()
        print(f'input_WH={[width,height]}, resized_WH={[w*p,h*p]}, grid_THW={[t,h,w]}, raw_patches={patches}, processor_tensor={list(enc.pixel_values.shape)}, merged_features={list(output.shape)}')
    # 仅隔离attention的最小模型，不声称复现NaViT位置/池化/训练。
    lengths=[3,5]; total=sum(lengths)
    q=torch.randn(1,1,total,8,device=device,dtype=torch.float64)
    k=torch.randn_like(q); v=torch.randn_like(q)
    owner=torch.repeat_interleave(torch.arange(2,device=device),torch.tensor(lengths,device=device))
    mask=owner[:,None]==owner[None,:]
    packed=F.scaled_dot_product_attention(q,k,v,attn_mask=mask)
    separate=[]; begin=0
    for length in lengths:
        stop=begin+length
        separate.append(F.scaled_dot_product_attention(q[:,:,begin:stop],k[:,:,begin:stop],v[:,:,begin:stop]))
        begin=stop
    expected=torch.cat(separate,2)
    torch.testing.assert_close(packed,expected,rtol=1e-12,atol=1e-12)
    unmasked=F.scaled_dot_product_attention(q,k,v)
    assert (unmasked-expected).abs().max()>1e-3
    print(f'packed attention lengths={lengths}: block_mask max_error={(packed-expected).abs().max().item():.3e}, no_mask_error={(unmasked-expected).abs().max().item():.6f}; allowed_pairs={sum(n*n for n in lengths)}, dense_shape_pairs={total*total}')
    print('Qwen输出为真实随机视觉塔merger特征，不是完整LLM input_ids；未评估OCR/NaViT训练/AnyRes实现或吞吐。')


if __name__=='__main__': main()
