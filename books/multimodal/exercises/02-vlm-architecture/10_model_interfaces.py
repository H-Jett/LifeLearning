"""三个公开checkpoint固定SHA读config；Gemma3真实小projector独立对照。"""
import json
import urllib.request
import torch
import transformers
from transformers import Gemma3Config,Gemma3TextConfig,SiglipVisionConfig
from transformers.models.gemma3.modeling_gemma3 import Gemma3MultiModalProjector


def fetch_json(url):
    with urllib.request.urlopen(url,timeout=30) as response: return json.load(response)


def snapshots():
    revisions={
        'Qwen/Qwen2.5-VL-3B-Instruct':'66285546d2b821cf421d4f5eb2576359d3770cd3',
        'OpenGVLab/InternVL2_5-2B':'573169ee54df216786bb9a189e9a32a060a008cf',
        'llava-hf/llava-onevision-qwen2-0.5b-ov-hf':'74dd0bf867a4cda7950c17663794267c60cf4b40',
    }
    for name,revision in revisions.items():
        config=fetch_json(f'https://huggingface.co/{name}/resolve/{revision}/config.json')
        vision=config.get('vision_config',{}); text=config.get('text_config',config.get('llm_config',config))
        keys=('image_size','patch_size','hidden_size','out_hidden_size','spatial_merge_size','model_type')
        v={k:vision[k] for k in keys if k in vision}
        extra={k:config[k] for k in ('force_image_size','downsample_ratio','vision_feature_layer',
                                      'vision_feature_select_strategy') if k in config}
        print(f'checkpoint={name}, revision={revision}, model_type={config.get("model_type")}, vision={v}, language_hidden={text.get("hidden_size")}, extra={extra}')
    print('配置下载不加载权重，不import remote modeling代码；三条固定SHA配置快照。')


def projector():
    torch.manual_seed(10); torch.set_num_threads(1)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    cfg=Gemma3Config(vision_config=SiglipVisionConfig(image_size=32,patch_size=4,hidden_size=32,
                                                    intermediate_size=64,num_hidden_layers=1,num_attention_heads=4),
                     text_config=Gemma3TextConfig(hidden_size=48,intermediate_size=96,num_hidden_layers=1,
                                                  num_attention_heads=6,num_key_value_heads=2,head_dim=8),
                     mm_tokens_per_image=16)
    module=Gemma3MultiModalProjector(cfg).to(device)
    # 独立构造projector不会执行整个PreTrainedModel.post_init，显式给投影随机权重。
    with torch.no_grad(): module.mm_input_projection_weight.normal_(std=.02)
    x=torch.randn(1,64,32,device=device,requires_grad=True)
    actual=module(x)
    grid=x.reshape(1,8,8,32)
    pooled=grid.reshape(1,4,2,4,2,32).mean(dim=(2,4)).reshape(1,16,32)
    normalized=pooled*torch.rsqrt(pooled.square().mean(-1,keepdim=True)+module.mm_soft_emb_norm.eps)
    expected=(normalized*(1+module.mm_soft_emb_norm.weight))@module.mm_input_projection_weight
    torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6)
    upstream=torch.randn_like(actual)
    ga,=torch.autograd.grad((actual*upstream).sum(),x,retain_graph=True)
    ge,=torch.autograd.grad((expected*upstream).sum(),x)
    torch.testing.assert_close(ga,ge,rtol=1e-5,atol=1e-6)
    delta=torch.zeros_like(grid); delta[:,0::2,0::2]=.1; delta[:,0::2,1::2]=-.1
    altered=module((grid.detach()+delta).reshape_as(x))
    torch.testing.assert_close(altered,actual.detach(),rtol=1e-5,atol=1e-6)
    print(f'Gemma3 tiny projector device={device}, transformers={transformers.__version__}: [1,64,32]->{list(actual.shape)}, pooling_kernel=2, output_error={(actual-expected).abs().max().item():.3e}, input_grad_error={(ga-ge).abs().max().item():.3e}')
    print(f'zero-mean within-pool perturbation: input_change=.1, projected_max_change={(altered-actual.detach()).abs().max().item():.3e}; shows pooling non-injectivity, not OCR accuracy')
    print('Gemma3未下载checkpoint；此处实际运行固定HF小配置projector，不是四模型完整质量/速度对比。')


if __name__=='__main__':
    snapshots(); projector()
