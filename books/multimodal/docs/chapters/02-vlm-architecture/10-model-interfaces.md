# 第 10 章 主流模型拆解：比较接口，先固定版本

> 从文本世界类比：两个模型都叫decoder-only，并不保证tokenizer、position、cache或loss接口相同；VLM还多一套视觉接口。

## 10.1 比较范围与证据

本章比较Qwen2.5-VL、InternVL2.5、原始LLaVA-OneVision和Gemma3，不宣称覆盖最新系列。
前三个checkpoint只读取固定SHA的公开config，不加载权重，也不执行remote modeling代码。
Gemma3使用论文与transformers4.55.2源码，实验实际运行随机小配置的projector。
没有四模型质量、吞吐或榜单排名。

| 固定配置 | 本章审计SHA前缀 | 视觉hidden | 语言hidden |
|---|---|---:|---:|
| Qwen2.5-VL-3B-Instruct | 66285546 | 1280 | 2048 |
| InternVL2_5-2B | 573169ee | 1024 | 2048 |
| llava-onevision-qwen2-0.5b-ov-hf | 74dd0bf8 | 1152 | 896 |

完整SHA在代码/日志及参考链接中。hidden是通道维，不是模型参数量。
配置字段名也不同：本章Qwen存语言字段于根节点，InternVL用llm_config，OneVision用text_config。
只读取某个统一键可能得到None，并非该模型没有语言塔。

## 10.2 三段结构相同，边界不同

```mermaid
flowchart LR
    P["processor：像素/视图/顺序"] --> V["视觉塔：patch/位置/attention"] --> C["连接器：压缩/映射"] --> L["LLM：占位/位置/mask"]
    P --> B["必须逐边界检查shape与语义契约"]
    V --> B
    C --> B
    L --> B
```

| 系列（本章范围） | 视觉组织 | 连接/压缩 | 接入重点 |
|---|---|---|---|
| Qwen2.5-VL | 动态整图、空间位置与窗口/全局attention | 相邻2×2特征拼接+MLP | grid、merge后占位、M-RoPE/时间 |
| InternVL2.5 | 固定tile尺寸的动态高分辨率视图 | pixel unshuffle[^unshuffle]+MLP | tile数、thumbnail、特征顺序 |
| LLaVA-OneVision | SigLIP，图/多图/视频视图策略 | 两层MLP，按场景组织/压缩 | AnyRes、选层、CLS策略与拼接 |
| Gemma3多模态版本 | 固定视觉输入，Pan & Scan可增加views | average pooling、norm与projection | 每view soft tokens与图像区域mask |

方法由论文和对应实现/配置核对。[1]–[7] 相同“MLP”不能说明输入信息相同。

[^unshuffle]: [Pixel unshuffle](../../glossary.md#pixel-unshuffle)

## 10.3 Qwen2.5-VL：merge与位置是一套契约

固定3B配置patch14、spatial merge2、out_hidden_size2048，与语言hidden2048匹配。[4]
报告说明2×2相邻视觉特征分组、拼接后两层MLP映射，并在视觉塔使用窗口与部分全局attention。[1]
它与上一章实测位置接口连接：grid/时间与合并后视觉序列必须一致。
本章没有执行3B forward；第8章实际小塔是Qwen2-VL，不能把那次输出称为2.5-VL质量复现。

## 10.4 InternVL2.5：pixel unshuffle不是平均池化

原论文使用448² tile，patch14产生32×32=1024空间特征，再通过pixel unshuffle减少到256个位置。[2]
固定2B配置也有force_image_size448、patch14、downsample_ratio0.5。[5]
pixel unshuffle把局部空间元素重新组织到通道，后续MLP映射；
单独的重排没有把局部元素求平均，因此不要与Gemma3的average pooling混为一谈。
实际pixel顺序和transpose实现需看选定源码，本章只查阅作者实现，没有运行完整InternVL。

一个容易误读的配置：2B checkpoint中vision_config.model_type为`intern_vit_6b`，
但这只是该配置的类型字符串，不能据此断言此checkpoint含6B视觉参数。
实际参数量需要按具体配置实例化/统计或查准确模型卡。

## 10.5 OneVision：选层与“full”含义依赖视觉塔

固定HF配置image_size384、patch14、SigLIP hidden1152，选层−1、strategy=full。[6]
SigLIP没有常规CLIP那样的CLS空间前缀，第4章已验证小塔接口；
不能把CLIP“default去第一个CLS”的习惯强行套过来。
本配置空间网格floor(384/14)=27，每view729patch；原论文也明确给出384²对应729。[3]
原论文为图/多图/视频安排不同视觉组织，并使用AnyRes与压缩策略。
729是一个view的视觉塔空间数，不是所有请求的最终LLM视觉token数。

## 10.6 Gemma3：每view固定soft tokens，不等于每请求固定

报告将视觉表示压缩到每view256个soft tokens，Pan & Scan可增加局部视图。[7]
固定HF实现进行avg pool、RMSNorm及线性投影。[8]
不能用“256 token/图”忽略新增crop，也不能仅数LLM向量就忽略高分辨率视觉塔开销。

本机随机小配置image32、patch4、视觉网格8×8、输出4×4，共16个soft tokens。
独立构造projector时投影权重初始为0；我们明确设随机权重，避免零输出掩盖错误。
实际HF projector与独立“2×2平均 → RMS normalize → 投影”输出误差7.451e−8，输入梯度误差4.470e−8。
向每个pool区域加正负抵消扰动，输入变化0.1而输出变化仅5.960e−8。
这验证池化映射不能区分所有局部变化；不证明OCR会掉多少点，也不否定视觉塔已编码上下文。
实验没有下载Gemma checkpoint、运行SigLIP或生成文本。

## 10.7 怎样做公平比较

首先固定checkpoint/revision、processor、图片与视图预算、prompt、输出长度和解码。
然后在同任务与评分规则下比较质量，再测端到端时间/显存，记录CPU解码与视觉处理边界。
仅拿两个参数规模名字或每view token数无法得出部署成本/质量排名。
config审计、随机模块功能测试、预训练模型质量评测是不同证据层。

## 10.8 思考题

1. 为什么固定checkpoint SHA还不够保证端到端复现？
2. InternVL pixel unshuffle与Gemma average pooling在信息操作上有什么差异？
3. 729或256为什么不能直接当多图请求总token数？

> 📖 **参考答案**：[Q1](../../qa/10-model-interfaces-qa.md#q1) · [Q2](../../qa/10-model-interfaces-qa.md#q2) · [Q3](../../qa/10-model-interfaces-qa.md#q3)

## 10.9 一手资料

查阅日期：2026-10-12至13。参数由固定config实际下载核对；结构由论文与实现交叉核对，榜单未引用。

1. [Qwen2.5-VL报告](https://arxiv.org/html/2502.13923v1)。
2. [InternVL2.5报告§2–3](https://arxiv.org/html/2412.05271v2)。
3. [LLaVA-OneVision原论文§3](https://arxiv.org/html/2408.03326v3)。
4. [Qwen3B固定config](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/66285546d2b821cf421d4f5eb2576359d3770cd3/config.json)。
5. [InternVL2B固定config](https://huggingface.co/OpenGVLab/InternVL2_5-2B/blob/573169ee54df216786bb9a189e9a32a060a008cf/config.json)；[作者模型实现](https://github.com/OpenGVLab/InternVL/blob/main/internvl_chat/internvl/model/internvl_chat/modeling_internvl_chat.py)仅为查阅时main。
6. [OneVision固定config](https://huggingface.co/llava-hf/llava-onevision-qwen2-0.5b-ov-hf/blob/74dd0bf867a4cda7950c17663794267c60cf4b40/config.json)；[HF v4.55.2实现](https://github.com/huggingface/transformers/blob/v4.55.2/src/transformers/models/llava_onevision/modeling_llava_onevision.py)。
7. [Gemma3报告§5.5](https://arxiv.org/html/2503.19786v1)。
8. [HF v4.55.2 Gemma3](https://github.com/huggingface/transformers/blob/v4.55.2/src/transformers/models/gemma3/modeling_gemma3.py)。

## 10.10 附录：代码与真实输出

本书目录运行 `python scripts/run_exercises.py 10`，需联网读三个公开固定config，无需权重或认证；projector CUDA优先、CPU可回退。

<!-- CODE:exercises/02-vlm-architecture/10_model_interfaces.py START -->
```python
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
```
<!-- CODE:exercises/02-vlm-architecture/10_model_interfaces.py END -->

<!-- OUTPUT:exercises/02-vlm-architecture/outputs/10_model_interfaces.txt START -->
```text
checkpoint=Qwen/Qwen2.5-VL-3B-Instruct, revision=66285546d2b821cf421d4f5eb2576359d3770cd3, model_type=qwen2_5_vl, vision={'patch_size': 14, 'hidden_size': 1280, 'out_hidden_size': 2048, 'spatial_merge_size': 2}, language_hidden=2048, extra={}
checkpoint=OpenGVLab/InternVL2_5-2B, revision=573169ee54df216786bb9a189e9a32a060a008cf, model_type=internvl_chat, vision={'image_size': 448, 'patch_size': 14, 'hidden_size': 1024, 'model_type': 'intern_vit_6b'}, language_hidden=2048, extra={'force_image_size': 448, 'downsample_ratio': 0.5}
checkpoint=llava-hf/llava-onevision-qwen2-0.5b-ov-hf, revision=74dd0bf867a4cda7950c17663794267c60cf4b40, model_type=llava_onevision, vision={'image_size': 384, 'patch_size': 14, 'hidden_size': 1152, 'model_type': 'siglip_vision_model'}, language_hidden=896, extra={'vision_feature_layer': -1, 'vision_feature_select_strategy': 'full'}
配置下载不加载权重，不import remote modeling代码；三条固定SHA配置快照。
Gemma3 tiny projector device=cuda, transformers=4.55.2: [1,64,32]->[1, 16, 48], pooling_kernel=2, output_error=7.451e-08, input_grad_error=4.470e-08
zero-mean within-pool perturbation: input_change=.1, projected_max_change=5.960e-08; shows pooling non-injectivity, not OCR accuracy
Gemma3未下载checkpoint；此处实际运行固定HF小配置projector，不是四模型完整质量/速度对比。
```
<!-- OUTPUT:exercises/02-vlm-architecture/outputs/10_model_interfaces.txt END -->
