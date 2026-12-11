# 第 8 章 动态分辨率：原图、patch、merge与tile

> 从文本世界类比：文本长度随内容变化；视觉序列也可以变长，但像素采样、位置与压缩决定了长度背后的信息。

## 8.1 “动态”描述的是哪一步

动态分辨率[^dynamic]没有统一的单一路径。至少区分整图动态网格、固定大小局部tiles，以及多图patch packing。

[^dynamic]: [动态分辨率](../../glossary.md#dynamic-resolution)

| 路线 | 输入视觉塔的组织 | 数量由什么决定 | 易漏成本 |
|---|---|---|---|
| 直接动态整图 | 对齐后的可变H/W patch网格 | 图像尺寸、像素预算、patch与merge | 视觉塔在merge前仍处理更多patch |
| tiling / AnyRes | 多个局部视图，可能另加overview | 候选画布、tile大小与裁剪 | 全局视图、pad、unpad与拼接规则 |
| NaViT packing | 多图patch放进一个序列 | 每图分辨率、pack长度 | 跨图隔离mask与位置/池化 |

NaViT原论文是视觉训练架构，不能把“变长ViT”都称为NaViT。[1]
Qwen2-VL的Naive Dynamic Resolution与NaViT名字相近，也不是同一方法。[1][2]

## 8.2 Qwen2-VL：数清三个阶段

本章固定transformers4.55.2 `Qwen2VLImageProcessor`与实际随机Qwen2-VL视觉塔。[3][4]
patch14、spatial merge2、temporal patch2；单图按相同帧补齐时间输入，grid_t=1。[2][3]
像素预算显式设为[784,50,176]，为小实验配置，不是模型默认配置。

```mermaid
flowchart LR
    A["原图 H×W"] --> B["smart resize / 对齐28"] --> C["patch14：grid THW"] --> D["视觉Transformer"] --> E["2×2空间merger"] --> F["映射到语言hidden的特征"]
```

对于本章图像：原始patch数 `Nt=grid_t*grid_h*grid_w`；合并特征数 `Nv=Nt/4`。
processor的flatten pixel tensor行数为Nt，每行3×2×14²=1,176个值；这不是Nv行embedding。
实际视觉塔merger输出[Nv,48]，48是本章随机小配置的语言侧维度。
完整模型还需要边界符/文本与占位符处理，本章没有数最终input_ids。

| 原图W×H | 对齐后W×H | grid(T,H,W) | 原始patch数 | merger输出数 |
|---|---|---|---:|---:|
| 56×56 | 56×56 | (1,4,4) | 16 | 4 |
| 112×56 | 112×56 | (1,4,8) | 32 | 8 |
| 224×112 | 224×112 | (1,8,16) | 128 | 32 |
| 1000×500 | 308×140 | (1,10,22) | 220 | 55 |

前三项原本已满足实验对齐/预算，最后一项实际缩小。
原图比例2:1，对齐后308:140并非精确2:1：整数网格舍入带来差异。
“native”不保证所有原始像素原封不动进入模型，也不表示无大小限制。

## 8.3 2×2 merge省在哪里

原论文与固定实现均使用相邻空间特征合并再映射语言维度。[2][4]
它减少后续接口的向量数量，不等于视觉塔每一层都只看Nv个patch。
如果视觉塔先在Nt个特征上计算，再merge到Nv，不能把Nt侧成本也除4。
merger还包含学习到的变换，不应只称为原图四像素平均。
该接口节省是否损害任务质量，需要训练后模型和目标评测；随机小塔只验证功能。

## 8.4 AnyRes与tiling：不要漏掉overview

查阅时LLaVA作者`process_anyres_image`选择候选分辨率、resize+pad、切局部视图，
并将额外整图缩放视图放在局部视图前。[5]
后续feature拼接、去padding和特殊分隔会影响最终token数。
这是指定函数的查阅结果，不是所有tiling模型的通用规定。

一个教学算术例：448×224画布切成两个224² tile，再加一个224² overview，
patch16时3个视图各196patch，共588个原始patch。
如果只算两块会得到392，漏了overview；如果算448×224整图则也是392，
但两种视觉计算及上下文关系并不等价。
本章未执行该AnyRes函数，588是说明漏项的计算示例，不是实际模型LLM token数。

## 8.5 NaViT：pack在一起还要隔离

NaViT原论文将不同图的patch打包，使用attention mask防止跨样本读取，
并定义相应位置与按图池化。[1]
本章只验证隔离attention机制：两图长度3、5，用同owner block mask运行一次SDPA，
与分别计算后拼接最大误差2.220e−16；不加mask误差0.767772。
这不是完整NaViT，未实现其位置编码、池化或训练。

允许pair数为3²+5²=34，dense 8×8张量形状却有64元素。
mask屏蔽不自动保证backend只计算34对或不分配64元素；稀疏/变长kernel需另外验证。
形状节省、数学隔离和实际吞吐是三件需要分别测量的事。

## 8.6 预算与细节怎样取舍

先根据任务找最小可辨信息，再选择像素上限/tile预算，最后比较质量与成本曲线。
预算越大不保证更好：低清图放大无新增原始细节，更多无关背景也会占token。
多图/视频需要总预算，单图上限不能限制整个请求的总token数。
实际统计应记录原始尺寸、对齐尺寸、grid、merge数与最终占位符，避免跨阶段混算。
本章没有OCR质量、生产显存、吞吐或AnyRes/NaViT完整复现结论。

## 8.7 思考题

1. 为何本章processor输出220行，而视觉塔输出55行？
2. “原生分辨率”为什么仍可能改变比例和采样？
3. pack mask允许34对，能否宣称硬件只算34对？
4. tiling预算为什么要确认overview、unpad与分隔符？

> 📖 **参考答案**：[Q1](../../qa/08-dynamic-resolution-qa.md#q1) · [Q2](../../qa/08-dynamic-resolution-qa.md#q2) · [Q3](../../qa/08-dynamic-resolution-qa.md#q3) · [Q4](../../qa/08-dynamic-resolution-qa.md#q4)

## 8.8 一手资料

查阅日期：2026-10-12。Qwen结构与处理规则交叉核对论文/固定源码；NaViT/AnyRes未完整复现。

1. [NaViT原论文§2](https://arxiv.org/html/2307.06304v1)：packing、mask、位置与池化。
2. [Qwen2-VL原论文§2.1](https://arxiv.org/html/2409.12191v2)：动态分辨率与图像/视频接口。
3. [transformers v4.55.2 Qwen2-VL processor](https://github.com/huggingface/transformers/blob/v4.55.2/src/transformers/models/qwen2_vl/image_processing_qwen2_vl.py)。
4. [transformers v4.55.2 Qwen2-VL视觉实现](https://github.com/huggingface/transformers/blob/v4.55.2/src/transformers/models/qwen2_vl/modeling_qwen2_vl.py)。
5. [LLaVA作者mm_utils](https://github.com/haotian-liu/LLaVA/blob/main/llava/mm_utils.py)：查阅时main的AnyRes函数，非固定提交。

## 8.9 附录：代码与真实输出

本书目录运行 `python scripts/run_exercises.py 08`，CPU预处理、CUDA优先视觉前向，无需权重；公共图片可回退。

<!-- CODE:exercises/02-vlm-architecture/08_dynamic_resolution.py START -->
```python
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
```
<!-- CODE:exercises/02-vlm-architecture/08_dynamic_resolution.py END -->

<!-- OUTPUT:exercises/02-vlm-architecture/outputs/08_dynamic_resolution.txt START -->
```text
transformers=4.55.2; vision device=cuda; random depth=2 embed=32 output=48, eager attention
explicit patch=14, spatial_merge=2, temporal_patch=2, pixels=[784,50176]
input_WH=[56, 56], resized_WH=[56, 56], grid_THW=[1, 4, 4], raw_patches=16, processor_tensor=[16, 1176], merged_features=[4, 48]
input_WH=[112, 56], resized_WH=[112, 56], grid_THW=[1, 4, 8], raw_patches=32, processor_tensor=[32, 1176], merged_features=[8, 48]
input_WH=[224, 112], resized_WH=[224, 112], grid_THW=[1, 8, 16], raw_patches=128, processor_tensor=[128, 1176], merged_features=[32, 48]
input_WH=[1000, 500], resized_WH=[308, 140], grid_THW=[1, 10, 22], raw_patches=220, processor_tensor=[220, 1176], merged_features=[55, 48]
packed attention lengths=[3, 5]: block_mask max_error=2.220e-16, no_mask_error=0.767772; allowed_pairs=34, dense_shape_pairs=64
Qwen输出为真实随机视觉塔merger特征，不是完整LLM input_ids；未评估OCR/NaViT训练/AnyRes实现或吞吐。
```
<!-- OUTPUT:exercises/02-vlm-architecture/outputs/08_dynamic_resolution.txt END -->
