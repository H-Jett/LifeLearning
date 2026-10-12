# 第 5 章 预处理与分辨率：模型看到的是变换后的图

> 从文本世界类比：tokenizer设置改变文本序列；视觉processor还可能改变几何关系，甚至裁掉答案所在的像素。

## 5.1 输入契约不止一个分辨率

预处理[^preprocessing]将图片转为视觉塔输入，需要明确RGB/通道顺序、几何变换、数值范围和归一化。
一张原图与一个相同shape张量，不代表它们有相同信息。

[^preprocessing]: [视觉预处理](../../glossary.md#preprocessing)

本章实际运行transformers4.55.2的`CLIPImageProcessor`，参数显式固定：
短边224、中心裁剪224×224、bicubic、rescale=1/255，以及该实现的CLIP mean/std。[1]
OpenAI CLIP原始预处理也采用resize、center crop、RGB、tensor与相同归一化参数。[2]
两份源码核对流程；本章没有下载模型权重，不能从这些操作推出识别准确率。

```mermaid
flowchart LR
    I["原图：宽×高、RGB"] --> R["Resize：改变采样/几何"] --> C["Crop：改变可见范围"] --> S["Rescale：0..255到0..1"] --> N["Normalize：逐通道"] --> T["NCHW float tensor"]
```

流程对应本章配置，其他processor可以省略crop、动态缩放或分成多个tile，不要照搬。

## 5.2 Resize、crop与pad分别牺牲什么

短边缩到224的800×400图会成为448×224，再从横向[112,336)取中心224列。
我们在原图最左/右各80列画红色标记，中部为蓝色。实际中心crop红像素数为0；
直接拉伸到224×224时，按明确红色阈值检测到9,856像素。
这个计数是受控图的像素结果，不是检测模型的accuracy。

| 操作 | 保持什么 | 改变什么 |
|---|---|---|
| 等比resize | 宽高比例 | 采样密度、细节 |
| 直接拉伸到方形 | 整图覆盖 | 几何比例与采样 |
| 等比resize+crop | 保留区的比例 | 视野范围，边缘可消失 |
| 等比resize+pad | 内容覆盖与比例 | 额外背景、有效区与坐标 |

本实验只跑前三项中的crop/直接拉伸；pad是几何导读，未做模型对照。
对OCR/定位任务，先确认答案区域仍可见，才谈“模型没学会”。
边框/坐标也必须跟着resize、crop偏移和pad偏移转换，不能直接套原图坐标。

## 5.3 归一化是契约，不是每张图重新统计

本例每个通道按 `z=(pixel/255-mean)/std` 计算；
mean/std为processor固定常量，不是计算当前图片均值使它归零。[1][2]
本机用原始processor像素与独立NumPy公式交叉验证，最大绝对误差1.118e−7。

| 通道 | mean | std |
|---|---:|---:|
| R | 0.48145466 | 0.26862954 |
| G | 0.45782750 | 0.26130258 |
| B | 0.40821073 | 0.27577711 |

输入已是0..1 float时，设置`do_rescale=False`；再次除255会把动态范围压小。[1]
本章受控图正确/错误两种路径最大差异2.521246。
shape与有限性检查都可能仍通过，因此这些检查不能替代数值契约验证。
不要给SigLIP/DINO等其他视觉塔强行使用CLIP常量：读取各自processor配置。

## 5.4 插值、颜色与版本

Pillow resize支持多种resampling方法。[3] 本章显式bicubic；
最近邻、双线性、bicubic的结果不必相同，库/后端的舍入和抗混叠细节也需核对。
本机Pillow11.2.1与当前文档版本不同，因此实验结果以日志中的版本为准，不宣称逐像素跨版本一致。
精度对齐时固定输入、色彩转换、几何参数、插值和数值处理的顺序。

RGB转BGR会交换语义通道；RGBA、灰度、EXIF方向也要按模型接口处理。
这些是输入检查项，本章不声称对所有图片格式做了兼容性测试。

## 5.5 分辨率增加：token数与信息量要分开

可整除的普通ViT、不加CLS、patch16：224²有196 patches，448²有784。
dense attention每head的patch-patch score元素相应为38,416与614,656，增长16倍。
这是本章算术计数；不是GPU时间或峰值显存实测，融合实现不必把整个score矩阵物理存下来。

放大低分辨率图能增加token，但不能恢复原本不存在的文字细节。
第1章的Qwen processor还有对齐与merge规则，不能直接用普通ViT公式算最终LLM token。
第8章会讨论动态分辨率：token预算与保留局部细节之间的取舍。

## 5.6 最小排查顺序

先看原图尺寸、模式和可见目标，再保存/检查processor后的像素；
核对input range、rescale/normalize、输出shape、grid和token预算，最后才定位模型表现。
本例使用公共`sample_image()`跑通真实图输入，受控图用于可解析计数，不给真实照片猜标签。
未测OCR、特征漂移、任务质量或吞吐。

## 5.7 思考题

1. 中心crop与方形拉伸都得到224×224，为什么不能认为输入等价？
2. “normalize后均值为0”在本例是否成立？如何发现重复rescale？
3. 图像边长翻倍，token与dense score分别如何变？它是否保证识别提升？

> 📖 **参考答案**：[Q1](../../qa/05-preprocessing-qa.md#q1) · [Q2](../../qa/05-preprocessing-qa.md#q2) · [Q3](../../qa/05-preprocessing-qa.md#q3)

## 5.8 一手资料

查阅日期：2026-10-12。参数与流程以固定源码、本机实例及原始CLIP实现交叉核对。

1. [transformers v4.55.2 CLIPImageProcessor](https://raw.githubusercontent.com/huggingface/transformers/v4.55.2/src/transformers/models/clip/image_processing_clip.py)。
2. [OpenAI CLIP原始预处理](https://github.com/openai/CLIP/blob/main/clip/clip.py)：查阅时main的`_transform`，未固定提交，不用于跨版本精确复现。
3. [Pillow Image官方文档](https://pillow.readthedocs.io/en/stable/reference/Image.html)：resize/crop与resampling，查阅版本12.3.0，实验11.2.1。

## 5.9 附录：代码与真实输出

本书目录运行 `python scripts/run_exercises.py 05`，仅CPU，无需模型权重；公共示例图片可下载并缓存，失败时使用合成图。

<!-- CODE:exercises/01-vision-basics/05_preprocessing.py START -->
```python
"""固定processor参数，验证预处理数学和信息边界；不下载权重/评估语义。"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import sample_image
import numpy as np
from PIL import Image,ImageDraw
import PIL
import torch
import transformers
from transformers import CLIPImageProcessor


def main():
    torch.set_num_threads(1)
    processor=CLIPImageProcessor(size={'shortest_edge':224},crop_size={'height':224,'width':224})
    print(f'CPU preprocessing: transformers={transformers.__version__}, Pillow={PIL.__version__}')
    print(f'explicit resize short=224, center_crop=224x224, resample={processor.resample}, factor={processor.rescale_factor}')
    print(f'mean={processor.image_mean}; std={processor.image_std}')
    image=sample_image()
    pixel=processor(images=image,return_tensors='pt').pixel_values
    assert pixel.shape==(1,3,224,224) and torch.isfinite(pixel).all()
    print(f'common sample: input_WH={image.size}, output={list(pixel.shape)}; functionality only, no semantic scoring')
    # 可解析的受控图，不将示例照片中的颜色猜成语义标签。
    controlled=Image.new('RGB',(800,400),(0,114,178))
    draw=ImageDraw.Draw(controlled)
    draw.rectangle((0,0,79,399),fill=(255,0,0)); draw.rectangle((720,0,799,399),fill=(255,0,0))
    cropped=processor(images=controlled,do_rescale=False,do_normalize=False,return_tensors='pt').pixel_values
    stretched=processor(images=controlled, size={'height':224,'width':224},do_center_crop=False,
                         do_rescale=False,do_normalize=False,return_tensors='pt').pixel_values
    marker_crop=(cropped[:,0]>200)&(cropped[:,1]<20)
    marker_stretch=(stretched[:,0]>200)&(stretched[:,1]<20)
    assert marker_crop.sum()==0 and marker_stretch.sum()>0
    print(f'800x400: aspect resize=448x224 then crop horizontal=[112,336); red marker pixels crop={marker_crop.sum().item()}, stretch={marker_stretch.sum().item()}')
    raw=processor(images=controlled,do_rescale=False,do_normalize=False,return_tensors='np').pixel_values
    actual=processor(images=controlled,return_tensors='np').pixel_values
    mean=np.asarray(processor.image_mean,dtype=np.float32)[None,:,None,None]
    std=np.asarray(processor.image_std,dtype=np.float32)[None,:,None,None]
    independent=(raw.astype(np.float32)*np.float32(1/255)-mean)/std
    np.testing.assert_allclose(actual,independent,rtol=1e-6,atol=1e-6)
    unit=np.asarray(controlled,dtype=np.float32)/255
    correct=processor(images=unit,do_rescale=False,return_tensors='np').pixel_values
    wrong=processor(images=unit,do_rescale=True,return_tensors='np').pixel_values
    np.testing.assert_allclose(correct,actual,rtol=1e-6,atol=1e-6)
    print(f'normalization independent max_error={np.max(np.abs(independent-actual)):.3e}; double-rescale max_difference={np.max(np.abs(wrong-correct)):.6f}')
    for size in (224,448):
        count=(size//16)**2
        print(f'plain ViT patch=16, grid={size//16}x{size//16}, patches={count}, dense_score_elements_per_head={count*count}; arithmetic only, excludes CLS')
    print('resize/crop可改变可见像素；以上未测OCR、准确率、模型特征或GPU吞吐。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/01-vision-basics/05_preprocessing.py END -->

<!-- OUTPUT:exercises/01-vision-basics/outputs/05_preprocessing.txt START -->
```text
CPU preprocessing: transformers=4.55.2, Pillow=11.2.1
explicit resize short=224, center_crop=224x224, resample=3, factor=0.00392156862745098
mean=[0.48145466, 0.4578275, 0.40821073]; std=[0.26862954, 0.26130258, 0.27577711]
[图片] 本地无缓存，尝试下载示例图 ...
[图片] 下载完成：assets/sample/cat.jpg
[图片] 使用示例图 assets/sample/cat.jpg，尺寸 960×686
common sample: input_WH=(960, 686), output=[1, 3, 224, 224]; functionality only, no semantic scoring
800x400: aspect resize=448x224 then crop horizontal=[112,336); red marker pixels crop=0, stretch=9856
normalization independent max_error=1.118e-07; double-rescale max_difference=2.521246
plain ViT patch=16, grid=14x14, patches=196, dense_score_elements_per_head=38416; arithmetic only, excludes CLS
plain ViT patch=16, grid=28x28, patches=784, dense_score_elements_per_head=614656; arithmetic only, excludes CLS
resize/crop可改变可见像素；以上未测OCR、准确率、模型特征或GPU吞吐。
```
<!-- OUTPUT:exercises/01-vision-basics/outputs/05_preprocessing.txt END -->
