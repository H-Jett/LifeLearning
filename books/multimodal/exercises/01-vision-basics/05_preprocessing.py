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
