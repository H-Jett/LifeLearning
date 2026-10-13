"""同像素异编码、图文配对与group split；受控小样本非大语料质量审计。"""
import hashlib
import io
import json
import random
from PIL import Image,ImageDraw
import numpy as np


def pixel_hash(image):
    rgb=image.convert('RGB')
    header=json.dumps({'mode':'RGB','size':rgb.size},sort_keys=True).encode()
    return hashlib.sha256(header+rgb.tobytes()).hexdigest()


def encoded(image,level):
    buffer=io.BytesIO(); image.save(buffer,format='PNG',compress_level=level)
    return buffer.getvalue()


def main():
    image=Image.new('RGB',(64,32),(0,114,178)); draw=ImageDraw.Draw(image)
    draw.rectangle((0,0,15,31),fill=(230,159,0))
    a=encoded(image,0); b=encoded(image,9)
    assert hashlib.sha256(a).digest()!=hashlib.sha256(b).digest()
    with Image.open(io.BytesIO(a)) as first,Image.open(io.BytesIO(b)) as second:
        assert pixel_hash(first)==pixel_hash(second)
    print(f'same pixels, PNG compression 0/9: file_bytes={len(a)}/{len(b)}, file_sha_equal=False, decoded_RGB_sha_equal=True')
    records=[
        {'id':'a1','image_sha':pixel_hash(image),'source_group':'photo-A','text':'蓝底左侧橙色块','origin':'human'},
        {'id':'a2','image_sha':pixel_hash(image),'source_group':'photo-A','text':'左侧有橙色矩形','origin':'teacher'},
        {'id':'b1','image_sha':'image-B','source_group':'photo-B','text':'白底圆形','origin':'human'},
        {'id':'b2','image_sha':'image-B-crop','source_group':'photo-B','text':'裁剪后的圆形','origin':'teacher'},
        {'id':'c1','image_sha':'image-C','source_group':'photo-C','text':'绿色条纹','origin':'human'},
        {'id':'c2','image_sha':'image-C','source_group':'photo-C','text':'','origin':'teacher'},
    ]
    # 后四项hash为明确标注的教学ID，未加载/伪造对应图像。
    pair_keys={(r['image_sha'],' '.join(r['text'].split())) for r in records}
    image_keys={r['image_sha'] for r in records}
    missing=[r['id'] for r in records if not r['text'].strip()]
    assert len(pair_keys)==6 and len(image_keys)==4 and missing==['c2']
    train=[r for i,r in enumerate(records) if i%2==0]; val=[r for i,r in enumerate(records) if i%2]
    leaking={r['source_group'] for r in train}&{r['source_group'] for r in val}
    assert leaking=={'photo-A','photo-B','photo-C'}
    groups=sorted({r['source_group'] for r in records}); random.Random(13).shuffle(groups)
    train_groups=set(groups[:2]); val_groups=set(groups[2:])
    isolated_train=[r for r in records if r['source_group'] in train_groups]
    isolated_val=[r for r in records if r['source_group'] in val_groups]
    assert not ({r['source_group'] for r in isolated_train}&{r['source_group'] for r in isolated_val})
    print(f'rows={len(records)}, unique_pair_keys={len(pair_keys)}, unique_image_keys={len(image_keys)}, empty_text_ids={missing}; multiple captions retained')
    print(f'row-alternating split source overlap={sorted(leaking)}; group split rows={len(isolated_train)}/{len(isolated_val)}, source overlap=[]')
    # 三个标量仅展示连通关系的传递性，不是图像语义embedding。
    signals=np.array([0.,.06,.12]); threshold=.07
    edges=[(i,j) for i in range(3) for j in range(i+1,3) if abs(signals[i]-signals[j])<=threshold]
    parents=list(range(3))
    def root(x):
        while parents[x]!=x: x=parents[x]
        return x
    for i,j in edges: parents[root(j)]=root(i)
    assert edges==[(0,1),(1,2)] and len({root(i) for i in range(3)})==1
    print(f'toy near-neighbor graph signals={signals.tolist()}, edges={edges}, one component=True, endpoint_difference=.12 > threshold={threshold}')
    print('pixel hash不处理近重复/EXIF自动方向/语义配对；metadata规则无法判teacher caption是否看图说真话。')


if __name__=='__main__': main()
