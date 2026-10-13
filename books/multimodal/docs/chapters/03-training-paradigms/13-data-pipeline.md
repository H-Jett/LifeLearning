# 第 13 章 多模态数据管线：去重不等于图文正确

> 从文本世界类比：文档有来源与段落，图文记录还需要图像证据、配对关系、视图来源及教师生成历史。

## 13.1 一条记录至少包含哪些关系

图文pair不仅是“某个路径+一句话”。数据来源[^provenance]应能追到图像版本、文本版本、配对/生成方式和原始组。

[^provenance]: [数据来源与组](../../glossary.md#data-provenance)

| 层级 | 记录示例 | 排查用途 |
|---|---|---|
| 样本 | sample ID、图片内容标识、文本 | 定位具体配对 |
| 来源 | 原始文档/图片/视频组、采集版本 | 分组切分与回溯 |
| 生成 | human/teacher、模型版本、prompt/采样 | 识别生成偏差 |
| 变换 | crop/resize/抽帧与坐标映射 | 核对可见证据 |
| 状态 | 解码/空文本/配对质量标记 | 分离规则失败与语义判断 |

不是所有数据都自带这些字段；缺失也要明确记录，不能从文件名猜来源。
图像网页alt-text、人工caption、文档/OCR和合成指令提供不同监督，混合比例要服务目标任务。
LAION路线展示网页图文对与过滤，[1] 不代表其中每条caption已经逐条人工验证。

## 13.2 Caption合成：增加覆盖，也继承教师错误

BLIP的CapFilt用captioner产生描述，再用filter处理原始及合成文本。[2][3]
这给出了“生成与筛选配合”的路线，不保证生成句子一定与像素一致。
教师可能漏小字/数量、猜背景或输出格式模板；使用同类教师评分还可能保留共同偏差。
这些是要审计的失败假设，本章未跑教师或统计其错误率。

```mermaid
flowchart LR
    I["原图与来源"] --> C["原文 / 教师caption"] --> V["结构与配对检查"] --> D["重复/来源分组"] --> S["组间切分"] --> T["训练/独立验收"]
    C --> A["保留生成历史与原始版本"]
    V --> A
```

删除空字符串的规则与判定caption是否准确是不同任务。
用CLIP相似度筛选也需域内校准：低分可能是难例，高分也不自动证明数量/OCR/关系全部正确。
DataComp以固定训练/评测设置研究数据筛选，说明过滤效果应通过下游对照检验。[4][5]
本章没有从公开分数推断任何阈值可直接用于你的数据。

## 13.3 文件hash、像素hash与语义相似不是同一层

本章受控64×32 RGB图分别PNG压缩0/9，两份编码文件长度不同、SHA256不同，
解码后的RGB像素hash却相同。
像素hash包含mode与尺寸后对字节计算，只识别这份明确解码契约下的完全一致。
JPEG有损重编码、裁剪、色彩/方向处理和近重复需要另一种判定；
本函数未自动应用EXIF方向，也未提供语义hash。

| 去重键 | 能表达什么 | 不能自动判断什么 |
|---|---|---|
| 编码文件hash | 相同文件字节 | 异编码同像素 |
| 解码像素hash | 指定契约下相同像素 | 裁剪/近重复/语义同图 |
| 图像+规范化文本pair键 | 同图同文本记录 | 不同caption是否都有效 |
| 来源组/近邻组 | 关联视图与split约束 | 每组所有成员都语义等价 |

同一张图的多条有效caption可以提供不同监督，不能因为图片重复就盲目抹掉所有文本。
按图分组、按pair判重复和选择训练权重需要分别设计。

## 13.4 Split要在来源组上做

6条教学记录属于photo-A/B/C，A有同图两caption，B有原图/crop，C有空文本标记。
只有A实际由受控图像计算hash，B/C是明确的教学ID，未伪造对应图像。
逐行交替切train/val后，三组来源全部跨split；按来源组分配则4/2行，重叠为空。

| 检查 | 本章结果 |
|---|---|
| row数 / unique pair键 | 6 / 6 |
| unique image键 | 4 |
| 空文本标记 | c2 |
| 逐行切分来源重叠 | A、B、C |
| 分组切分来源重叠 | 空 |

这是metadata分组功能检查，不是对真实评测集完成了污染扫描。
多个caption、裁剪、同视频帧或同文档页可落在相关组；
已经派生后才独立随机split，会把近乎同样的证据放进训练与验收。

## 13.5 近邻连通组的传递性

教学标量0、0.06、0.12，邻接阈值0.07，得到边(0,1)、(1,2)，三个点同属一个连通分量。
两个端点距离0.12却超过阈值；连通分量不保证组内每对都近。
本章只测图关系，不把三个标量当真实图像embedding。
组split可以用关联关系防泄漏；决定“选一条代表”时还需确认链式合并是否过宽。
阈值、距离与任务定义需要真实样本标定，不能用本章0.07作为业务值。

## 13.6 规模化前的可追溯验收

抽查输入解码、图文对应和难例；区分文件失败、空文本、精确重复、近重复与教师语义错误。
保留原始数据版本、规则原因和计数，使一条记录是否保留/改写能回溯。
训练/评测组与生成历史也随版本保存；许可/授权来源应按实际数据记录，不从公开URL推断可随意使用。
本章没有下载公开大语料、运行实际清洗或发布数据集，练习只对受控小样本计数和分组。
下一章进一步把任务证据变成明确的指令与监督位置。

## 13.7 思考题

1. 相同图像的两条caption为什么不自动构成应删的重复pair？
2. 文件SHA不同能否证明图片没有泄漏到val？
3. 为什么近邻连通组中的端点可能不近？它对去重和split有什么不同影响？

> 📖 **参考答案**：[Q1](../../qa/13-data-pipeline-qa.md#q1) · [Q2](../../qa/13-data-pipeline-qa.md#q2) · [Q3](../../qa/13-data-pipeline-qa.md#q3)

## 13.8 一手资料

查阅日期：2026-10-13。方法导读以论文/作者发布为准；本章hash与split结论由受控实验验证，不复现公开语料筛选质量。

1. [LAION-5B论文摘要与原文入口](https://arxiv.org/abs/2210.08402)：网页图文对与过滤路线，本章仅引用方法概述。
2. [BLIP原论文§3.3](https://arxiv.org/html/2201.12086v2)：CapFilt。
3. [BLIP作者仓库](https://github.com/salesforce/BLIP)：发布的训练与生成实现。
4. [DataComp原论文](https://arxiv.org/html/2304.14108v4)：固定协议下比较数据筛选。
5. [DataComp作者仓库](https://github.com/mlfoundations/datacomp)：数据/训练/评测入口。

## 13.9 附录：代码与真实输出

本书目录运行 `python scripts/run_exercises.py 13`，仅CPU、Pillow/NumPy；图像在内存中生成，无数据文件清理。

<!-- CODE:exercises/03-training-paradigms/13_data_pairs.py START -->
```python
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
```
<!-- CODE:exercises/03-training-paradigms/13_data_pairs.py END -->

<!-- OUTPUT:exercises/03-training-paradigms/outputs/13_data_pairs.txt START -->
```text
same pixels, PNG compression 0/9: file_bytes=6244/120, file_sha_equal=False, decoded_RGB_sha_equal=True
rows=6, unique_pair_keys=6, unique_image_keys=4, empty_text_ids=['c2']; multiple captions retained
row-alternating split source overlap=['photo-A', 'photo-B', 'photo-C']; group split rows=4/2, source overlap=[]
toy near-neighbor graph signals=[0.0, 0.06, 0.12], edges=[(0, 1), (1, 2)], one component=True, endpoint_difference=.12 > threshold=0.07
pixel hash不处理近重复/EXIF自动方向/语义配对；metadata规则无法判teacher caption是否看图说真话。
```
<!-- OUTPUT:exercises/03-training-paradigms/outputs/13_data_pairs.txt END -->
