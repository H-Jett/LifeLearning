# 第20章 · 数据吞吐：先让GPU拿到正确的batch

文本预分词后，训练侧常读整数数组。图像和视频还要读取压缩字节、解码、resize、增强、组织视觉网格，再把张量传给GPU。GPU空闲可能是数据没准备好，也可能是通信或同步；不能看到低利用率就直接增加worker。

## 20.1 把等待放回流水线

```mermaid
flowchart LR
    R[磁盘或网络读取] --> D[图像或视频解码]
    D --> T[预处理与模态映射]
    T --> B[组批及有界预取]
    B --> H[CPU到GPU传输]
    H --> G[训练计算]
```

先分开计读取、解码、预处理、`next(loader)`等待、H2D与训练。`Image.open`是惰性操作，不能把只读头部的耗时记成完整解码；练习显式调用`load()`并核验全部像素。视频还要区分帧索引、seek、codec解码和采样策略，本章没有视频解码实测。

预取可以重叠生产batch和GPU消费，但持续生产速率低于消费速率时，加大队列只会延后队列耗尽。瓶颈可能在CPU核数、存储、内存带宽或解码器内部线程，应按实际阶段时间调整。

## 20.2 DataLoader的几个旋钮

`num_workers=0`在主进程加载，便于定位错误；正数开启多进程。`prefetch_factor`在多worker路径控制每worker预取批数；`persistent_workers`可以减少重复创建worker，但状态和随机种子生命周期也需管理。自定义collate要将图像、grid、标签mask与token共同排列，不能分别排序。

预取不是免费：人工预算`4 workers × 2 batches × batch8 × RGB224² × FP32`仅张量payload就有36.75 MiB，尚未含解码缓冲、进程副本、metadata和复制。把worker设得很大可能增加内存与竞争。

`pin_memory`和合适的非阻塞传输可支持H2D重叠，但实际重叠还依赖stream与依赖关系；本章不测这些选项。不要在CPU数据worker里初始化CUDA模型来“加速预处理”，应设计清楚设备边界并核对框架支持。

## 20.3 WebDataset解决什么

WebDataset[^wds]以tar shard组织样本，常用相同stem的成员配对，例如`000001.png`与`000001.json`。顺序读取有利于减少海量小文件打开和随机访问，但tar格式本身不消除图像解码成本，也不保证远程吞吐。

顺序流要额外处理shard分配、shuffle缓冲、重复采样与epoch定义。分布式训练先按rank、再按worker分配读取范围，确认这些层没有重复分片。PyTorch说明IterableDataset在各worker有副本，用户须主动避免重复；不能因总迭代步数正确就认为覆盖正确。

练习构造8个内存tar，每个8张合成PNG及配对JSON；教学reader验证stem配对、完整性和像素checksum，不是WebDataset库复现。模拟2rank×2worker按切片分配8个shard，全部覆盖且无重复；若4个副本都读全部，输出256次，但唯一图像只有64张，重复192次。

损坏样本可以按事先约定失败或跳过，但需计数和记录；如果各rank跳过数量不同，训练步数和集体通信也可能失配。带replacement的resampling允许重复，本来就不应以“每epoch恰好覆盖一次”验收。恢复训练还要保存或重建采样状态及数据版本。

## 20.4 实测：解码与组批

CPU上对64张128×128随机RGB无损PNG，使用内存中的压缩字节，先预热一次，再测5轮；两条路线都完整解码、转CHW FP32、除255、组为8个batch、核验ID与checksum。

| 路线 | 每轮中位时间 ms | 最小–最大 ms | 图像/秒 |
|---|---:|---:|---:|
| DataLoader，num_workers=0 | 19.944 | 19.818–20.509 | 3209.0 |
| 4线程解码后default_collate | 12.373 | 12.130–13.811 | 5172.3 |

这里只说明该输入和运行环境下CPU阶段的观察。线程路线先缓存全部解码输出，内存与流式DataLoader不同；线程不是DataLoader的四进程worker。建tar、生成图片和读tar不在计时区内。不能据此声称磁盘、网络、视频或端到端训练同样加速。WebDataset未安装且未运行。

合理的验收应先确认读取相同数据、相同预处理和监督量，再测代表性训练分布中的等待与总步耗时。只提高“每秒图片数”而降低分辨率、跳过难样本或重复读数据，会改变任务。

## 20.5 思考题

1. 为什么只测`Image.open`不能代表解码吞吐？
2. 预取队列变大，什么情况下仍会让GPU等待？
3. 怎样区分合理resampling和错误的worker重复读取？

> 📖 **参考答案**：[Q1](../../qa/20-data-throughput-qa.md#q1) · [Q2](../../qa/20-data-throughput-qa.md#q2) · [Q3](../../qa/20-data-throughput-qa.md#q3)

## 20.6 参考资料

查阅日期：2026-10-13。

- [PyTorch 2.8 DataLoader](https://docs.pytorch.org/docs/2.8/data.html)：worker、预取、collate和IterableDataset副本；实验只运行单进程DataLoader。
- [WebDataset官方仓库](https://github.com/webdataset/webdataset/blob/main/README.md)：tar shard设计；main未固定版本，未运行该库。
- [Pillow Image文档](https://pillow.readthedocs.io/en/stable/reference/Image.html)：惰性open与load；文档查阅版本12.3.0，实验11.2.1，使用两者均有的接口。

[^wds]: [WebDataset](../../glossary.md#webdataset)。

## 附录：代码与真实输出

<!-- CODE:exercises/04-training-engineering/20_data_throughput.py START -->
```python
"""内存中合成PNG/tar：实际解码、单进程DataLoader与线程实验。"""
import io
import json
import statistics
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import PIL
from PIL import Image
import torch
from torch.utils.data import DataLoader,Dataset,default_collate


def make_shards():
    rng=np.random.default_rng(20); shards=[]; expected={}
    for shard in range(8):
        archive=io.BytesIO()
        with tarfile.open(fileobj=archive,mode='w') as tar:
            for j in range(8):
                index=8*shard+j; key=f'{index:06d}'
                pixels=rng.integers(0,256,(128,128,3),dtype=np.uint8)
                expected[key]=int(pixels.sum())
                image=io.BytesIO(); Image.fromarray(pixels).save(image,format='PNG')
                for suffix,data in [('png',image.getvalue()),('json',json.dumps({'key':key}).encode())]:
                    info=tarfile.TarInfo(f'{key}.{suffix}'); info.size=len(data)
                    tar.addfile(info,io.BytesIO(data))
        shards.append(archive.getvalue())
    return shards,expected


def read_shard(blob):
    # 教学reader只接受本脚本生成的连续png/json对，不声称兼容WebDataset。
    groups={}
    with tarfile.open(fileobj=io.BytesIO(blob),mode='r|') as tar:
        for member in tar:
            if not member.isfile(): continue
            key,suffix=member.name.rsplit('.',1)
            with tar.extractfile(member) as file:
                groups.setdefault(key,{})[suffix]=file.read()
            if set(groups[key])=={'png','json'}:
                pair=groups.pop(key); assert json.loads(pair['json'])['key']==key
                yield key,pair['png']
    assert not groups,'incomplete image/metadata pair'


def decode(pair):
    key,blob=pair
    with Image.open(io.BytesIO(blob)) as image:
        image.load()  # 显式触发像素解码，不能只计open。
        pixels=np.array(image.convert('RGB'),copy=True)
    checksum=int(pixels.sum())
    tensor=torch.from_numpy(pixels).permute(2,0,1).float().div_(255)
    return key,tensor,checksum


class Images(Dataset):
    def __init__(self,pairs): self.pairs=pairs
    def __len__(self): return len(self.pairs)
    def __getitem__(self,index): return decode(self.pairs[index])


def main():
    torch.set_num_threads(1)
    print(f'torch={torch.__version__}, Pillow={PIL.__version__}; CPU, synthetic RGB 128x128 PNG, in-memory tar')
    shards,expected=make_shards(); pairs=[pair for shard in shards for pair in read_shard(shard)]
    assert len(pairs)==64 and len({key for key,_ in pairs})==64
    # 仅验证2rank×2worker的分片分配，无真实多进程worker。
    assignments={(r,w):list(range(8))[r::2][w::2] for r in range(2) for w in range(2)}
    indices=[i for values in assignments.values() for i in values]
    assert sorted(indices)==list(range(8))
    print(f'shard ownership SIMULATION={assignments}; coverage=8/8, duplicates=0')
    naive=64*4
    print(f'if four iterable replicas each read all shards: yielded={naive}, unique=64, duplicated_occurrences={naive-64}')
    def serial_loader():
        ids=[]; checks={}; batch_count=0
        for keys,tensors,sums in DataLoader(Images(pairs),batch_size=8,num_workers=0,shuffle=False):
            assert tensors.shape==(8,3,128,128)
            batch_count+=1; ids.extend(keys); checks.update(zip(keys,sums.tolist()))
        assert len(ids)==64 and len(set(ids))==64 and checks==expected
        return batch_count
    def threaded_decode():
        with ThreadPoolExecutor(max_workers=4) as pool:
            decoded=list(pool.map(decode,pairs))
        checks={}; ids=[]; batches=0
        for start in range(0,len(decoded),8):
            keys,tensors,sums=default_collate(decoded[start:start+8])
            assert tensors.shape==(8,3,128,128)
            batches+=1; ids.extend(keys); checks.update(zip(keys,sums.tolist()))
        assert len(ids)==64 and len(set(ids))==64 and checks==expected
        return batches
    serial_loader(); threaded_decode()
    for name,fn in [('DataLoader num_workers=0 incl collate',serial_loader),('ThreadPool 4 incl collate',threaded_decode)]:
        timings=[]
        for _ in range(5):
            begin=time.perf_counter(); count=fn(); timings.append(time.perf_counter()-begin)
        median=statistics.median(timings)
        print(f'{name}: 5 pass median_ms={median*1000:.3f}, min_ms={min(timings)*1000:.3f}, max_ms={max(timings)*1000:.3f}, images_per_second={64/median:.1f}, return_count={count}')
    bytes_budget=4*2*8*3*224*224*4
    print(f'ANALYTICAL prefetch tensor payload: workers4*factor2*batch8*RGB224^2*FP32={bytes_budget/2**20:.2f} MiB; excludes copies/metadata/decoder buffers')
    print('两路都计解码、归一化、组批、核验；线程路先缓存全部输出，内存不同。未运行WebDataset、多进程worker、磁盘/网络、视频、H2D或GPU训练。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/04-training-engineering/20_data_throughput.py END -->

<!-- OUTPUT:exercises/04-training-engineering/outputs/20_data_throughput.txt START -->
```text
torch=2.8.0a0+5228986c39.nv25.05, Pillow=11.2.1; CPU, synthetic RGB 128x128 PNG, in-memory tar
shard ownership SIMULATION={(0, 0): [0, 4], (0, 1): [2, 6], (1, 0): [1, 5], (1, 1): [3, 7]}; coverage=8/8, duplicates=0
if four iterable replicas each read all shards: yielded=256, unique=64, duplicated_occurrences=192
DataLoader num_workers=0 incl collate: 5 pass median_ms=19.944, min_ms=19.818, max_ms=20.509, images_per_second=3209.0, return_count=8
ThreadPool 4 incl collate: 5 pass median_ms=12.373, min_ms=12.130, max_ms=13.811, images_per_second=5172.3, return_count=8
ANALYTICAL prefetch tensor payload: workers4*factor2*batch8*RGB224^2*FP32=36.75 MiB; excludes copies/metadata/decoder buffers
两路都计解码、归一化、组批、核验；线程路先缓存全部输出，内存不同。未运行WebDataset、多进程worker、磁盘/网络、视频、H2D或GPU训练。
```
<!-- OUTPUT:exercises/04-training-engineering/outputs/20_data_throughput.txt END -->
