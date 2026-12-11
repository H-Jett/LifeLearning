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
