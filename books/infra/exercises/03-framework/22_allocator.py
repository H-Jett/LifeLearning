#!/usr/bin/env python
"""第 22 章：allocated/reserved、view 生命周期与空闲缓存。

只分配少量 GPU tensor，CPU gc 不涉及文件；empty_cache 只释放闲置显存缓存。
"""
import gc
import torch


def show(label):
    torch.cuda.synchronize()
    stats=torch.cuda.memory_stats()
    a,r=torch.cuda.memory_allocated(),torch.cuda.memory_reserved()
    print(f"{label:22}: allocated={a}B reserved={r}B "
          f"inactive_split={stats.get('inactive_split_bytes.all.current',0)}B")
    assert r>=a
    return a,r


def main():
    if not torch.cuda.is_available(): raise RuntimeError("需要 CUDA")
    print(f"GPU={torch.cuda.get_device_name(0)}, torch={torch.__version__}")
    print(f"allocator_backend={torch.cuda.memory.get_allocator_backend()}")
    before,_=show("baseline")
    x=torch.zeros(1<<25,device="cuda",dtype=torch.float32)
    size=x.numel()*x.element_size()
    allocated,_=show("128MiB tensor")
    assert allocated-before>=size
    tiny=x[:1]
    independent=tiny.clone()
    x=None
    gc.collect()
    alive,_=show("small view retains base")
    assert alive-before>=size
    torch.testing.assert_close(tiny,independent)
    tiny=None
    gc.collect()
    freed,reserved=show("view released, clone held")
    assert alive-freed>=size
    assert independent.numel()==1
    torch.cuda.empty_cache()
    after,after_reserved=show("empty_cache, clone held")
    assert after==freed and after_reserved<=reserved
    independent=None
    gc.collect()
    show("all tensor refs released")
    print("view 保留整块 storage；clone 只有小独立存储。empty_cache 不释放仍活跃的 tensor。")
    print("本次不强制造成 OOM 或碎片；reserved-allocated 不等于全部是外部碎片。")


if __name__=="__main__": main()
