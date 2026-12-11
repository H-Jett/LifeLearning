# 第 22 章 内存管理：活跃张量、缓存与生命周期

> 目标：读懂 allocated/reserved，验证小 view 也可能保留大 storage，避免用 empty_cache 掩盖生命周期问题。

## 22.1 三层显存数字

| 指标 | 主要含义 | 不能直接推断 |
|---|---|---|
| `memory_allocated` | PyTorch allocator 计量的活跃分配 | 不等于所有 GPU 库/上下文占用 |
| `memory_reserved` | allocator 从设备取得并管理的内存 | 不代表全部被张量使用，也不代表全部是碎片 |
| 进程/设备总使用量 | 包括上下文与其他库等 | 不直接等于 PyTorch 活跃张量 |

Caching allocator[^allocator] 保留闲置块供后续复用，避免每个 tensor 都走昂贵设备分配。[1]
reserved 大于 allocated 可以正常；差值可能是可复用缓存，也可能包含不易用于当前请求的块，
不能只做减法就宣布“外部碎片有这么多”。

## 22.2 Tensor 小，storage 未必小

view[^tensor-view] 可以共享原始存储。`tiny=x[:1]` 只显示一个元素，却仍引用 x 的整块 storage。[2]
Python 变量 x 不再引用原 tensor，也不意味着共享存储已经无人使用。
在日志或列表中保存 view、反向图或输出，可能延长大块内存的生命周期。

```mermaid
flowchart LR
    X["大 tensor x"] --> S["大块 storage"]
    V["一个元素的 view"] --> S
    C["view.clone()"] --> T["独立的小存储"]
```

clone 会产生独立拷贝，可以让仅需少量值的消费者不再保留原存储；但复制也有时间与显存成本。
并非所有 reshape 都保证 view，连续性与布局决定是否需要拷贝，应核对具体操作。[2]

## 22.3 Empty cache 能做什么

`empty_cache()` 释放未使用的缓存内存，让它可供其他 GPU 使用者获取。
它不会释放仍有活跃 tensor 引用的分配，也不会凭空降低数学上必需的峰值。[1][3]
某些碎片场景可能受益，但每步清缓存又会丢失复用机会，不能作为普遍训练优化。

OOM 排查先看活跃峰值和引用关系，再看 allocator 统计与具体请求。
参数、激活、输出、通信缓冲和 graph private pool 都可能贡献峰值。
统计里的 inactive split 指标也依 allocator backend 而不同，需先记录 backend。[1][4]

## 22.4 复用与别名需要正确性协议

buffer 复用要等所有消费者结束；跨 stream 时还要符合第 23 章的依赖与生命周期要求。
原地写虽然少分配一个结果，却可能改变后续消费者、别名 tensor 或 autograd 需要的值。
不能只测“显存更少”，还必须检查输出和训练梯度语义。
本章只做分配与引用实验，不把它当作图优化器的 liveness 分析复现。

## 22.5 真机：一个元素保留 128 MiB

RTX 5090、torch `2.8.0a0+5228986c39.nv25.05`，实际 backend 见附录。
分配 33,554,432 个 float32，即 134,217,728 字节，再取一个元素 view 和独立 clone。
取消大 tensor 的直接引用后，view 仍保留整块存储；取消 view 后，活跃分配至少减少这 128 MiB。

随后调用 empty_cache，练习断言活跃 clone 对应的 allocated 不变、reserved 不增加。
这直接验证“清缓存不释放活跃 tensor”。小克隆的计量可能包含 allocator 对齐，
所以一个 4 字节值的 allocated 增量不一定就是 4 字节。

本实验不强制造成 OOM，也没有证明产生了外部碎片；不能据此给出通用 allocator 调参默认值。
附录保存每一步真实 allocated/reserved/inactive_split 字节数。

## 22.6 思考题

1. 为什么 `reserved-allocated` 不等于外部碎片？
2. `tiny=x[:1]` 为什么可能保留整个 x？clone 的取舍是什么？
3. 为什么每步 empty_cache 不一定是正确的 OOM 或性能修复？

> 📖 **参考答案**：[Q1](../../qa/22-memory-management-qa.md#q1) · [Q2](../../qa/22-memory-management-qa.md#q2) · [Q3](../../qa/22-memory-management-qa.md#q3)

## 22.7 一手资料

查阅日期：2026-10-12；实验记录具体 torch 构建与 allocator backend。

1. [PyTorch 2.8 CUDA memory management](https://docs.pytorch.org/docs/2.8/notes/cuda.html#cuda-memory-management)：缓存分配与统计。
2. [Tensor Views](https://docs.pytorch.org/docs/2.8/tensor_view.html)：共享 storage 与 view/拷贝行为。
3. [empty_cache API](https://docs.pytorch.org/docs/2.8/generated/torch.cuda.memory.empty_cache.html)：活跃与闲置内存区别。
4. [Understanding CUDA Memory Usage](https://docs.pytorch.org/docs/2.8/torch_cuda_memory.html)：allocator 可见性与诊断边界。

## 22.8 附录：代码与真实输出

在本书目录运行 `python scripts/run_exercises.py 22`。

<!-- CODE:exercises/03-framework/22_allocator.py START -->
```python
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
```
<!-- CODE:exercises/03-framework/22_allocator.py END -->

<!-- OUTPUT:exercises/03-framework/outputs/22_allocator.txt START -->
```text
GPU=NVIDIA GeForce RTX 5090, torch=2.8.0a0+5228986c39.nv25.05
allocator_backend=native
baseline              : allocated=0B reserved=0B inactive_split=0B
128MiB tensor         : allocated=134217728B reserved=134217728B inactive_split=0B
small view retains base: allocated=134218240B reserved=136314880B inactive_split=2096640B
view released, clone held: allocated=512B reserved=136314880B inactive_split=2096640B
empty_cache, clone held: allocated=512B reserved=2097152B inactive_split=2096640B
all tensor refs released: allocated=0B reserved=2097152B inactive_split=0B
view 保留整块 storage；clone 只有小独立存储。empty_cache 不释放仍活跃的 tensor。
本次不强制造成 OOM 或碎片；reserved-allocated 不等于全部是外部碎片。
```
<!-- OUTPUT:exercises/03-framework/outputs/22_allocator.txt END -->

[^allocator]: [Caching allocator](../../glossary.md#caching-allocator)。
[^tensor-view]: [Tensor view](../../glossary.md#tensor-view)。
