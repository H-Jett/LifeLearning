# 第 24 章 推理框架内部：调度决定谁算，KV 管理决定能否算

> 目标：沿固定版本源码读一次请求生命周期，把 token 预算、KV 分配与完成事件串起来。
> 范围为 vLLM v0.10.2 V1、SGLang v0.5.1；本章没有安装运行这两个引擎。

## 24.1 从入口找主循环

先找四件事：请求如何进入、下一批如何选、模型结果如何返回、资源在哪里释放。
kernel 很快但 waiting queue 长，先查调度；不能分配 KV，先查管理器与容量。

```mermaid
flowchart LR
    R["收到请求"] --> Q["waiting / running 状态"] --> S["选择本轮工作"]
    S --> K["匹配与分配 KV"] --> M["model runner"] --> U["处理输出与结束条件"]
    U --> S
    U --> F["完成 / 中止：释放请求资源"]
```

这个图是阅读索引，不是两个项目共享的精确类图。异步、投机与分离部署会进一步改变控制流。[1][2]

## 24.2 vLLM V1：按尚未完成的 token 工作分配预算

在固定版本 `Scheduler.schedule` 中，找到 `num_computed_tokens`、`num_tokens_with_spec`、
每轮 token_budget 与 `allocate_slots`。[1]
源码将请求已计算进度和可用 token 工作量对照，分配下一批要计算的 tokens。
因此不能把第 1 章概念上的 prefill/decode，生硬理解为源码必须有两个完全独立的 scheduler。

阅读时依次看：预算截断、运行中请求、KV 分配失败、抢占/重排，以及新请求进入的条件。
容量不足时的动作不仅影响 throughput，还会影响已经等待很久的请求。
本版源码有重置计算进度的抢占路线；不能把“重新排队”理解成没有重算成本。[1]

这些细节仅按该版本解释。不要将某一版本的默认 FCFS 或某条分支，写成所有部署的唯一策略。

## 24.3 KV 管理器：查找、分配与引用是不同问题

vLLM 的固定版本 `KVCacheManager` 中，关注 `get_computed_blocks`、`allocate_slots` 和 `free`。[3]
prefix hit 可减少需要新计算的前缀工作，但仍需满足缓存身份与可用 block 条件。
请求长度、可复用内容、lookahead 与 cache groups 等信息会影响管理路径。

同一 token 前缀是否可复用，还取决于产生 KV 的上下文条件。不能只看 token 文本相同，就跨不兼容模型配置复用。
分配器的 free、请求引用释放、缓存淘汰是不同层面的动作；“请求结束”不必等于“所有前缀内容立刻从缓存消失”。
本章模型不实现生产 cache 的 ownership 与身份规则。

## 24.4 SGLang：从批处理回路走到 radix cache

在 `scheduler.py` 读 `event_loop_normal`：接收请求、处理输入、`get_next_batch_to_run`、
`run_batch`、处理结果；再对照 overlap loop 中上一批结果与下一批执行的关系。[2]

在 `radix_cache.py` 找 `match_prefix`、缓存插入、lock/reference 与淘汰相关路径。[4]
radix tree 的键组织用于找共享前缀，锁/引用机制则保护仍被请求使用的内容。
“树里存在这个前缀”与“它此刻允许淘汰或可以安全修改”不是同一个判断。
page size 与不同缓存实现还会影响匹配粒度，不能把一张概念前缀树当成全部工程细节。

## 24.5 CPU 模型：验证 block 生命周期的账

练习只保存 token 列表，不保存真实 K/V，使用 4 个 blocks、每个容量 4。
两个请求共享一个**教学 partial block** `[11,12]`，引用计数为 2。
当 A 追加 13，先分配新块并复制旧内容，再转移 A 的引用；B 仍保持旧前缀。
这是 copy-on-write 的语义模型，**不表示 vLLM 的自动 prefix caching 会共享任意 partial block**。

```text
开始：A -> block0，B -> block0，refs(block0)=2
A 追加：A -> block1，B -> block0，各 refs=1
A 满块后继续：分配下一 block
A 完成：只释放 A 的引用，B 的块仍活跃
B 完成：全部块可回收
```

每一步独立重数请求表的 block 引用，检查计数与 free list、容量一致。
满池时分配显式失败，先成功分配再改变旧引用，避免失败路径破坏已有请求。
真实框架还需要缓存引用、不同 KV 组、并发与 GPU 生命周期等，本章未模拟。

## 24.6 怎样把源码问题转成可测假设

| 症状 | 先查状态与路径 | 再测什么 |
|---|---|---|
| 长请求挤占其他请求 | token 预算与 chunking | TTFT/TPOT、队列长度及工作量分布 |
| KV 容量不足 | 分配失败、抢占、缓存淘汰 | block 使用量、重算、有效并发 |
| 前缀命中少 | key 条件与匹配粒度 | 缓存命中、计算节省、请求前缀分布 |
| CPU 调度跟不上 | 输入/输出处理、异步回路 | 主机时间线与 GPU 空闲间隙 |

这是排查建议，不是由本章模型测出的框架性能结论。
涉及真实服务的质量与吞吐，第 42 章将继续；不要把 CPU 引用计数通过写成框架 benchmark。

## 24.7 思考题

1. 为什么模型的 prefill/decode 概念不要求源码有两个独立 scheduler？
2. 请求结束为什么不必立即淘汰全部缓存？
3. COW 为什么先分配成功再改引用，为什么本章 partial 例子不能当 APC 的事实？

> 📖 **参考答案**：[Q1](../../qa/24-engine-internals-qa.md#q1) · [Q2](../../qa/24-engine-internals-qa.md#q2) · [Q3](../../qa/24-engine-internals-qa.md#q3)

## 24.8 一手源码索引

查阅日期：2026-10-12，固定 tag；这是指定版本的源码阅读，不宣称当前默认实现。

1. [vLLM v0.10.2 V1 scheduler](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/v1/core/sched/scheduler.py)：schedule、token 预算、抢占与输出更新。
2. [SGLang v0.5.1 scheduler](https://github.com/sgl-project/sglang/blob/v0.5.1/python/sglang/srt/managers/scheduler.py)：批次与 normal/overlap loop。
3. [vLLM v0.10.2 KVCacheManager](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/v1/core/kv_cache_manager.py)：匹配、分配与请求资源释放；与 scheduler 调用关系核对。
4. [SGLang v0.5.1 RadixCache](https://raw.githubusercontent.com/sgl-project/sglang/v0.5.1/python/sglang/srt/mem_cache/radix_cache.py)：匹配、引用与缓存维护；与 scheduler 阅读交叉验证。

## 24.9 附录：教学模型与真实输出

在本书目录运行 `python scripts/run_exercises.py 24`，只需要标准库。

<!-- CODE:exercises/03-framework/24_block_pool.py START -->
```python
#!/usr/bin/env python
"""第 24 章：block pool 引用计数与 COW 的 CPU 教学模型。

只存 token 列表，不存真实 KV；不执行 vLLM/SGLang，不模拟缓存淘汰或并发。
"""
from collections import Counter


class Pool:
    def __init__(self,count=4,size=4):
        self.size=size
        self.blocks={i:[] for i in range(count)}
        self.refs=Counter()
        self.requests={}
        self.free=list(range(count))

    def allocate(self,tokens):
        if len(tokens)>self.size: raise ValueError("超出 block 容量")
        if not self.free: raise ValueError("无空闲 block")
        index=self.free.pop(0)
        self.blocks[index]=list(tokens)
        return index

    def attach(self,request,block):
        if block in self.free: raise ValueError("不能引用空闲 block")
        self.requests.setdefault(request,[]).append(block)
        self.refs[block]+=1

    def append(self,request,token):
        block=self.requests[request][-1]
        if len(self.blocks[block])==self.size:
            block=self.allocate([])
            self.attach(request,block)
        elif self.refs[block]>1:
            # 先分配，成功后才转移引用，防止分配失败破坏旧状态。
            cloned=self.allocate(self.blocks[block])
            self.refs[block]-=1
            self.requests[request][-1]=cloned
            self.refs[cloned]=1
            block=cloned
        self.blocks[block].append(token)
        self.validate()

    def finish(self,request):
        for block in self.requests.pop(request):
            self.refs[block]-=1
            if self.refs[block]==0:
                self.blocks[block]=[]
                self.free.append(block)
        self.validate()

    def validate(self):
        actual=Counter(block for chain in self.requests.values() for block in chain)
        assert all(self.refs[i]==actual[i] for i in self.blocks)
        assert set(self.free)=={i for i in self.blocks if self.refs[i]==0}
        assert len(set(self.free))==len(self.free)
        assert all(len(tokens)<=self.size for tokens in self.blocks.values())


def main():
    p=Pool()
    shared=p.allocate([11,12])
    p.attach("A",shared); p.attach("B",shared); p.validate()
    print(f"共享 partial block: A={p.requests['A']} B={p.requests['B']} refs={p.refs[shared]}")
    p.append("A",13)
    assert p.blocks[p.requests['A'][0]]==[11,12,13]
    assert p.blocks[p.requests['B'][0]]==[11,12]
    print("A 追加后 COW：B 保持 [11,12]；A 得到独立 [11,12,13]")
    p.append("A",14); p.append("A",15)
    assert len(p.requests["A"])==2
    print("A 尾部满后分配新 block，block table 长度=2")
    p.finish("A")
    assert p.refs[shared]==1 and p.blocks[shared]==[11,12]
    print("A 完成：B 的共享 block 仍存活")
    p.finish("B")
    assert len(p.free)==4
    print("B 完成：全部 4 blocks 归还；引用计数账本闭合")
    # 满池分配失败必须显式报错。每分配后立即挂入引用表。
    for i in range(4):
        block=p.allocate([i]); p.attach(str(i),block)
    try: p.allocate([])
    except ValueError: print("满池分配显式拒绝，已有请求内容保持")
    else: raise AssertionError("不应分配成功")
    p.validate()
    print("CPU 模型只验证引用/COW/边界；与生产缓存 ownership、调度策略或性能不等价。")


if __name__=="__main__": main()
```
<!-- CODE:exercises/03-framework/24_block_pool.py END -->

<!-- OUTPUT:exercises/03-framework/outputs/24_block_pool.txt START -->
```text
共享 partial block: A=[0] B=[0] refs=2
A 追加后 COW：B 保持 [11,12]；A 得到独立 [11,12,13]
A 尾部满后分配新 block，block table 长度=2
A 完成：B 的共享 block 仍存活
B 完成：全部 4 blocks 归还；引用计数账本闭合
满池分配显式拒绝，已有请求内容保持
CPU 模型只验证引用/COW/边界；与生产缓存 ownership、调度策略或性能不等价。
```
<!-- OUTPUT:exercises/03-framework/outputs/24_block_pool.txt END -->
