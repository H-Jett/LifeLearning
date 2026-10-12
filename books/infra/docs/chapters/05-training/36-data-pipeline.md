# 第 36 章 数据管线与 IO：样本到达之前，目标不能变

> 目标：核对分片、shuffle 和 packing；把数据吞吐、有效 token 与模型目标分别记账。

## 36.1 管线不只是 DataLoader

```mermaid
flowchart LR
    S["存储 / 数据分片"] --> R["读取 / 解压 / 解码"] --> T["tokenize / 转换"]
    T --> P["shuffle / 混配 / packing"] --> H["主机 batch / pinning"]
    H --> G["H2D / 模型训练"]
```

每段都有速率、队列容量和等待。工程上先测 batch 到达等待与 GPU 时间线，
再定位读取、转换、主机搬运或 H2D，不能把所有空闲都归因于存储。
worker/prefetch 增大可能降低等待，也会增加内存和竞争；第 23 章的重叠实验说明更多并发未必更快。
PyTorch DataLoader 提供采样、worker、collate 与 pinning，但应用仍负责数据语义。[1]

## 36.2 分片与 shuffle 的尾部策略

map-style 的采样索引与 iterable-style 的流控制不同。
多 worker 的 IterableDataset 副本需明确分工，否则可能重复读取；多机还要同时考虑 rank。[1]
工程上常用稳定 sample ID 核对覆盖数、重复数、遗漏数，而不是只数训练 step。

本章实际创建三个 `DistributedSampler` 对象，17 个样本：

| sampler drop_last | 总访问 | 唯一样本 | 重复访问 | 遗漏样本 |
|---|---:|---:|---:|---:|
| False | 18 | 17 | 1 | 0 |
| True | 15 | 15 | 0 | 2 |

这是均匀分片的补齐/截断约定，不是实现 bug。[1]
DataLoader 的 `drop_last` 与 sampler 的尾部处理也不能混为同一层。
同 seed/epoch 的次序可复现；设置新 epoch 后次序变化，实验检查了 `set_epoch(1)`。
表来自单进程中的真实 sampler API，不是三进程 IO 吞吐测量。

## 36.3 大流的 shuffle 与混配

全局随机置换、打乱 shard、shard 内 shuffle、有限 buffer shuffle 是不同统计过程。
例如只打乱 shard 顺序会保留 shard 内连续邻居关系，不能声称每条样本经历全局均匀排列。
恢复训练时，游标、seed、epoch 和缓冲内容会影响后续数据次序。

混配时需明确权重的单位：按文档选来源、按 token 配额、按训练 loss 权重并不等价。
若两个来源各选一篇但平均长度相差十倍，实际 token 占比也相差很大。
记录实际来源 token 数、有效 target 数和采样重复，才能检查期望配比是否实现。
本章是这些工程问题的导读，没有扫描 TB 数据、实现大流 shuffle 或测试混配收敛。

## 36.4 Packing 的三个独立边界

packing[^packing] 把多条序列排入一个容量块以减少 padding。
本章要保持四篇文档独立训练的语义，因此同时处理：

1. **Attention**：query 只能看同文档、当前及之前的位置。
2. **Position**：本例绝对位置 embedding 在每篇文档从 0 开始。
3. **Target**：最后 token 不预测下一文档的第一个 token。

EOS、跨文档预训练拼接、长文截断可能采用不同目标，必须显式定义。
本文没有 EOS；若增加 EOS，应重算目标 mask，不能机械丢掉真实 EOS 的预测。
框架中的边界 metadata 与 varlen attention 也属于另一种执行实现。[2][3]

## 36.5 实验：同样的 loss，减少 padding 槽位

四篇长度3/5/2/6，普通批次 pad 到6，共24个输入槽位；
将3+5与2+6各放入容量8的块，共16槽位、16真实输入 token。
每文档末尾 target 不计，共12个有效预测目标。
单头 CPU float64 attention、词/位置 embedding 和线性 logits，逐文档结果为真源。

| 检查 | 实测 |
|---|---:|
| 独立文档 global mean CE | 12.056728060 |
| 隔离 packing global mean CE | 12.056728060 |
| 取消文档隔离后的最大 logit 差 | 1.272419 |

每 token logits 在声明容差内对齐；总 loss 按有效目标数归一化，不能把不同 pack 的 mean 等权平均。
随机文档与随机权重的 CE 仅作功能对照，没有模型质量含义。

本例构造完整 dense score 矩阵后 mask，不会跳过跨文档内积。
优化的 varlen kernel 可消费序列边界并避免这些无效 attention 对，[2][3]
但减少输入槽位不直接证明本代码变快。这里没有 GPU、反向、IO 或吞吐测试。

## 36.6 以有效数据度量吞吐

同时记录读取 bytes/s、样本/s、输入 token/s、有效 target/s 与完整 step 时间。
padding 很多时，“token/s”若包含 pad，会夸大实际训练数据速率；packing 后一个 pack 也不等于一篇文档。
多源数据、重复补齐、跳步与梯度积累使这些计数更需要保持清晰。
正确性验收先检查样本覆盖、边界、mask、分母，再谈提高 worker 数或改存储格式。

## 36.7 思考题

1. 17 样本/3 rank 时为何出现补齐重复或尾部遗漏？
2. 只把 token 拼起来并用因果 mask，能否保持独立文档目标？
3. 为什么 packing 的槽位利用率不能直接当作速度收益？

> 📖 **参考答案**：[Q1](../../qa/36-data-pipeline-qa.md#q1) · [Q2](../../qa/36-data-pipeline-qa.md#q2) · [Q3](../../qa/36-data-pipeline-qa.md#q3)

[^packing]: [Sequence Packing](../../glossary.md#sequence-packing)。

## 36.8 一手资料

查阅日期：2026-10-12。

1. [PyTorch 2.8 data](https://docs.pytorch.org/docs/2.8/data.html)：sampler、set_epoch、worker 副本、drop_last 与 pinning。
2. [Megatron Bridge 0.1.0 packed sequences](https://docs.nvidia.com/nemo/megatron-bridge/0.1.0/training/packed-sequences.html)：隔离边界与 varlen kernel，非本实验性能。
3. [Megatron Core 0.17.0 PackedSeqParams](https://docs.nvidia.com/megatron-core/developer-guide/0.17.0/apidocs/core/core.packed_seq_params.html)：累积长度等边界 metadata。

## 36.9 附录：代码与真实输出

本书目录运行 `python scripts/run_exercises.py 36`，只需 torch，使用 CPU。

<!-- CODE:exercises/05-training/36_packing.py START -->
```python
"""CPU 小样本：真实 DistributedSampler 和保持文档隔离的 packing 前向/loss。"""
import torch
from torch.utils.data import DistributedSampler


def main():
    torch.set_num_threads(1)
    dataset=list(range(17))
    for drop in (False,True):
        samplers=[DistributedSampler(dataset,num_replicas=3,rank=rank,shuffle=True,seed=36,drop_last=drop) for rank in range(3)]
        first=[list(s) for s in samplers]
        assert first==[list(s) for s in samplers]
        for s in samplers: s.set_epoch(1)
        second=[list(s) for s in samplers]
        assert first!=second
        visits=[item for rank_ids in first for item in rank_ids]
        unique=len(set(visits)); duplicates=len(visits)-unique; missing=17-unique
        assert (len(visits),duplicates,missing)==((15,0,2) if drop else (18,1,0))
        print(f'DistributedSampler drop_last={drop}: visits={len(visits)}, unique={unique}, repeated={duplicates}, missing={missing}; epoch shuffle changes')
    torch.manual_seed(36)
    docs=[torch.randint(0,32,(n,)) for n in (3,5,2,6)]
    token_embedding=torch.randn(32,8,dtype=torch.float64)
    position_embedding=torch.randn(8,8,dtype=torch.float64)
    head=torch.randn(8,32,dtype=torch.float64)
    def logits(tokens,positions,allowed):
        hidden=token_embedding[tokens]+position_embedding[positions]
        scores=hidden@hidden.T/8**0.5
        attention=scores.masked_fill(~allowed,-torch.inf).softmax(-1)@hidden
        return attention@head
    references=[]; total_loss=0.0; targets=0
    for doc in docs:
        positions=torch.arange(len(doc))
        allowed=positions[:,None]>=positions[None,:]
        out=logits(doc,positions,allowed); references.append(out)
        total_loss+=torch.nn.functional.cross_entropy(out[:-1],doc[1:],reduction='sum')
        targets+=len(doc)-1
    packed_loss=0.0; differences=[]
    for ids in ([0,1],[2,3]):
        tokens=torch.cat([docs[i] for i in ids])
        positions=torch.cat([torch.arange(len(docs[i])) for i in ids])
        segments=torch.cat([torch.full((len(docs[i]),),i) for i in ids])
        order=torch.arange(len(tokens))
        causal=order[:,None]>=order[None,:]
        allowed=causal & (segments[:,None]==segments[None,:])
        actual=logits(tokens,positions,allowed)
        expected=torch.cat([references[i] for i in ids])
        torch.testing.assert_close(actual,expected,rtol=1e-12,atol=1e-12)
        valid=segments[:-1]==segments[1:]  # 文档末尾不预测下一文档首 token。
        packed_loss+=torch.nn.functional.cross_entropy(actual[:-1][valid],tokens[1:][valid],reduction='sum')
        wrong=logits(tokens,positions,causal)
        differences.append((wrong-expected).abs().max().item())
    torch.testing.assert_close(packed_loss/targets,total_loss/targets,rtol=1e-12,atol=1e-12)
    assert max(differences)>0.01
    print(f'isolated packing: padded_slots=24, packed_slots=16, input_tokens=16, effective_targets={targets}')
    print(f'global mean CE: independent={total_loss.item()/targets:.9f}, packed={packed_loss.item()/targets:.9f}')
    print(f'without document isolation: max logit difference={max(differences):.6f}; negative example detected')
    print('CPU float64、内存中四篇随机文档；无 TB IO、worker 吞吐或训练性能评测。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/05-training/36_packing.py END -->

<!-- OUTPUT:exercises/05-training/outputs/36_packing.txt START -->
```text
DistributedSampler drop_last=False: visits=18, unique=17, repeated=1, missing=0; epoch shuffle changes
DistributedSampler drop_last=True: visits=15, unique=15, repeated=0, missing=2; epoch shuffle changes
isolated packing: padded_slots=24, packed_slots=16, input_tokens=16, effective_targets=12
global mean CE: independent=12.056728060, packed=12.056728060
without document isolation: max logit difference=1.272419; negative example detected
CPU float64、内存中四篇随机文档；无 TB IO、worker 吞吐或训练性能评测。
```
<!-- OUTPUT:exercises/05-training/outputs/36_packing.txt END -->
