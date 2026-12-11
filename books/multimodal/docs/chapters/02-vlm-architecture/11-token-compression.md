# 第 11 章 视觉token压缩：省成本，也改变观察

> 从文本世界类比：缩短上下文不是无损的字符串优化；删掉或合并视觉向量也会改变模型读到的信息。

## 11.1 压缩位置决定节省哪一段

token reduction[^reduction]可以发生在输入像素、视觉塔内部、连接器或LLM中间层。

[^reduction]: [Token reduction](../../glossary.md#token-reduction)

| 位置 | 减少什么 | 已发生的成本不会消失 |
|---|---|---|
| 输入resize/tile预算 | 原始patch或视图 | 可能损失采样细节 |
| 视觉塔内prune/merge | 后续视觉层序列 | 之前的视觉层与选择开销 |
| 连接器pool/query/merge | LLM视觉输入数 | 前面的视觉塔与连接器计算 |
| LLM中间层prune | 后续语言层工作量 | 视觉塔、projector和前几层 |

第6–10章已有固定query、空间merge与pool，本章讨论推理时的pruning/merging与验收。
token变少不自动意味着cache总量按相同比例下降：不同层、实际保留张量与生成路径需分别核对。

```mermaid
flowchart LR
    A["视觉特征"] --> S["选择/匹配：有额外开销"]
    S --> P["Prune：保留部分向量"] --> L["后续模型"]
    S --> M["Merge：合成向量与代表质量"] --> L
    L --> E["任务质量 + 包含压缩的计时"]
```

## 11.2 Prune与merge的区别

prune删除某些位置；merge把若干特征合为代表，需要定义权重、代表区域与位置。
ToMe原论文在ViT块内用相似性匹配合并token，并跟踪每个代表所包含的token size。[1][2]
FastV则针对VLM语言层中的视觉token，以attention信息排序后减少后续处理。[3][4]
两者位置、选择机制和模型不同，不能把一个随机pool脚本叫完整ToMe或FastV。
论文题名里的“1/2”也不是任意任务删一半都安全的保证。

## 11.3 合并后还要保留代表的质量

若两个完全相同K/V各自拥有exp(score)权重，将它们合为一个后，
直接softmax会把原来的2份贡献变成1份。
ToMe的proportional attention在logit中加log(size)，其weighted average按size更新代表。[1][2]

```text
merged feature = sum(size_i * feature_i) / sum(size_i)
merged size = sum(size_i)
attention logits = QKᵀ/sqrt(d) + log(size)
```

本章解析特例：3个K/V中前两个完全相同，合并为2个代表、size=[2,1]。
加log(size)后与原始attention最大误差2.220e−16；不加时误差0.305324。
这个特例支持重复质量校正，不证明一般不同K/V的均值合并与原attention等价。
softmax是非线性，平均key通常不能保留对所有query的权重，位置与后续层还可能带来差异。

## 11.4 低attention分数不是永久不重要

本章两种query读取同一对key：校准query给common/rare权重0.944/0.056，
按此只保留common。另一个query主要询问rare内容，原始输出0.996519，prune后为0。
这是最小反例，证明重要性可以随query改变，不是任何具体压缩论文的任务复现。

对真实VLM，OCR字符、定位细节、计数小物体与视频短事件可能需要不同证据。
不能只看整图caption平均指标就证明细粒度任务无损。
attention用于选择有工程价值，但它本身不是完整的因果重要性或质量证书。

## 11.5 本机计时：压缩开销与误差一起看

随机FP32，Q=[1,4,128,32]，K/V的N从1024用连续每4个均值压到256。
本章实际GPU SDPA与pool计时，不是训练好的视觉特征或模型推理。
RTX5090，10次预热，5组×20次CUDA event平均后取中位数：

| 路径 | GPU event用时（ms） |
|---|---:|
| 原始SDPA | 0.085077 |
| 预先压好的K/V，只有SDPA | 0.022850 |
| 当次pool K/V + SDPA | 0.034198 |

压缩后输出相对L2差为0.730549，不能称为数值等价优化。
第二行漏掉pool成本，第三行纳入了它，但仍不含CPU预处理/H2D/视觉塔/projector/完整LLM。
CUDA event描述此流上device工作边界，不是HTTP响应延迟或完整CPU调用耗时。
本机结果说明在该算子设置下路径变快且输出明显变化，不给生产服务或任务掉点数字。

## 11.6 验收一条压缩策略

先固定原始模型、processor、输入与baseline，再说明选择位置、比例和保留顺序。
确认文本/边界符不误删，position、mask、labels与cache的索引一致。
不同阶段压缩后仍要保留必要的视觉grid/区域映射，不能仅让tensor shape凑上。

用多项任务检查损失，记录均值与失败切片；计时包括选择、gather/merge、同步及所有被改变的步骤。
如果宣称质量接近，必须先给可接受阈值、评测集/样本量与指标，不能只拿一张图的答案判断。
本章未做这些质量评测，只为下一步实验提供机制与反例。

## 11.7 思考题

1. 为什么重复K/V合并后需要log(size)？一般合并是否因此变成无损？
2. 校准时rare只有0.056 attention，为何删除仍可能改变答案？
3. 三条计时路径分别包含什么？哪条能代表完整VLM服务延迟？

> 📖 **参考答案**：[Q1](../../qa/11-token-compression-qa.md#q1) · [Q2](../../qa/11-token-compression-qa.md#q2) · [Q3](../../qa/11-token-compression-qa.md#q3)

## 11.8 一手资料

查阅日期：2026-10-13。算法导读交叉核对论文与作者代码；数学特例/反例与计时是本章独立实验，不复现论文规模。

1. [ToMe原论文§3](https://arxiv.org/html/2210.09461v3)：匹配、size与proportional attention。
2. [ToMe作者merge实现](https://github.com/facebookresearch/ToMe/blob/main/tome/merge.py)：查阅时main的weighted merge。
3. [FastV原论文](https://arxiv.org/html/2403.06764v2)：视觉token排序与语言层压缩。
4. [FastV作者仓库](https://github.com/pkunlp-icler/FastV)：两类推理路径与评测入口，未在本章运行。

## 11.9 附录：代码与真实输出

本书目录运行 `python scripts/run_exercises.py 11`，CPU数学与CUDA可选计时，无需模型权重。

<!-- CODE:exercises/02-vlm-architecture/11_token_compression.py START -->
```python
"""压缩的数学特例、query敏感反例和GPU算子边界计时；非任务质量。"""
import statistics
import torch
import torch.nn.functional as F


def attention(q,k,v,bias=None):
    logits=q@k.T/(k.shape[-1]**.5)
    if bias is not None: logits=logits+bias
    return torch.softmax(logits,-1)@v


def event_ms(fn):
    for _ in range(10): fn()
    torch.cuda.synchronize(); values=[]
    for _ in range(5):
        start=torch.cuda.Event(enable_timing=True); end=torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(20): fn()
        end.record(); end.synchronize(); values.append(start.elapsed_time(end)/20)
    return statistics.median(values)


def main():
    torch.manual_seed(11); torch.set_num_threads(1)
    k=torch.tensor([[2.,0.],[2.,0.],[-1.,1.]],dtype=torch.float64)
    v=torch.tensor([[1.,2.],[1.,2.],[3.,4.]],dtype=torch.float64)
    q=torch.tensor([[.5,1.],[-1.,2.]],dtype=torch.float64)
    full=attention(q,k,v)
    merged_k=k[[0,2]]; merged_v=v[[0,2]]; sizes=torch.tensor([2.,1.],dtype=torch.float64)
    corrected=attention(q,merged_k,merged_v,sizes.log())
    unweighted=attention(q,merged_k,merged_v)
    torch.testing.assert_close(full,corrected,rtol=1e-12,atol=1e-12)
    assert (full-unweighted).abs().max()>1e-3
    print(f'duplicate identical K/V: 3->2 tokens, mass={sizes.tolist()}, proportional_error={(full-corrected).abs().max().item():.3e}, no_mass_error={(full-unweighted).abs().max().item():.6f}')
    rare_k=torch.tensor([[1.,0.],[0.,1.]],dtype=torch.float64)
    rare_v=torch.tensor([[0.],[1.]],dtype=torch.float64)
    calibration=torch.tensor([[4.,0.]],dtype=torch.float64)
    important=torch.tensor([[0.,8.]],dtype=torch.float64)
    weights=torch.softmax(calibration@rare_k.T/(2**.5),-1)
    keep=int(weights.argmax())
    reference=attention(important,rare_k,rare_v)
    pruned=attention(important,rare_k[[keep]],rare_v[[keep]])
    assert keep==0 and reference.item()>.99 and pruned.item()==0.
    print(f'pruning calibration weights={weights.tolist()[0]}, kept={keep}; different_query original={reference.item():.6f}, pruned={pruned.item():.6f}')
    if torch.cuda.is_available():
        q=torch.randn(1,4,128,32,device='cuda',dtype=torch.float32)
        k=torch.randn(1,4,1024,32,device='cuda',dtype=torch.float32); v=torch.randn_like(k)
        def pool(x): return x.reshape(1,4,256,4,32).mean(3)
        small_k=pool(k); small_v=pool(v)
        with torch.no_grad():
            full=lambda:F.scaled_dot_product_attention(q,k,v)
            cached=lambda:F.scaled_dot_product_attention(q,small_k,small_v)
            combined=lambda:F.scaled_dot_product_attention(q,pool(k),pool(v))
            baseline=full(); compressed=cached()
            rel=(compressed-baseline).norm()/baseline.norm()
            print(f'GPU={torch.cuda.get_device_name()}; FP32 Q=[1,4,128,32], KV N=1024->256; mean-group output_rel_L2={rel.item():.6f}')
            for name,fn in [('original_SDPA',full),('precomputed_compressed_SDPA',cached),('pool_plus_SDPA',combined)]:
                print(f'{name} GPU_event_median_ms={event_ms(fn):.6f}; warmup=10, repeats=5x20')
    else: print('无CUDA：跳过GPU计时，未产生性能数字。')
    print('duplicate特例不是一般merge等价证明；计时不含CPU预处理/H2D/视觉塔/LLM，随机mean-group非ToMe或FastV完整实现。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/02-vlm-architecture/11_token_compression.py END -->

<!-- OUTPUT:exercises/02-vlm-architecture/outputs/11_token_compression.txt START -->
```text
duplicate identical K/V: 3->2 tokens, mass=[2.0, 1.0], proportional_error=2.220e-16, no_mass_error=0.305324
pruning calibration weights=[0.9441927807928303, 0.055807219207169745], kept=0; different_query original=0.996519, pruned=0.000000
GPU=NVIDIA GeForce RTX 5090; FP32 Q=[1,4,128,32], KV N=1024->256; mean-group output_rel_L2=0.730549
original_SDPA GPU_event_median_ms=0.085077; warmup=10, repeats=5x20
precomputed_compressed_SDPA GPU_event_median_ms=0.022850; warmup=10, repeats=5x20
pool_plus_SDPA GPU_event_median_ms=0.034198; warmup=10, repeats=5x20
duplicate特例不是一般merge等价证明；计时不含CPU预处理/H2D/视觉塔/LLM，随机mean-group非ToMe或FastV完整实现。
```
<!-- OUTPUT:exercises/02-vlm-architecture/outputs/11_token_compression.txt END -->
