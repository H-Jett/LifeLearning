# 第38章 · VLM提速与评测

## 38.1 固定问题再改实现

先重跑第37章生成权重。保持同一checkpoint、120条留出问答、问题末尾预测位置、FP32/eager基线。本章目标是**模型调用窗口的优化与回归**，端到端服务还需另测图片解码、传输、排队及生成。小词表受控图片不能替代通用VLM评测集。

```mermaid
flowchart LR
 B[固定基线与数据] --> P[独立计时定位]
 P --> C[单项改动]
 C --> Q[logit与答案回归]
 Q --> T[同窗口重复计时]
 T --> D[按工作负载决定保留]
```

## 38.2 缓存改变执行范围

视觉缓存不同于[前缀缓存](../../glossary.md#prefix-caching)[^cache]：这里保存投影特征，后者复用骨干前缀计算。

[^cache]: [KV cache](../../glossary.md#kv-cache)与视觉特征分别需要预算和失效管理。

[HF4.55.2源码](https://github.com/huggingface/transformers/blob/v4.55.2/src/transformers/models/llava/modeling_llava.py)中，视觉输出经projector后替换图像占位符embedding；[HF接口文档](https://huggingface.co/docs/transformers/v4.55.4/en/model_doc/llava)说明特征与输入embedding接口。本章重用已投影特征，仍执行语言prefill，不复用KV。

120条请求特征有效载荷491520字节。正常cache与重算logit最大误差0；滚动错配特征，准确率降为0.25。因此上线需第24章所讲的像素、处理器与权重版本缓存键、租户隔离及容量策略。本例提前准备特征，没有实现缓存键查询、淘汰、复制或miss处理。命中计时不能代表总工作负载。

设命中率h、miss时间Tm、hit时间Th、查找成本Tc，则均值近似Tc＋hTh＋(1−h)Tm；只有这些成本同口径时才可估算，P95还依赖命中分布和排队，不能由均值公式推出。

## 38.3 实测与“不掉点”的范围

| 模型调用，batch1 | 同步host计时中位数ms | 五组范围ms |
|---|---:|---:|
| FP32视觉＋连接器 | 0.768 | 0.758–0.778 |
| FP32完整forward | 6.417 | 6.406–6.439 |
| FP32特征命中 | 5.381 | 5.351–5.481 |
| BF16完整forward | 6.574 | 6.556–6.584 |

5次warmup、5组×20次，每组两端CUDA同步，包含host发起与调度。独立视觉计时不应与完整forward相加。缓存命中本次约快16%，BF16反而略慢：模型太小，dtype转换、调用与调度开销使精度降低不必然加速。[PyTorch CUDA事件文档](https://docs.pytorch.org/docs/2.8/generated/torch.cuda.Event.html)用于区分设备事件与本章host窗口。每次BF16输入转换包含在其窗口内；非生产峰值性能测试。

三个候选在120条留出集均为100%，答案分歧0；BF16最大logit误差0.045114，数值不完全相同。**不掉点只适用于这份集合、这份权重和这个离散任务**。若分数接近决策边界，argmax可能变化；开放文本还要回归解析率、拒答、长序列和多图能力。

## 38.4 从这里走向服务验收

记录checkpoint/processor/data版本、分辨率分桶、重复图比例、输入/输出长度、并发或到达率。将真实服务接到项目4客户端，先验证输出语义，再测TTFT、TPOT、失败率与goodput；每个配置都覆盖短图、长图和cache miss。优化多项时逐项及组合回归，不能只保留最快样本。

> 本章实际加载第37章权重并计时，未运行vLLM/SGLang、真实HTTP服务或容量压测。查阅日期2026-10-13。

## 38.5 思考题

1. 为什么cache命中时间不能直接当整体服务时间？
2. BF16准确率一样是否等于数值相同？
3. 性能比较至少固定哪些条件？

> 📖 **参考答案**：[Q1](../../qa/38-optimize-evaluate-qa.md#q1) · [Q2](../../qa/38-optimize-evaluate-qa.md#q2) · [Q3](../../qa/38-optimize-evaluate-qa.md#q3)

## 38.6 代码与实际输出

在本书目录运行 `python scripts/run_exercises.py 38`。

<!-- CODE:exercises/07-audio-omni/38_optimize_vlm.py START -->
```python
"""加载第37章真实权重，比较视觉cache命中/BF16与留出集回归。"""
import importlib.util
from pathlib import Path
import statistics
import time
import copy
import torch


def measure(fn):
    for _ in range(5): fn()
    times=[]
    for _ in range(5):
        torch.cuda.synchronize(); start=time.perf_counter()
        for _ in range(20): fn()
        torch.cuda.synchronize(); times.append((time.perf_counter()-start)*1000/20)
    return statistics.median(times),min(times),max(times)


@torch.inference_mode()
def main():
    torch.set_num_threads(1); torch.backends.cuda.matmul.allow_tf32=False
    here=Path(__file__).resolve(); base=here.parents[2]
    spec=importlib.util.spec_from_file_location('mm37',here.with_name('37_train_vlm.py'))
    chapter=importlib.util.module_from_spec(spec); spec.loader.exec_module(chapter)
    checkpoint=base/'.exercise-artifacts/mm37_model.pt'
    if not checkpoint.exists(): raise RuntimeError('先运行第37章生成 .exercise-artifacts/mm37_model.pt')
    model=chapter.make_model().cuda().eval(); model.load_state_dict(torch.load(checkpoint,weights_only=True)['state_dict'])
    batch={k:v.cuda() for k,v in chapter.data(372,10,.75).items()}; ids=batch['input_ids'][:,:-1]; pixels=batch['pixel_values']
    def full(m,inputs,images): return m(input_ids=inputs,pixel_values=images,use_cache=False).logits[:,-1]
    def encode(m,images): return torch.cat(m.get_image_features(images,-2,'default'),0)
    def cached(m,inputs,features):
        embedded=m.get_input_embeddings()(inputs).clone(); embedded[inputs==15]=features
        return m(inputs_embeds=embedded,use_cache=False).logits[:,-1]
    ref=full(model,ids,pixels); features=encode(model,pixels)
    hit=cached(model,ids,features); error=(ref-hit).abs().max().item(); assert error<1e-5
    reduced=copy.deepcopy(model).to(torch.bfloat16); bf=full(reduced,ids,pixels.to(torch.bfloat16))
    target=batch['labels'][:,-1]
    for name,out in [('FP32 full',ref),('FP32 feature hit',hit),('BF16 full',bf)]:
        print(f'actual heldout {name}: accuracy={(out.argmax(-1)==target).float().mean().item():.6f}, vs_reference_logit_max_error={(out.float()-ref).abs().max().item():.6f}, answer_disagreements={(out.argmax(-1)!=ref.argmax(-1)).sum().item()}/120')
    wrong=cached(model,ids,features.reshape(120,16,64).roll(2,0).flatten(0,1))
    print(f'negative cache mismatch accuracy={(wrong.argmax(-1)==target).float().mean().item():.6f}')
    print(f'feature cache payload for120 requests={features.numel()*features.element_size()} bytes; no key lookup, eviction, copying or miss costs timed')
    f1=encode(model,pixels[:1])
    for name,fn in [('FP32 visual+connector',lambda:encode(model,pixels[:1])),
                    ('FP32 full',lambda:full(model,ids[:1],pixels[:1])),
                    ('FP32 feature hit',lambda:cached(model,ids[:1],f1)),
                    ('BF16 full',lambda:full(reduced,ids[:1],pixels[:1].to(torch.bfloat16)))]:
        median,lo,hi=measure(fn); print(f'actual batch1 synchronized host timing {name}: median_ms={median:.3f}, group_min={lo:.3f}, group_max={hi:.3f}')
    print('5 warmups, 5 groups x20, same tiny trained weights/input, eager, GPU='+torch.cuda.get_device_name())
    print('模型forward窗口含CPU调度；不含图片解码/H2D/HTTP/排队/生成token，不是服务TTFT或通用不掉点结论。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/07-audio-omni/38_optimize_vlm.py END -->

<!-- OUTPUT:exercises/07-audio-omni/outputs/38_optimize_vlm.txt START -->
```text
actual heldout FP32 full: accuracy=1.000000, vs_reference_logit_max_error=0.000000, answer_disagreements=0/120
actual heldout FP32 feature hit: accuracy=1.000000, vs_reference_logit_max_error=0.000000, answer_disagreements=0/120
actual heldout BF16 full: accuracy=1.000000, vs_reference_logit_max_error=0.045114, answer_disagreements=0/120
negative cache mismatch accuracy=0.250000
feature cache payload for120 requests=491520 bytes; no key lookup, eviction, copying or miss costs timed
actual batch1 synchronized host timing FP32 visual+connector: median_ms=0.768, group_min=0.758, group_max=0.778
actual batch1 synchronized host timing FP32 full: median_ms=6.417, group_min=6.406, group_max=6.439
actual batch1 synchronized host timing FP32 feature hit: median_ms=5.381, group_min=5.351, group_max=5.481
actual batch1 synchronized host timing BF16 full: median_ms=6.574, group_min=6.556, group_max=6.584
5 warmups, 5 groups x20, same tiny trained weights/input, eager, GPU=NVIDIA GeForce RTX 5090
模型forward窗口含CPU调度；不含图片解码/H2D/HTTP/排队/生成token，不是服务TTFT或通用不掉点结论。
```
<!-- OUTPUT:exercises/07-audio-omni/outputs/38_optimize_vlm.txt END -->
