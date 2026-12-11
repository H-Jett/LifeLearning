# 第26章 · 量化与端侧：压缩了哪些张量

VLM的视觉塔、连接器、语言模型和KV不必采用同一种精度。把语言权重压到低bit，不表示图像解码、视觉激活和长序列KV都按相同比例变小；端侧容量必须按完整路径记账。

## 26.1 四个独立选择

| 对象 | 主要问题 | 验收范围 |
|---|---|---|
| 视觉塔权重/激活 | 图像输入与视觉特征的量化误差 | 自然图、OCR、图表等目标分布分别评测 |
| 连接器 | 误差进入LLM的接口 | 特征与语言端logits/任务结果 |
| LLM权重/激活 | 语言计算与kernel格式 | 语言和视觉任务、prefill/decode分别计时 |
| KV cache | 长上下文存储与读取误差 | 不同前缀/输出长度与cache布局 |

W8A8、W4A16等记号需注明实际weight/activation dtype及格式；不应只写“8bit模型”。PTQ[^ptq]在训练完成后量化，QAT则在训练中考虑量化误差；具体方法、校准、保留高精度的层和kernel不同，不能用名称推断完整模型质量。

## 26.2 先理解scale与剪裁

本章自定义对称INT8权重存储：`scale=max(abs(W))/127`，`q=round(W/scale)`再clip到`[-127,127]`，重构为`q × scale`。零幅值时为避免除0设scale下限。它不是AWQ、GPTQ或SmoothQuant。

若整张矩阵共享scale，大幅值通道决定步长，小通道可能几乎全部变0。受控4×16矩阵各行幅值量级为`.01/.1/1/10`：per-tensor量化后的相对RMSE为`1/.2663/.02443/.00300`；per-row后约`.00378/.00477/.00516/.00300`。per-row更精细但需额外scale，本例权重加scale存储从68变80字节，原FP32权重为256字节。

激活校准也需看输入分布。人工例用`[-1,1]`校准、`[-20,20]`均匀网格评估，约94.76%值超出校准范围，重构最大值只能到1。这个例子是数值机制，不是实际视觉数据的饱和率。

SmoothQuant论文用等价变换迁移激活与权重的量化难度；AWQ论文用激活统计识别并保护重要权重通道。本章只介绍论文目标，未复现其算法、低bit格式或性能数字。VLM校准应覆盖目标图像类型、分辨率和模态组合；“文字校准集足以代表视觉路径”需要证据，不能默认成立。

## 26.3 真机：分段量化真实tiny HF模型

CPU上运行随机tiny HF LLaVA，CLIP两层hidden16、Llama两层hidden32、16×16图、patch8、batch2。将指定模块中的Linear权重替换为INT8 buffer与每行FP32 scale，bias保持FP32；Conv、embedding、norm等不变。输出头另行替换，不能只遍历它的子模块而漏掉它本身。

**每次forward都反量化成FP32并调用普通F.linear**，没有原生INT8矩阵kernel。统计的是模型参数/buffer payload，非运行峰值。

| 配置 | 替换Linear数 | payload字节 | logits最大误差 | logits相对L2 |
|---|---:|---:|---:|---:|
| 原FP32 | 0 | 119736 | 0 | 0 |
| 仅视觉Linear | 12 | 108344 | .001561 | .002567 |
| 语言Linear与输出头 | 15 | 63544 | .003316 | .010617 |
| 视觉、连接器、语言Linear | 29 | 47800 | .004093 | .010949 |

相同模型与输入逐段替换，输出均有限；两样本最后位置argmax均与原模型相同。**只有两个随机样本**，并不能证明视觉质量不降，更不能由此推断一般模型“视觉塔更容易量化”。实际任务需要真实预训练checkpoint及独立评测。

量化了视觉塔最后未被选中特征层的Linear也会减少存储，但未必影响本步logits；记账与任务影响应分开。payload未计反量化临时权重、KV、输入、allocator和并行副本，不能说推理峰值也同比降到47800字节。

## 26.4 端侧加速依赖完整执行路径

```mermaid
flowchart LR
    C[目标设备与任务分布] --> Q[逐段量化及校准]
    Q --> K[匹配kernel、packing与布局]
    K --> E[完整模型数值与任务评测]
    E --> T[含解码/传输的端到端计时与峰值]
```

低bit存储只有在匹配kernel、权重packing、scale读取和shape时才可能转化为加速；每次反量化可能反而增加工作。第25章的引擎支持还需结合量化格式与硬件版本检查，本章没有端侧设备或引擎量化复现。

端侧要同时预算权重、KV、视觉激活、图像/视频解码和运行时内存，测冷启动与热请求，关注功耗和持续运行状态。减少分辨率、帧数或token可以改变任务质量，不能作为“同任务量化更快”的无条件证据。

真实验收先定义允许的质量变化与失败类型，再按视觉/语言/整体替换定位误差；记录校准与验证分布、revision、保留高精度模块、dtype/格式、kernel、长度分布和测量窗口。量化方案的“支持”与“在目标设备上满足容量、质量和延迟”是不同结论。

## 26.5 思考题

1. 为什么INT8权重buffer减少，不一定减少同样比例的峰值或延迟？
2. 本例语言替换的误差更大，能否推广到所有VLM？
3. per-row scale解决了什么，还没有解决什么？

> 📖 **参考答案**：[Q1](../../qa/26-quantization-edge-qa.md#q1) · [Q2](../../qa/26-quantization-edge-qa.md#q2) · [Q3](../../qa/26-quantization-edge-qa.md#q3)

## 26.6 参考资料

查阅日期：2026-10-13。不引用论文加速或质量数字。

- [AWQ论文](https://arxiv.org/abs/2306.00978)：激活相关的weight-only方法，查阅页面为v6；本章未复现。
- [SmoothQuant论文](https://arxiv.org/abs/2211.10438)：W8A8与等价变换，查阅页面为v7；本章未复现。
- [vLLM量化文档](https://docs.vllm.ai/en/latest/features/quantization/)：查阅时的格式与硬件支持入口，未据此承诺本机可用。
- [HF LLaVA 4.55.2源码](https://github.com/huggingface/transformers/blob/v4.55.2/src/transformers/models/llava/modeling_llava.py)：本章实际模型结构。量化存储规则由本书明确自定义。

[^ptq]: [PTQ](../../glossary.md#ptq)。

## 附录：代码与真实输出

<!-- CODE:exercises/05-inference/26_quantization.py START -->
```python
"""真实HF小VLM的视觉/语言weight-only INT8存储；forward反量化为FP32，无INT8 kernel。"""
import copy
import torch
import transformers
from torch import nn
from torch.nn import functional as F
from transformers import CLIPVisionConfig,LlamaConfig,LlavaConfig,LlavaForConditionalGeneration


def quantize(weight,per_row):
    scale=weight.abs().amax(-1,keepdim=True) if per_row else weight.abs().max()
    scale=(scale/127).clamp_min(1e-12)
    q=(weight/scale).round().clamp(-127,127).to(torch.int8)
    return q,scale


class StoredInt8Linear(nn.Module):
    def __init__(self,linear):
        super().__init__()
        q,s=quantize(linear.weight.detach(),True)
        self.register_buffer('qweight',q); self.register_buffer('scale',s)
        self.register_buffer('bias',None if linear.bias is None else linear.bias.detach().clone())
    def forward(self,x): return F.linear(x,self.qweight.float()*self.scale,self.bias)


def replace_linears(module):
    count=0
    for name,child in list(module.named_children()):
        if isinstance(child,nn.Linear):
            setattr(module,name,StoredInt8Linear(child)); count+=1
        else: count+=replace_linears(child)
    return count


def payload(module):
    return sum(t.numel()*t.element_size() for t in list(module.parameters())+list(module.buffers()))


@torch.inference_mode()
def main():
    torch.set_num_threads(1); torch.manual_seed(26)
    weight=torch.randn(4,16)*torch.tensor([.01,.1,1.,10.])[:,None]
    for per_row in [False,True]:
        q,s=quantize(weight,per_row); error=((q.float()*s)-weight).square().mean(-1).sqrt()
        relative=error/weight.square().mean(-1).sqrt()
        print(f'controlled row scales: per_row={per_row}, per_row_relative_RMSE={relative.tolist()}, stored_weight_plus_scale_bytes={q.numel()+s.numel()*4}, original_FP32_bytes={weight.numel()*4}')
    calibrated_scale=torch.tensor(1./127)
    shifted=torch.linspace(-20,20,401)
    integer=(shifted/calibrated_scale).round().clamp(-127,127)
    saturation=(shifted.abs()>1).float().mean().item()
    print(f'ANALYTICAL toy activation calibration range=[-1,1], evaluation range=[-20,20], out_of_range_fraction={saturation:.6f}, dequantized_max={(integer*calibrated_scale).abs().max().item()}')
    v=CLIPVisionConfig(image_size=16,patch_size=8,hidden_size=16,intermediate_size=32,
                      num_hidden_layers=2,num_attention_heads=2,attention_dropout=0.)
    l=LlamaConfig(vocab_size=32,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
                 num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=32,pad_token_id=0)
    cfg=LlavaConfig(vision_config=v.to_dict(),text_config=l.to_dict(),image_token_index=31,
                    image_seq_length=4,vision_feature_layer=-2,vision_feature_select_strategy='default')
    cfg._attn_implementation='eager'
    model=LlavaForConditionalGeneration(cfg).eval()
    ids=torch.tensor([[1,31,31,31,31,2,3],[1,31,31,31,31,4,5]])
    pixels=torch.randn(2,3,16,16)
    args={'input_ids':ids,'pixel_values':pixels,'attention_mask':torch.ones_like(ids),'use_cache':False}
    reference=model(**args).logits; full_bytes=payload(model)
    print(f'actual CPU FP32 tiny HF LLaVA, torch={torch.__version__}, transformers={transformers.__version__}, model_tensor_payload_bytes={full_bytes}')
    for name in ['vision_only','language_only','vision_connector_language']:
        quantized=copy.deepcopy(model); replaced=0
        if name in ('vision_only','vision_connector_language'): replaced+=replace_linears(quantized.vision_tower)
        if name=='vision_connector_language': replaced+=replace_linears(quantized.multi_modal_projector)
        if name in ('language_only','vision_connector_language'):
            replaced+=replace_linears(quantized.language_model)
            # 输出头本身是Linear，不是它的子模块。
            quantized.lm_head=StoredInt8Linear(quantized.lm_head); replaced+=1
        output=quantized(**args).logits
        err=(output-reference).abs().max().item(); rel=(output-reference).norm()/reference.norm()
        assert torch.isfinite(output).all() and err<.1
        agree=(output[:,-1].argmax(-1)==reference[:,-1].argmax(-1)).float().mean().item()
        print(f'{name}: replaced_linears={replaced}, tensor_payload_bytes={payload(quantized)}, logits_max_error={err:.6f}, logits_relative_L2={rel.item():.6f}, two_last_position_argmax_agreement={agree:.2f}')
    print('weight-only存储：保留conv、embedding、norm等原dtype；每次forward反量化到FP32并创建临时权重，未运行原生INT8算子。')
    print('payload不含临时反量化、allocator、KV或并行副本；两样本随机logits一致率不等于视觉任务质量、端侧容量或速度。未复现AWQ/SmoothQuant。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/05-inference/26_quantization.py END -->

<!-- OUTPUT:exercises/05-inference/outputs/26_quantization.txt START -->
```text
controlled row scales: per_row=False, per_row_relative_RMSE=[1.0, 0.2663005292415619, 0.02442578785121441, 0.00300241238437593], stored_weight_plus_scale_bytes=68, original_FP32_bytes=256
controlled row scales: per_row=True, per_row_relative_RMSE=[0.0037769051268696785, 0.004768032114952803, 0.005162469111382961, 0.00300241238437593], stored_weight_plus_scale_bytes=80, original_FP32_bytes=256
ANALYTICAL toy activation calibration range=[-1,1], evaluation range=[-20,20], out_of_range_fraction=0.947631, dequantized_max=1.0
actual CPU FP32 tiny HF LLaVA, torch=2.8.0a0+5228986c39.nv25.05, transformers=4.55.2, model_tensor_payload_bytes=119736
vision_only: replaced_linears=12, tensor_payload_bytes=108344, logits_max_error=0.001561, logits_relative_L2=0.002567, two_last_position_argmax_agreement=1.00
language_only: replaced_linears=15, tensor_payload_bytes=63544, logits_max_error=0.003316, logits_relative_L2=0.010617, two_last_position_argmax_agreement=1.00
vision_connector_language: replaced_linears=29, tensor_payload_bytes=47800, logits_max_error=0.004093, logits_relative_L2=0.010949, two_last_position_argmax_agreement=1.00
weight-only存储：保留conv、embedding、norm等原dtype；每次forward反量化到FP32并创建临时权重，未运行原生INT8算子。
payload不含临时反量化、allocator、KV或并行副本；两样本随机logits一致率不等于视觉任务质量、端侧容量或速度。未复现AWQ/SmoothQuant。
```
<!-- OUTPUT:exercises/05-inference/outputs/26_quantization.txt END -->
