# 第 6 章 连接器三条路线：映射、压缩与注入

> 从文本世界类比：把另一套embedding接入LLM，先解决表示空间，再决定它进入哪个位置、占多少序列长度。

## 6.1 三个问题别压成一个hidden size

连接器[^connector]面对视觉特征[B,N,Dv]，至少要解决通道映射、token数量与注入方式。
其中Q-Former[^qformer]使用learned queries，cross-attention[^crossattention]则让一组query读取另一组memory。
`Dv==Dlm`只保证可做张量运算，不说明两种表征已语义对齐。

[^connector]: [连接器](../../glossary.md#connector)
[^qformer]: [Q-Former](../../glossary.md#q-former)
[^crossattention]: [Cross-attention](../../glossary.md#cross-attention)

| 路线 | 典型接口 | token数量 | 对LLM的接入 |
|---|---|---|---|
| 逐token linear/MLP | [B,N,Dv]→[B,N,Dlm] | 通常保留N | 插入/替换输入embedding |
| learned-query压缩 | [B,N,Dv]→[B,Q,Dq]→[B,Q,Dlm] | 固定Q | 可作为视觉soft prefix |
| 层间cross-attention | text queries读取视觉memory | 文本输出长T | 在语言层之间注入视觉信息 |

这是接口分类，不是互斥模型家族。Flamingo同时有Perceiver Resampler与层间cross-attention；
BLIP-2先用Q-Former，再投影接入语言模型。[1][2]

```mermaid
flowchart LR
    V["视觉特征 N×Dv"] --> P["逐token projector"] --> I["N个输入向量"]
    V --> Q["learned queries读取视觉"] --> C["Q个压缩向量"]
    V --> M["视觉memory"] --> A["语言层中的cross-attention"]
    T["文本hidden"] --> A --> O["更新后的文本hidden"]
```

## 6.2 Linear与MLP：只改变通道，不自动减少token

线性层每个token使用同一映射；两层MLP增加非线性，仍可逐token应用。
LLaVA作者builder提供linear与`mlpNx_gelu`等类型，读取实际配置才能确认。[3]
这份main源码仅作为查阅快照；本章实验独立定义小层，不声称所有LLaVA都使用同一种连接器。

本机随机输入[B=2,N=7,Dv=32]，输出Dlm=48：

- linear参数为32×48+48=1,584；
- 两层MLP(32→48→48)参数为1,584+(48×48+48)=3,936。

二者都输出[2,7,48]。实验还比较中点映射：
仿射层满足 `f((a+b)/2)=(f(a)+f(b))/2`，GELU MLP通常不满足。
它验证非线性与shape，不比较训练后效果。
“MLP参数多，所以更能保留OCR细节”仍需要任务数据对照，而非参数数目推断。

## 6.3 Q-Former：learned queries不是CLS复制品

BLIP-2让可学习query通过self/cross-attention提取视觉信息，输出数由query数量决定，
不随输入patch数直接增长；输出再通过映射接入冻结LLM。[1][4]
原论文还包含多种训练目标及query/text交互mask，本章没有复现完整预训练流程。
把简单平均池化称为Q-Former，会遗漏可学习query、交互结构与训练目标。

实验实际调用transformers4.55.2 `Blip2QFormerModel`，随机两层、hidden32、4heads、Q=4，dropout=0。
视觉输入N=7和19，都输出[2,4,32]，并验证输出可对视觉输入反向传播。
配置每层cross-attention，是本章小配置，不把它当原论文默认值。

对于**已经算好的**视觉向量，同时置换K/V的行，在本例无另加视觉位置偏置下，输出基本不变。
这符合cross-attention对成对memory重排的计算性质。
不等于随意打乱原始图像patch也无影响：视觉特征通常已经含位置/上下文，视觉塔过程也会改变。
固定Q限制接口容量，但它是否损失细粒度能力要看训练与任务，不能只凭输出数断言质量。

## 6.4 Flamingo：视觉不必全部塞进文本self-attention序列

Flamingo原论文先重采样视觉特征，再在冻结语言层之间插入带门控的cross-attention组件。[2]
文本hidden作为query，视觉memory作为K/V；输出保留文本位置，另有图像/文本因果关系的mask。
OpenFlamingo是公开复现实现，代码使用tanh gate和零初始化，不是原始闭源模型的源码。[5]

最小门控写为 `out=text+tanh(g)*cross_attn(text,visual)`。
g=0时输出等于text，视觉分支参数梯度被gate系数压为0；gate自身仍可能获得非零梯度。
本章实际随机特征验证这一点；g=.5时视觉输入得到非零梯度。
这只验证一个门控机制，没有实现完整Flamingo、Perceiver、interleaved media mask或多图few-shot。

## 6.5 冻结权重与切断计算图不同

只把下游LLM参数设为requires_grad=False，仍可让loss梯度穿过其运算，更新上游projector。
若把投影输出detach，或把整个下游forward包进no_grad，会切断需要的上游路径。
本章用冻结Linear充当最小下游函数：其参数grad为None，projector权重有非零grad；detach后输出不再需要梯度。
冻结减少待更新状态，不自动消除所有为了输入梯度而保存的激活。

## 6.6 成本应在哪个阶段算

输入序列路线把N个视觉向量送入LLM，文本T与视觉N共同影响该实现的prefill/缓存。
固定Q的路线仍需视觉塔处理N个patch，以及query读取这些特征；没有让视觉侧N消失。
层间cross-attention还有视觉K/V投影、memory与读取成本，不能因文本self-attention长度没变就记为0。
本章只测接口/梯度，没有给三种路线速度或质量排名。

## 6.7 思考题

1. 把Dv映射到Dlm，为什么既不证明图文对齐，也不代表token变少？
2. 固定query数如何控制输出接口？memory置换实验不证明什么？
3. 冻结下游和detach上游输出，哪个仍允许训练projector？
4. 零gate时视觉分支没梯度，为何训练仍可能开始？

> 📖 **参考答案**：[Q1](../../qa/06-connectors-qa.md#q1) · [Q2](../../qa/06-connectors-qa.md#q2) · [Q3](../../qa/06-connectors-qa.md#q3) · [Q4](../../qa/06-connectors-qa.md#q4)

## 6.8 一手资料

查阅日期：2026-10-12。方法以论文为准；固定HF源码/本机接口交叉核对Q-Former，作者main源码仅为查阅快照。

1. [BLIP-2原论文§3](https://arxiv.org/html/2301.12597v3)：queries与两阶段接口。
2. [Flamingo原论文§3.1](https://arxiv.org/html/2204.14198v1)：resampler、层间注入与mask。
3. [LLaVA作者projector builder](https://github.com/haotian-liu/LLaVA/blob/main/llava/model/multimodal_projector/builder.py)。
4. [transformers v4.55.2 BLIP-2](https://github.com/huggingface/transformers/blob/v4.55.2/src/transformers/models/blip_2/modeling_blip_2.py)。
5. [OpenFlamingo公开复现helpers](https://github.com/mlfoundations/open_flamingo/blob/main/open_flamingo/src/helpers.py)：gate实现。

## 6.9 附录：代码与真实输出

本书目录运行 `python scripts/run_exercises.py 06`。随机配置不需权重；优先CUDA，CPU可回退。

<!-- CODE:exercises/02-vlm-architecture/06_connectors.py START -->
```python
"""随机小配置：真实HF Q-Former接口、projector与门控梯度；非语义/质量实验。"""
import torch
import torch.nn.functional as F
import transformers
from transformers import Blip2QFormerConfig,Blip2QFormerModel


def main():
    torch.manual_seed(6); torch.set_num_threads(1)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    print(f'device={device}, torch={torch.__version__}, transformers={transformers.__version__}')
    image=torch.randn(2,7,32,device=device)
    linear=torch.nn.Linear(32,48).to(device)
    mlp=torch.nn.Sequential(torch.nn.Linear(32,48),torch.nn.GELU(),torch.nn.Linear(48,48)).to(device)
    a=torch.randn_like(image); b=torch.randn_like(image)
    for name,module in [('linear',linear),('MLP',mlp)]:
        output=module(image)
        midpoint_error=(module((a+b)/2)-(module(a)+module(b))/2).abs().max().item()
        assert output.shape==(2,7,48)
        if name=='linear': assert midpoint_error<1e-5
        else: assert midpoint_error>1e-3
        print(f'{name}: output={list(output.shape)}, parameters={sum(p.numel() for p in module.parameters())}, affine_midpoint_error={midpoint_error:.6f}')
    cfg=Blip2QFormerConfig(hidden_size=32,num_hidden_layers=2,num_attention_heads=4,
                          intermediate_size=64,encoder_hidden_size=32,cross_attention_frequency=1,
                          hidden_dropout_prob=0.,attention_probs_dropout_prob=0.)
    model=Blip2QFormerModel(cfg).to(device).eval()
    query=torch.nn.Parameter(torch.randn(2,4,32,device=device))
    for count in (7,19):
        features=torch.randn(2,count,32,device=device,requires_grad=True)
        output=model(query_embeds=query,encoder_hidden_states=features).last_hidden_state
        permuted=model(query_embeds=query,encoder_hidden_states=features[:,torch.randperm(count,device=device)]).last_hidden_state
        error=(output-permuted).abs().max().item()
        torch.testing.assert_close(output,permuted,rtol=1e-5,atol=1e-5)
        grad,=torch.autograd.grad(output[:,:,0].sum(),features)
        assert output.shape==(2,4,32) and grad.norm()>0
        print(f'HF Q-Former: input_N={count}, query_Q=4, output={list(output.shape)}, feature_grad_norm={grad.norm().item():.6f}, permutation_error={error:.3e}')
    # 独立最小门控机制，不声称复现整个Flamingo或其media mask。
    text=torch.randn(2,5,32,device=device)
    for gate_value in (0.,.5):
        features=image.detach().clone().requires_grad_()
        gate=torch.tensor(gate_value,device=device,requires_grad=True)
        branch=F.scaled_dot_product_attention(text[:,None],features[:,None],features[:,None])[:,0]
        out=text+gate.tanh()*branch
        dg,dv=torch.autograd.grad(out.square().sum(),(gate,features))
        if gate_value==0.: assert torch.equal(out,text) and dv.norm()==0 and dg.abs()>0
        else: assert dv.norm()>0
        print(f'gated cross-attention: gate={gate_value}, text_length={out.shape[1]}, identity_diff={(out-text).abs().max().item():.6f}, gate_grad={dg.item():.6f}, visual_grad_norm={dv.norm().item():.6f}')
    frozen=torch.nn.Linear(48,3).to(device).requires_grad_(False)
    projected=linear(image)
    loss=frozen(projected).square().mean(); loss.backward()
    assert linear.weight.grad.norm()>0 and all(p.grad is None for p in frozen.parameters())
    detached=frozen(linear(image).detach())
    assert not detached.requires_grad
    print(f'frozen downstream: projector_grad_norm={linear.weight.grad.norm().item():.6f}, frozen_parameter_grad=None; detach blocks upstream graph')
    print('全部随机权重/特征；Q-Former用真实接口，其余为最小机制。未做预训练/完整Flamingo/质量/速度实验。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/02-vlm-architecture/06_connectors.py END -->

<!-- OUTPUT:exercises/02-vlm-architecture/outputs/06_connectors.txt START -->
```text
device=cuda, torch=2.8.0a0+5228986c39.nv25.05, transformers=4.55.2
linear: output=[2, 7, 48], parameters=1584, affine_midpoint_error=0.000000
MLP: output=[2, 7, 48], parameters=3936, affine_midpoint_error=0.205711
HF Q-Former: input_N=7, query_Q=4, output=[2, 4, 32], feature_grad_norm=0.040945, permutation_error=1.192e-07
HF Q-Former: input_N=19, query_Q=4, output=[2, 4, 32], feature_grad_norm=0.024859, permutation_error=5.960e-08
gated cross-attention: gate=0.0, text_length=5, identity_diff=0.000000, gate_grad=48.239746, visual_grad_norm=0.000000
gated cross-attention: gate=0.5, text_length=5, identity_diff=0.521068, gate_grad=79.097939, visual_grad_norm=12.471933
frozen downstream: projector_grad_norm=0.485261, frozen_parameter_grad=None; detach blocks upstream graph
全部随机权重/特征；Q-Former用真实接口，其余为最小机制。未做预训练/完整Flamingo/质量/速度实验。
```
<!-- OUTPUT:exercises/02-vlm-architecture/outputs/06_connectors.txt END -->
