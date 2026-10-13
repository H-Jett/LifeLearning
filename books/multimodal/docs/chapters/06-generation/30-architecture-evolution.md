# 第30章 · 架构演进：UNet、DiT与模型接口

第28–29章定义了生成目标与采样过程。现在替换预测器的骨干：相同噪声目标可以用卷积或Transformer实现；采用Transformer也不自动决定它训练epsilon、velocity还是其他输出。

## 30.1 先画完整生成管线

```mermaid
flowchart LR
    T[文本或其他条件] --> C[条件编码器]
    N[带噪latent与时间] --> D[去噪/速度预测骨干]
    C --> D
    D --> S[采样器更新latent]
    S --> D
    S --> V[最终latent解码为像素]
```

文本编码器、去噪器、自动编码器与scheduler是不同组件。换UNet为DiT[^dit]不等于同时替换VAE，也不等于采样器从DDPM自动变成Flow Matching。接入时须检查latent缩放、通道、patch布局、条件维度、时间方向及输出参数化。

## 30.2 UNet在多尺度上交换信息

生成UNet通常沿下采样路径汇聚空间信息，再上采样恢复分辨率，并通过同分辨率skip传递细节；扩散骨干还接入时间与条件，有的层含self/cross-attention。所以“UNet是纯卷积，不处理长程关系”并不准确。

练习只展示shape：`[2,4,8,8]`经过stride2 Conv得到`[2,8,4,4]`，上采样回8×8，再与原输入拼接成`[2,12,8,8]`，输出回`[2,4,8,8]`。它没有时间、文本或真实SD模块，不是SD UNet复现。

SDXL论文及作者配置采用UNet，增加/调整条件机制；论文描述两个文本编码器、额外size/crop信息及可选refinement阶段。不能将SDXL称为“已经把UNet换成DiT”。本文不复制参数量、层数和榜单数字，具体checkpoint按配置查。

## 30.3 DiT把latent变成patch序列

原始DiT在latent patch上用Transformer预测生成所需输出，并通过时间与类别等条件调制模块。带噪latent的所有位置都是已知输入，普通图像去噪attention不需照搬文本生成的causal mask。

本例latent为`[2,4,8,8]`，patch边长2，展开成`[2,16,16]`：16个空间patch，每patch有`4×2²=16`个值。unfold/fold不重叠往返逐元素完全一致，还原后求和的输入梯度全为1。这只验证布局，不验证学习后的自动编码器重构。

| latent 8×8的patch边长 | token数 | 每头稠密score元素 |
|---:|---:|---:|
| 1 | 64 | 4096 |
| 2 | 16 | 256 |
| 4 | 4 | 16 |

patch变大时空间序列变短，但每个patch向量包含更多值，投影和输出层也受影响，细节建模需实际评测。表只统计score数量，不能作为所有骨干的耗时或质量预测。

## 30.4 adaLN-zero：条件怎样进入block

adaLN[^adaln]将条件映射成shift/scale等调制量，调制归一化后的hidden；adaLN-zero还对残差分支加门控，并将调制输出初始为0。形式可写：

```text
h = LayerNorm(x) * (1+scale(c)) + shift(c)
x_next = x + gate(c) * branch(h)
```

本章CPU float64模块使用一个attention头与MLP，直接对block输出施加MSE。初始化时输出与输入误差0，attention权重梯度0，调制权重梯度.060360；一次SGD更新后attention梯度范数.000283。

零门控可以在初始化屏蔽分支对输出的作用，同时门控本身学习。这个梯度时序属于**本例block和直接损失**：完整原始DiT还初始化最终输出层，其上游梯度启动过程也受输出头影响。不能把这里的“第一步调制梯度非零”宣布为整个DiT训练的通用事实。

## 30.5 SD、SDXL、DiT、FLUX要按版本区分

| 本章讨论范围 | 核对到的结构 | 重要边界 |
|---|---|---|
| LDM/早期Stable Diffusion路线 | 自动编码器latent、条件UNet | 不是所有后来同名系列都使用同一骨干 |
| 原始SDXL论文与作者base配置 | UNet、扩展条件与文本编码 | refiner是另一个阶段/组件，不能与base混记 |
| 原始DiT论文与作者实现 | latent patch Transformer、条件调制 | 原论文类别条件实验不等于完整文本生成产品 |
| 作者FLUX.1推理仓库的Flux类 | 文本/图像double-stream后接single-stream，源码标注flow matching | 本章仅查阅该仓库实现，不概括后来所有FLUX型号 |

查阅时FLUX.1仓库的`model.py`先分别投影图像与文本，double-stream blocks处理两路，再拼接经过single-stream blocks，末尾取图像位置输出；条件含时间、向量条件与可配置guidance embedding。这一描述**仅对应查阅的作者源码**，没有下载权重或核算其参数量。guidance embedding也不能直接视作第31章两路CFG调用。

框架名称和模型名称容易掩盖接口差异。读配置时将表示空间、骨干、条件、预测目标与采样器分别填入账本，再找对应源码；不要将一个pipeline里所有组件都叫“DiT”，也不要把任意连续latent当成另一模型VAE的输出。

## 30.6 思考题

1. 换成Transformer骨干，是否自动变成Flow Matching模型？
2. patch数减少16倍，能否直接说端到端加速16倍？
3. 为什么本例adaLN-zero梯度不能直接推广到完整DiT第一步？

> 📖 **参考答案**：[Q1](../../qa/30-architecture-evolution-qa.md#q1) · [Q2](../../qa/30-architecture-evolution-qa.md#q2) · [Q3](../../qa/30-architecture-evolution-qa.md#q3)

## 30.7 参考资料

查阅日期：2026-10-13。作者main源码未固定提交，只报告查阅时结构；实验模块为本书实现。

- [DiT论文](https://arxiv.org/abs/2212.09748)与[作者models.py](https://github.com/facebookresearch/DiT/blob/main/models.py)：latent Transformer和adaLN-zero，未运行完整官方模型。
- [SDXL论文v1](https://arxiv.org/html/2307.01952v1)与[作者base配置](https://github.com/Stability-AI/generative-models/blob/main/configs/inference/sd_xl_base.yaml)：UNet和条件来源。
- [FLUX.1作者仓库](https://github.com/black-forest-labs/flux)与[Flux源码](https://github.com/black-forest-labs/flux/blob/main/src/flux/model.py)：仅查阅时的双/单stream与条件接口，不报泛化性能。
- [LDM论文](https://arxiv.org/abs/2112.10752)：表示空间与骨干的两阶段背景。

[^dit]: [DiT](../../glossary.md#dit)。
[^adaln]: [adaLN](../../glossary.md#adaln)。

## 附录：代码与真实输出

<!-- CODE:exercises/06-generation/30_architecture.py START -->
```python
"""CPU随机模块：latent patch往返、UNet skip与adaLN-zero门控梯度。"""
import torch
from torch import nn
from torch.nn import functional as F


class AdaZero(nn.Module):
    def __init__(self,d=32):
        super().__init__()
        self.norm1=nn.LayerNorm(d,elementwise_affine=False,eps=1e-6)
        self.norm2=nn.LayerNorm(d,elementwise_affine=False,eps=1e-6)
        self.qkv=nn.Linear(d,3*d); self.projection=nn.Linear(d,d)
        self.mlp=nn.Sequential(nn.Linear(d,4*d),nn.GELU(approximate='tanh'),nn.Linear(4*d,d))
        self.modulation=nn.Sequential(nn.SiLU(),nn.Linear(d,6*d))
        nn.init.zeros_(self.modulation[-1].weight); nn.init.zeros_(self.modulation[-1].bias)
    def forward(self,x,condition):
        shift1,scale1,gate1,shift2,scale2,gate2=self.modulation(condition).chunk(6,-1)
        h=self.norm1(x)*(1+scale1[:,None])+shift1[:,None]
        q,k,v=self.qkv(h).chunk(3,-1)
        attention=(q@k.transpose(-1,-2)/x.shape[-1]**.5).softmax(-1)
        x=x+gate1[:,None]*self.projection(attention@v)
        h=self.norm2(x)*(1+scale2[:,None])+shift2[:,None]
        return x+gate2[:,None]*self.mlp(h)


def main():
    torch.set_num_threads(1); torch.manual_seed(30)
    latent=torch.arange(2*4*8*8,dtype=torch.float64).reshape(2,4,8,8).requires_grad_()
    patches=F.unfold(latent,kernel_size=2,stride=2).transpose(1,2)
    reconstructed=F.fold(patches.transpose(1,2),output_size=(8,8),kernel_size=2,stride=2)
    assert torch.equal(latent,reconstructed)
    reconstructed.sum().backward(); assert torch.equal(latent.grad,torch.ones_like(latent))
    print(f'latent={list(latent.shape)}, patch=2, patch_vectors={list(patches.shape)}, exact_unpatchify=True, input_gradient_all_one=True')
    for p in [1,2,4]:
        n=(8//p)**2
        print(f'ANALYTICAL latent grid8x8 patch={p}: tokens={n}, dense attention score entries per head={n*n}')
    # UNet最小shape例：下采样、上采样与同分辨率skip拼接；不是SD UNet。
    x=torch.randn(2,4,8,8)
    down=nn.Conv2d(4,8,3,stride=2,padding=1)(x)
    up=F.interpolate(down,size=x.shape[-2:],mode='nearest')
    joined=torch.cat([up,x],1); output=nn.Conv2d(12,4,3,padding=1)(joined)
    assert output.shape==x.shape
    print(f'toy UNet skip: down={list(down.shape)}, up={list(up.shape)}, concatenated={list(joined.shape)}, out={list(output.shape)}')
    block=AdaZero().double(); features=torch.randn(2,16,32,dtype=torch.float64)
    condition=torch.randn(2,32,dtype=torch.float64); target=torch.randn_like(features)
    y=block(features,condition); identity=(y-features).abs().max().item()
    loss=F.mse_loss(y,target); loss.backward()
    first_attention=block.qkv.weight.grad.norm().item()
    first_modulation=block.modulation[-1].weight.grad.norm().item()
    assert identity==0 and first_attention==0 and first_modulation>0
    print(f'adaLN-zero initial: identity_error={identity}, attention_weight_grad_norm={first_attention}, modulation_grad_norm={first_modulation:.6f}')
    torch.optim.SGD(block.parameters(),lr=.1).step(); block.zero_grad(set_to_none=True)
    F.mse_loss(block(features,condition),target).backward()
    later=block.qkv.weight.grad.norm().item(); assert later>0
    print(f'after one modulation update: attention_weight_grad_norm={later:.6f}')
    print('本block为单头、无完整位置/时间/类别embed与输出层的机制实现，不是完整DiT；UNet是shape示例。没有SD/SDXL/FLUX权重、VAE或生成质量/性能复现。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/06-generation/30_architecture.py END -->

<!-- OUTPUT:exercises/06-generation/outputs/30_architecture.txt START -->
```text
latent=[2, 4, 8, 8], patch=2, patch_vectors=[2, 16, 16], exact_unpatchify=True, input_gradient_all_one=True
ANALYTICAL latent grid8x8 patch=1: tokens=64, dense attention score entries per head=4096
ANALYTICAL latent grid8x8 patch=2: tokens=16, dense attention score entries per head=256
ANALYTICAL latent grid8x8 patch=4: tokens=4, dense attention score entries per head=16
toy UNet skip: down=[2, 8, 4, 4], up=[2, 8, 8, 8], concatenated=[2, 12, 8, 8], out=[2, 4, 8, 8]
adaLN-zero initial: identity_error=0.0, attention_weight_grad_norm=0.0, modulation_grad_norm=0.060360
after one modulation update: attention_weight_grad_norm=0.000283
本block为单头、无完整位置/时间/类别embed与输出层的机制实现，不是完整DiT；UNet是shape示例。没有SD/SDXL/FLUX权重、VAE或生成质量/性能复现。
```
<!-- OUTPUT:exercises/06-generation/outputs/30_architecture.txt END -->
