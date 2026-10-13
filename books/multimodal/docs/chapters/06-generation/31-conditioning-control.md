# 第31章 · 条件与可控：引导、控制分支和编辑

生成模型能接收条件，不表示它必然精确遵循条件。条件编码、采样引导、参数适配和空间约束位于不同计算边界，应分别解释与验证。

## 31.1 CFG组合两路预测

Classifier-free guidance（CFG）[^cfg]使用条件与无条件预测，不需额外训练一个图像分类器。训练中常随机去掉条件，让同一模型学两路；空条件的表示需要模型训练契约，不能任意将所有embedding置0。

本章定义：

`epsilon_guided = epsilon_uncond + w × (epsilon_cond - epsilon_uncond)`。

w=0为无条件，w=1为普通条件，w>1为外推。有些论文/实现写为`(1+g)*cond-g*uncond`，对应这里w=1+g；比较“scale=0/1”前先检查约定。所谓negative prompt通常让基准分支也带一个条件，不再严格是无条件分布。

两路可以分别执行，也可以合进batch；合batch不让两路计算与内存免费消失。第30章某些模型的guidance embedding又是另一种训练接口，不能默认再套两路CFG就兼容。

## 31.2 真机：条件分类正确不等于分布正确

本书自定义两类一维Gaussian，中心−1/+1，各标准差.25、等权。用解析Gaussian后验得到条件epsilon，用混合责任权重得到无条件epsilon；不训练网络。相同20000个初始噪声，用200步DDIM eta=0采样目标正类：

| w | 均值 | 标准差 | 正数比例 | 距正类中心<.5比例 |
|---:|---:|---:|---:|---:|
| 0 | −.006316 | 1.025210 | 49.750% | 47.385% |
| 1 | .997653 | .243430 | 100% | 95.920% |
| 3 | 1.255303 | .152763 | 100% | 92.930% |
| 7 | 1.504473 | .123522 | 100% | 53.560% |

真实正类均值为1、标准差.25。w>1在这个例子中进一步偏向目标一侧，却偏移并缩窄分布。它显示“分类全对”不能代替分布质量；没有证明真实图像的最佳w或视觉美观变化。

CFG改变的是采样使用的场，其系数组合有局部概率解释，但整条被修改的时间路径未必对应简单的最终密度幂次式。不要将一次score组合直接当作已精确采样某个最终分布。本章也没有用真实x_0为生成作弊。

## 31.3 ControlNet：把空间控制接到骨干

原始ControlNet论文在已有生成网络上加入可训练空间条件分支，保留原骨干，并用零初始化卷积等连接。边缘、深度、姿态等控制图需要与图像空间对齐；控制图不是普通文本prompt的同义词。

```mermaid
flowchart LR
    X[带噪状态与原条件] --> B[已有生成骨干]
    C[对齐的空间控制] --> T[可训练控制分支]
    T --> Z[零初始化连接与注入]
    Z --> B
    B --> P[生成预测]
```

本章用线性层演示**零投影机制**：冻结8→8 base，4→8控制trunk，经tanh和零初始化8→8投影后加到base输出。初始与base输出误差0，trunk梯度0，零投影梯度范数.510947；一次更新后trunk梯度.011235，base权重不变。

这不是完整ControlNet，没有卷积金字塔或真实控制图。它验证“初始连接为0也可以让连接参数先开始学习”。具体控制网络的梯度启动还依赖整个图，不能由小例子保证训练稳定或空间约束精确满足。

## 31.4 LoRA改变参数，不直接定义空间约束

LoRA用低秩更新`alpha/r × BA`适配指定矩阵，冻结原权重；它可以影响风格、对象或任务，但注入哪些层、用什么数据和目标决定效果。不能将“装了LoRA”视为已经控制某个像素位置。

随机8×8矩阵的rank2 adapter只有32个参数，原矩阵64个（均不含bias）。A随机、B=0时，输出增量为0，第一次A梯度0而B梯度范数.030842。零初始化一侧不表示两侧永远不学习；先改变B后A就可能得到梯度。项目3进一步验收真实小VLM更新，这里不复现图像LoRA训练。

加载adapter需匹配base revision、注入模块、rank与scale。多个adapter的线性组合在矩阵层可定义，但经过非线性生成网络后质量与条件遵循没有自动线性保证，应重新评测。

## 31.5 图像编辑要保留哪些东西

SDEdit的思路是把输入加到一定噪声水平，再从该状态开始反向生成，以在生成先验与输入结构之间取舍。更高起始噪声通常意味着保留较少输入信息，但具体变化取决于schedule、条件与模型；“strength=.5”不是跨pipeline通用物理噪声量。

latent img2img还要定义图像编码、缩放和起始t。局部编辑需核对mask：1代表编辑还是保留，在哪个分辨率应用，边界如何处理，是否每步约束已知区域。自动编码器和latent空间的局部修改可能影响解码后的邻域；仅有mask不构成“像素外部完全不变”的证明。

本章未运行VAE、真实图片编辑或inpainting；SDEdit概念来自论文与作者实现。验收编辑时应分别检查编辑区目标、保留区变化、边界、多样性和整体质量，保留原输入及同种子对照。

## 31.6 思考题

1. w=1究竟代表无引导还是普通条件，为什么要查公式？
2. 零控制连接怎样开始学习，为什么不等于完整ControlNet已经复现？
3. 有编辑mask，为什么不能保证区域外像素完全不变？

> 📖 **参考答案**：[Q1](../../qa/31-conditioning-control-qa.md#q1) · [Q2](../../qa/31-conditioning-control-qa.md#q2) · [Q3](../../qa/31-conditioning-control-qa.md#q3)

## 31.7 参考资料

查阅日期：2026-10-13。只讲机制，不引用图像效果或速度排名。

- [CFG论文](https://arxiv.org/pdf/2207.12598)：条件/无条件score组合；本章w约定明确另写，解析采样为自定义实验。
- [ControlNet论文v3](https://arxiv.org/html/2302.05543v3)与[作者实现](https://github.com/lllyasviel/ControlNet/blob/main/cldm/cldm.py)：空间分支与零连接，未复现完整网络。
- [LoRA论文](https://arxiv.org/abs/2106.09685)与[作者仓库](https://github.com/microsoft/LoRA)：低秩参数化，不将语言任务质量直接迁移到图片。
- [SDEdit论文](https://arxiv.org/abs/2108.01073)与[作者仓库](https://github.com/ermongroup/SDEdit)：加噪后编辑；未运行其模型。main源码为查阅时状态。

[^cfg]: [CFG](../../glossary.md#cfg)。

## 附录：代码与真实输出

<!-- CODE:exercises/06-generation/31_conditioning.py START -->
```python
"""解析1D CFG采样和随机zero-conv/LoRA梯度；不运行真实图像编辑。"""
import torch
from torch import nn
from torch.nn import functional as F


def cfg():
    torch.manual_seed(31); dtype=torch.float64; count=20000
    beta=torch.cat([torch.zeros(1,dtype=dtype),torch.linspace(.0001,.1,200,dtype=dtype)])
    bar=(1-beta).cumprod(0); initial=torch.randn(count,dtype=dtype)
    means=torch.tensor([-1.,1.],dtype=dtype); std=.25
    for strength in [0.,1.,3.,7.]:
        x=initial.clone()
        for t in range(200,0,-1):
            variance=bar[t]*std**2+1-bar[t]
            centered=x[:,None]-bar[t].sqrt()*means
            weights=(-centered.square()/(2*variance)).softmax(-1)
            eps_by_class=(1-bar[t]).sqrt()/variance*centered
            unconditional=(weights*eps_by_class).sum(-1)
            conditional=eps_by_class[:,1]
            eps=unconditional+strength*(conditional-unconditional)
            x0=(x-(1-bar[t]).sqrt()*eps)/bar[t].sqrt()
            x=bar[t-1].sqrt()*x0+(1-bar[t-1]).sqrt()*eps  # DDIM eta=0, adjacent grid
        assert torch.isfinite(x).all()
        print(f'analytic CFG w={strength:g}, condition=positive-class: mean={x.mean().item():.6f}, std={x.std().item():.6f}, positive_fraction={(x>0).float().mean().item():.6f}, within_positive_center_radius_.5={(abs(x-1)<.5).float().mean().item():.6f}')
    print('条件分布真实mean=1,std=.25；CFG采样场为已知Gaussian混合的解析式，不是训练好的图像网络。')


def adapters():
    torch.manual_seed(31); base=nn.Linear(8,8).double().requires_grad_(False)
    trunk=nn.Linear(4,8).double(); zero=nn.Linear(8,8).double()
    nn.init.zeros_(zero.weight); nn.init.zeros_(zero.bias)
    x=torch.randn(3,8,dtype=torch.float64); c=torch.randn(3,4,dtype=torch.float64); target=torch.randn_like(x)
    before=base.weight.detach().clone()
    out=base(x)+zero(trunk(c).tanh()); identity=(out-base(x)).abs().max().item()
    F.mse_loss(out,target).backward()
    first=trunk.weight.grad.norm().item(); gate=zero.weight.grad.norm().item()
    assert identity==0 and first==0 and gate>0 and base.weight.grad is None
    print(f'toy zero-projection control: base_output_error={identity}, initial_trunk_grad={first}, zero_projection_grad={gate:.6f}')
    torch.optim.SGD(list(trunk.parameters())+list(zero.parameters()),lr=.1).step()
    trunk.zero_grad(set_to_none=True); zero.zero_grad(set_to_none=True)
    F.mse_loss(base(x)+zero(trunk(c).tanh()),target).backward()
    later=trunk.weight.grad.norm().item(); assert later>0 and torch.equal(before,base.weight)
    print(f'after one projection update: trunk_grad={later:.6f}, frozen_base_unchanged=True; not complete ControlNet')
    a=nn.Parameter(torch.randn(2,8,dtype=torch.float64)*.02); b=nn.Parameter(torch.zeros(8,2,dtype=torch.float64))
    adapted=base(x)+(x@a.T)@b.T
    F.mse_loss(adapted,target).backward()
    assert a.grad.norm()==0 and b.grad.norm()>0
    print(f'LoRA B=0 initialization: A_grad_norm={a.grad.norm().item()}, B_grad_norm={b.grad.norm().item():.6f}, adapter_params={a.numel()+b.numel()} vs full_weight={base.weight.numel()}')


def main():
    torch.set_num_threads(1); cfg(); adapters()
    print('编辑强度/掩码/VAE/文本条件未复现；没有ControlNet或LoRA图像训练、真实图片美观/约束指标或推理加速数据。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/06-generation/31_conditioning.py END -->

<!-- OUTPUT:exercises/06-generation/outputs/31_conditioning.txt START -->
```text
analytic CFG w=0, condition=positive-class: mean=-0.006316, std=1.025210, positive_fraction=0.497500, within_positive_center_radius_.5=0.473850
analytic CFG w=1, condition=positive-class: mean=0.997653, std=0.243430, positive_fraction=1.000000, within_positive_center_radius_.5=0.959200
analytic CFG w=3, condition=positive-class: mean=1.255303, std=0.152763, positive_fraction=1.000000, within_positive_center_radius_.5=0.929300
analytic CFG w=7, condition=positive-class: mean=1.504473, std=0.123522, positive_fraction=1.000000, within_positive_center_radius_.5=0.535600
条件分布真实mean=1,std=.25；CFG采样场为已知Gaussian混合的解析式，不是训练好的图像网络。
toy zero-projection control: base_output_error=0.0, initial_trunk_grad=0.0, zero_projection_grad=0.510947
after one projection update: trunk_grad=0.011235, frozen_base_unchanged=True; not complete ControlNet
LoRA B=0 initialization: A_grad_norm=0.0, B_grad_norm=0.030842, adapter_params=32 vs full_weight=64
编辑强度/掩码/VAE/文本条件未复现；没有ControlNet或LoRA图像训练、真实图片美观/约束指标或推理加速数据。
```
<!-- OUTPUT:exercises/06-generation/outputs/31_conditioning.txt END -->
