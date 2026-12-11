# 第21章 · 稳定性与调试

多模态的loss spike可能来自数值范围，也可能来自某张图、某种长度或错误标签。模型忽略图像则是另一类问题：loss可以非常平稳。把这两种失败都叫“训练不稳定”，会错过证据。

## 21.1 先保存能重放的最小输入

遇到异常，记录样本ID、数据版本、图像尺寸/grid、预处理配置、token数、有效监督数、各段激活范围、梯度范数、dtype、学习率和优化器步。将可疑batch缩到单样本、单卡、高精度路径重放，再逐项恢复并行与低精度；这是排查顺序建议，不是每个问题都按同样原因解释。

```mermaid
flowchart TD
    A[异常batch] --> B[输入与标签契约检查]
    B --> C[有效监督量与loss分母]
    C --> D[定位第一个非有限张量]
    D --> E[高精度与低精度对照]
    E --> F[梯度、更新与评测复核]
```

先查图像占位符与特征数量、答案mask、shift、packing边界和DP分母。有效监督数为0时直接`0/0`会得到NaN；拒绝数据、跳过更新或构造与图相连的零损失，必须按训练目标设计，分布式各rank还需保持通信一致。不能只把NaN替换为0然后继续宣称训练正常。

## 21.2 BF16与FP16有不同的误差边界

实测cast：FP16中`100000 → inf`，BF16中`100000 → 99840`；但`1.001`在BF16变成1，在FP16为1.0009765625。较大的动态范围不等于保留更多小数细节，BF16也不保证所有运算有限。

直接计算`exp([1000,1001])/sum(exp(...))`得到NaN，稳定softmax得到约`[.26894,.73106]`。这是高精度下也会发生的算法问题，单纯换BF16不能替代稳定的归一化。

真实CUDA BF16 autocast线性层输出BF16，而原FP32权重和权重梯度保持FP32。autocast按算子选择dtype，不是把所有参数与运算统一转为半精度。应记录真正的权重、激活、梯度和状态dtype。

## 21.3 GradScaler跳过了更新，要看出来

FP16训练中的loss scaling用来缓解小梯度下溢。PyTorch 2.8示例要求在裁剪前unscale；否则按放大后的梯度裁剪，等价于改变原梯度阈值。梯度累积还要在同一有效batch中保持scale一致。

本章真实GradScaler先向权重梯度注入inf：scale从128降到64，权重更新为0；下一次有限梯度，scale保持64，权重最大更新0.031909。日志中的forward loss不一定暴露梯度inf，优化器step被跳过也不应记成成功更新。学习率调度和“已训练步数”的计数需与实际更新语义一致。

## 21.4 FP8不只是更短的dtype

本章使用实际Transformer Engine 2.5.0的32→32线性层，FP32参数、固定权重，开启FP8 `DelayedScaling`、HYBRID、amax历史16，比较相同输入下普通FP32线性层的输出与权重梯度。HYBRID的前向FP8格式为E4M3，反向为E5M2；这不表示整个模型的所有张量都存成FP8。

固定版本recipe从历史amax计算后续scale，所以范围突变可能先于scale适应。真实输出如下，误差均为相对L2：

| 次序 | 输入幅值倍数 | 输出误差 | 权重梯度误差 |
|---|---:|---:|---:|
| 0 | 1 | .040250 | .054753 |
| 1 | 1 | .036710 | .053496 |
| 2 | 1000 | .996883 | .999992 |
| 3 | 1000 | .036710 | .990240 |
| 4 | 1000 | .036710 | .054390 |

第二次大幅值输入的前向已经接近初始量化误差，但反向还受历史范围影响；“输出恢复了”不等于梯度恢复了。这是此recipe、输入与单层损失的观察，未证明生产VLM必然出现相同轨迹，也不是FP8收敛或加速复现。没有优化器更新，没有测试其他scaling策略。

工程上应分别看视觉、连接器、语言部分的amax/饱和与梯度，不把一个全模型loss当作唯一信号。多模态分布变化可能改变幅值是需要测的假设。FP8格式、recipe、硬件、kernel、分布式amax归约及checkpoint状态需要一起核对；不能从“支持FP8”推出任意层都适合低精度。

## 21.5 模态捷径：loss很好看也可能失败

本章用两个标量模拟视觉信号和文字线索：标签由视觉正负决定，训练集文字线索与视觉完全相关且幅值为8倍；反事实测试覆盖文字正负与视觉正负的四种组合。它不是图片VLM，也不复现论文的网络或定理。

| 训练输入 | 训练准确率 | 四组合反事实准确率 | 最终训练loss |
|---|---:|---:|---:|
| 完全相关文字线索 | 100% | 50% | .000499 |
| 一半样本文字置零 | 100% | 50% | .012602 |
| 全部文字置零 | 100% | 100% | .019480 |

一半置零确实提高了视觉权重，但文字贡献仍可以主导，测试没有改善。全部去掉文字在这个标签只依赖视觉的玩具任务上有效，不能据此建议真实VLM删除全部文本。真正的多模态任务往往需要图文共同决定答案。

模态坍塌[^collapse]需要在任务相关测试上诊断：同一问题更换图片、遮挡关键区域、移除视觉或打乱图文配对，并确保干预后的正确答案及输入契约明确。再结合模块梯度、特征变化、文本单模态基线，判断是接口断梯度、数据捷径还是能力不足。Modality Competition论文研究的是特定late-fusion网络与数据分布，不能将其结论直接升级为所有VLM的定理。

## 21.6 思考题

1. BF16能表示100000，为什么仍不能认为数值稳定问题已解决？
2. FP8前向误差恢复，为什么仍要检查反向？
3. 半数文字置零、训练准确率100%，为什么不足以证明视觉依赖变强到足够？

> 📖 **参考答案**：[Q1](../../qa/21-stability-debugging-qa.md#q1) · [Q2](../../qa/21-stability-debugging-qa.md#q2) · [Q3](../../qa/21-stability-debugging-qa.md#q3)

## 21.7 参考资料

查阅日期：2026-10-13。

- [PyTorch 2.8 AMP示例](https://docs.pytorch.org/docs/2.8/notes/amp_examples.html)：autocast、unscale、裁剪与跳过更新。
- [Transformer Engine 2.5 quickstart](https://docs.nvidia.com/deeplearning/transformer-engine-releases/release-2.5/user-guide/examples/quickstart.html)与[v2.5 recipe源码](https://github.com/NVIDIA/TransformerEngine/blob/v2.5/transformer_engine/common/recipe/__init__.py)：FP8上下文、HYBRID与delayed scaling；本章运行已安装2.5.0构建。
- [Modality Competition论文](https://arxiv.org/pdf/2203.12221)：特定分布与late-fusion网络的分析。玩具捷径实验为本书另行设计。

[^collapse]: [模态坍塌](../../glossary.md#modality-collapse)。

## 附录：代码与真实输出

<!-- CODE:exercises/04-training-engineering/21_stability.py START -->
```python
"""数值边界、真实AMP/FP8单层计算及受控模态捷径。"""
import torch
from torch import nn
from torch.nn import functional as F


def shortcuts():
    # 两个标量代表视觉信号与文字捷径，不是真实图片/语言。
    image=torch.tensor([-1.,1.]*32)[:,None]
    target=(image[:,0]>0).float()
    x=torch.cat([image,8*image],1)
    test=torch.tensor([[-1.,-8.],[-1.,8.],[1.,-8.],[1.,8.]])
    truth=torch.tensor([0.,0.,1.,1.])
    for name,drop in [('correlated_cues',0.),('half_text_zero',.5),('text_zero',1.)]:
        model=nn.Linear(2,1,bias=False); nn.init.zeros_(model.weight)
        optimizer=torch.optim.Adam(model.parameters(),lr=.05)
        train=x.clone()
        if drop: train[:int(len(train)*drop),1]=0
        for _ in range(200):
            optimizer.zero_grad(); loss=F.binary_cross_entropy_with_logits(model(train)[:,0],target)
            loss.backward(); optimizer.step()
        accuracy=((model(test)[:,0]>0)==truth.bool()).float().mean().item()
        training=((model(train)[:,0]>0)==target.bool()).float().mean().item()
        weights=model.weight.detach()[0].tolist()
        print(f'toy shortcut {name}: train_accuracy={training:.2f}, balanced_counterfactual_accuracy={accuracy:.2f}, weights(image,text)={weights}, final_train_loss={loss.item():.6f}')


def amp():
    device='cuda'; torch.manual_seed(21)
    model=nn.Linear(8,4).to(device); x=torch.randn(16,8,device=device)
    with torch.autocast('cuda',dtype=torch.bfloat16): output=model(x); loss=output.float().square().mean()
    loss.backward()
    assert output.dtype==torch.bfloat16 and model.weight.grad.dtype==torch.float32
    print(f'actual BF16 autocast: output={output.dtype}, weight={model.weight.dtype}, gradient={model.weight.grad.dtype}, finite={bool(torch.isfinite(loss))}')
    optimizer=torch.optim.SGD(model.parameters(),lr=.1)
    scaler=torch.amp.GradScaler('cuda',init_scale=128.,growth_interval=100)
    for inject in [True,False]:
        optimizer.zero_grad(set_to_none=True)
        before=model.weight.detach().clone(); scale=scaler.get_scale()
        with torch.autocast('cuda',dtype=torch.float16): loss=model(x).float().square().mean()
        scaler.scale(loss).backward()
        if inject: model.weight.grad[0,0]=float('inf')
        scaler.unscale_(optimizer)
        if not inject: nn.utils.clip_grad_norm_(model.parameters(),1.)
        scaler.step(optimizer); scaler.update()
        change=(model.weight-before).abs().max().item()
        assert (change==0) if inject else (change>0)
        print(f'actual FP16 GradScaler: injected_inf={inject}, scale={scale}->{scaler.get_scale()}, weight_max_update={change:.6f}')


def fp8():
    try:
        import transformer_engine
        import transformer_engine.pytorch as te
        from transformer_engine.common.recipe import DelayedScaling,Format
    except ImportError:
        print('FP8 SKIP: Transformer Engine unavailable'); return
    torch.manual_seed(21)
    model=te.Linear(32,32,params_dtype=torch.float32).cuda()
    reference=nn.Linear(32,32).cuda()
    with torch.no_grad(): reference.weight.copy_(model.weight); reference.bias.copy_(model.bias)
    base=torch.randn(32,32,device='cuda')
    recipe=DelayedScaling(fp8_format=Format.HYBRID,amax_history_len=16,amax_compute_algo='max')
    print(f'actual Transformer Engine={transformer_engine.__version__}, FP8 DelayedScaling HYBRID, amax_history_len=16; fixed weights, no optimizer')
    # 两次正常幅值建立amax历史，再注入幅值突变。
    for i,factor in enumerate([1.,1.,1000.,1000.,1000.]):
        model.zero_grad(set_to_none=True); reference.zero_grad(set_to_none=True)
        x=(base*factor).detach().requires_grad_(); r=x.detach().clone().requires_grad_()
        with te.fp8_autocast(enabled=True,fp8_recipe=recipe): y=model(x)
        ref=reference(r); y.square().mean().backward(); ref.square().mean().backward()
        relative=(y-ref).norm()/ref.norm()
        gradient=(model.weight.grad-reference.weight.grad).norm()/reference.weight.grad.norm()
        assert torch.isfinite(relative) and torch.isfinite(gradient)
        print(f'  pass={i}, input_factor={factor:g}, output_relative_L2={relative.item():.6f}, weight_gradient_relative_L2={gradient.item():.6f}')


def main():
    torch.set_num_threads(1)
    print(f'torch={torch.__version__}, GPU={torch.cuda.get_device_name()}')
    for dtype in [torch.float16,torch.bfloat16]:
        values=torch.tensor([1.+.001,100000.],dtype=dtype)
        print(f'cast {dtype}: 1.001->{values[0].item()}, 100000->{values[1].item()}')
    scores=torch.tensor([1000.,1001.])
    naive=scores.exp()/scores.exp().sum(); stable=scores.softmax(0)
    assert not torch.isfinite(naive).all() and torch.isfinite(stable).all()
    print(f'naive_exp_softmax={naive.tolist()}, stable_softmax={stable.tolist()}')
    empty_sum=torch.tensor(0.); empty_count=torch.tensor(0.)
    assert torch.isnan(empty_sum/empty_count)
    print('zero_effective_targets: naive 0/0=nan; 必须先定义拒绝/跳过/图连接零损失与分布式一致策略')
    shortcuts(); amp(); fp8()
    print('数值与toy捷径是机制实验；未运行完整VLM收敛、生产质量评测或低精度性能压测。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/04-training-engineering/21_stability.py END -->

<!-- OUTPUT:exercises/04-training-engineering/outputs/21_stability.txt START -->
```text
torch=2.8.0a0+5228986c39.nv25.05, GPU=NVIDIA GeForce RTX 5090
cast torch.float16: 1.001->1.0009765625, 100000->inf
cast torch.bfloat16: 1.001->1.0, 100000->99840.0
naive_exp_softmax=[nan, nan], stable_softmax=[0.2689414322376251, 0.7310585975646973]
zero_effective_targets: naive 0/0=nan; 必须先定义拒绝/跳过/图连接零损失与分布式一致策略
toy shortcut correlated_cues: train_accuracy=1.00, balanced_counterfactual_accuracy=0.50, weights(image,text)=[0.845330536365509, 0.845330536365509], final_train_loss=0.000499
toy shortcut half_text_zero: train_accuracy=1.00, balanced_counterfactual_accuracy=0.50, weights(image,text)=[3.6775193214416504, 0.7658246159553528], final_train_loss=0.012602
toy shortcut text_zero: train_accuracy=1.00, balanced_counterfactual_accuracy=1.00, weights(image,text)=[3.935708999633789, 0.0], final_train_loss=0.019480
actual BF16 autocast: output=torch.bfloat16, weight=torch.float32, gradient=torch.float32, finite=True
actual FP16 GradScaler: injected_inf=True, scale=128.0->64.0, weight_max_update=0.000000
actual FP16 GradScaler: injected_inf=False, scale=64.0->64.0, weight_max_update=0.031909
actual Transformer Engine=2.5.0+f05f12c9, FP8 DelayedScaling HYBRID, amax_history_len=16; fixed weights, no optimizer
  pass=0, input_factor=1, output_relative_L2=0.040250, weight_gradient_relative_L2=0.054753
  pass=1, input_factor=1, output_relative_L2=0.036710, weight_gradient_relative_L2=0.053496
  pass=2, input_factor=1000, output_relative_L2=0.996883, weight_gradient_relative_L2=0.999992
  pass=3, input_factor=1000, output_relative_L2=0.036710, weight_gradient_relative_L2=0.990240
  pass=4, input_factor=1000, output_relative_L2=0.036710, weight_gradient_relative_L2=0.054390
数值与toy捷径是机制实验；未运行完整VLM收敛、生产质量评测或低精度性能压测。
```
<!-- OUTPUT:exercises/04-training-engineering/outputs/21_stability.txt END -->
