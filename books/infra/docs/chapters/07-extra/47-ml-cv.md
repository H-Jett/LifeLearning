# 第 47 章 ML与CV速览：从模型结构到工程成本

> 目标：读懂常见结构的张量流，手推一个完整MLP梯度，并区分参数量、运算量与实际速度。

## 47.1 工程师先问哪些问题

面对新模型，先写输入/输出shape、依赖关系、有效目标和精度约束，再讨论融合或分片。
本章把MLP[^mlp]、分组卷积[^grouped-conv]和patch embedding[^patch-embedding]放在同一个张量流视角下。

[^mlp]: [MLP](../../glossary.md#mlp-basic)
[^grouped-conv]: [分组卷积](../../glossary.md#grouped-convolution)
[^patch-embedding]: [Patch embedding](../../glossary.md#patch-embedding)

本章CPU float64随机小张量实验验证数学与形状；没有训练完整视觉模型，也不评估任务质量。

| 结构 | 信息如何流动 | 工程关注点 |
|---|---|---|
| RNN | 前一时刻hidden参与下一时刻 | 时间依赖、状态保存、序列长度 |
| Transformer | attention混合token，MLP处理通道 | mask、位置、投影与attention的不同成本 |
| CNN | 局部窗口与共享filter | stride/padding/groups、特征图大小 |
| ResNet | 分支输出与shortcut相加 | 分支shape、加法与梯度的两条路径 |
| ViT | patch投影成token后进入encoder | 分辨率/patch大小、token数与位置编码 |
| U-Net | 降采样与升采样路径间连接特征 | 空间对齐、拼接通道、保存高分辨率特征 |

这些结构不是互斥的分类，实际模型可以组合它们。

## 47.2 RNN与attention：依赖关系决定能否并行

基本tanh RNN可写成 `h[t]=tanh(x[t]W_x+h[t-1]W_h+b)`；PyTorch接口另有权重转置约定和两个bias。[1]
序列时刻存在递归依赖。反向沿展开的时间图传播，不是每个时刻独立训练。
LSTM/GRU增加门控，不在本实验中实现，也不能仅凭“有门”保证任意长序列稳定。

scaled dot-product attention计算 `softmax(QKᵀ/sqrt(d_k)+mask)V`。[2]
训练时已知整个输入序列，可以在遵守mask的同时并行处理位置；
自回归生成仍然依赖先前生成结果，不能由此推导decode所有步都可一次并行。

长度S、通道D下，dense attention核心约有S²D级运算，线性投影约SD²级，
所以“Transformer全部都是S²”漏掉了投影与MLP。[2]
FlashAttention改变中间张量的存取，不把完整dense attention的数学关系改成线性复杂度；详见第17章。

## 47.3 手推MLP：loss的分母也属于算法

本例batch5、输入3、hidden7、输出2，用tanh避免ReLU零点导数约定干扰：

```text
Z = X W1 + b1
H = tanh(Z)
Y = H W2 + b2
L = sum((Y-T)^2) / (B*O)
dY = 2*(Y-T)/(B*O)
dW2 = Hᵀ dY; db2 = sum_batch(dY)
dZ = (dY W2ᵀ) * (1-H²)
dW1 = Xᵀ dZ; db1 = sum_batch(dZ); dX = dZ W1ᵀ
```

这是本章直接链式法则推导；逐项与本机autograd及一次SGD更新对照。
忘记输出维O的分母，会让所有梯度一起放大，shape仍然全部正确。
优化训练算子必须同时验证输入梯度、参数梯度和bias归约，第44章就是这一原则的GPU应用。

## 47.4 CNN：共享参数不等于少做运算

PyTorch Conv2d实际采用cross-correlation，不在每个窗口翻转filter。[3]
对单个空间维，输出为 `floor((L+2p-d*(k-1)-1)/s+1)`。
group数G需要整除输入/输出通道；权重参数数目为 `Cout*(Cin/G)*Kh*Kw`，bias另计。[3]

本章把每个乘加计作1 MAC、2 FLOPs；这是明确的计数约定，忽略bias/边界实现与其他算子。
direct dense MAC计数为 `B*Hout*Wout*Cout*(Cin/G)*Kh*Kw`，不是测出的硬件指令数。

| B=2, Cin=Cout=8, H=W=16, k=3, p=1 | 参数（无bias） | direct MAC |
|---|---:|---:|
| groups=1 | 576 | 294,912 |
| groups=8 | 72 | 36,864 |

两者都实跑并与unfold+einsum对照。运算量下降8倍不证明wall time也下降8倍：
访存、launch、算法选择与设备利用率都可能限制速度，本章没有计时。

## 47.5 ResNet与U-Net：两种skip不要混用

残差形式 `y=x+F(x)` 使梯度包括identity与分支Jacobian两项；
shortcut需要shape可相加，改变通道/分辨率时可用投影。[4]
实验线性分支验证两项确实相加；这不证明任意深度训练都不会梯度消失。
原始ResNet还包含卷积、归一化和激活，实验不是完整ResNet复现。

原始U-Net通过contracting path提取上下文，expanding path恢复定位，
将编码路径特征与解码路径特征**拼接**；其原始valid convolution还有裁剪对齐。[5]
拼接增大通道，相加要求对应shape，两者有不同成本。不要默认每种U-Net实现都沿用原论文裁剪策略。

```mermaid
flowchart LR
    X["高分辨率特征"] --> E["降采样/编码"] --> B["低分辨率处理"] --> U["升采样/解码"]
    X --> A["空间对齐"] --> C["沿通道拼接"]
    U --> C --> O["逐位置预测"]
```

图是教学流程，不是本章实际跑过的分割网络。

## 47.6 ViT：patch投影本质是线性映射

可整除图像H×W、patch边长P，token数为 `N=(H/P)*(W/P)`；
每个patch由CP²维映射到D维。[6]
本例image=[2,3,16,16]、P=4、D=12，实测输出[2,16,12]，
与无bias Conv2d(kernel=stride=4)完全对应的flatten+linear计算一致。
这不是完整ViT；没有CLS、位置embedding和encoder。原始ViT分类结构另加CLS，因此序列长N+1。[6]

固定P而将两个空间维都翻倍，N变4倍，dense attention的N²项变16倍。
这是形状推导，不是运行时倍率；改变P或使用局部attention会改变前提。

## 47.7 思考题

1. 本例MSE手推梯度漏掉O，会出现什么症状？
2. groups=8计算量小8倍，为何不能宣称卷积快8倍？
3. residual相加、U-Net拼接、ViT patch投影各需要什么shape约束？

> 📖 **参考答案**：[Q1](../../qa/47-ml-cv-qa.md#q1) · [Q2](../../qa/47-ml-cv-qa.md#q2) · [Q3](../../qa/47-ml-cv-qa.md#q3)

## 47.8 一手资料

查阅日期：2026-10-12。形状/梯度另与本机代码交叉验证；架构设计限于所引用原论文，不代表所有变体。

1. [PyTorch2.8 RNN](https://docs.pytorch.org/docs/2.8/generated/torch.nn.RNN.html)。
2. [Attention Is All You Need §3–4](https://arxiv.org/html/1706.03762v7)：attention与分层复杂度。
3. [PyTorch2.8 Conv2d](https://docs.pytorch.org/docs/2.8/generated/torch.nn.Conv2d.html)：输出、groups与权重。
4. [ResNet原论文](https://arxiv.org/html/1512.03385v1)：残差结构。
5. [U-Net原论文](https://arxiv.org/pdf/1505.04597)：降/升采样与skip拼接。
6. [ViT原论文 §3.1](https://arxiv.org/html/2010.11929v2)：patch投影、位置与CLS。

## 47.9 附录：代码与真实输出

本书目录运行 `python scripts/run_exercises.py 47`，只需CPU PyTorch。

<!-- CODE:exercises/07-extra/47_ml_cv.py START -->
```python
"""CPU float64手推梯度、卷积计数与patch形状；不测模型质量或GPU吞吐。"""
import torch
import torch.nn.functional as F


def main():
    torch.set_num_threads(1); torch.manual_seed(47)
    dtype=torch.float64
    x=torch.randn(5,3,dtype=dtype,requires_grad=True)
    w1=torch.randn(3,7,dtype=dtype,requires_grad=True)
    b1=torch.randn(7,dtype=dtype,requires_grad=True)
    w2=torch.randn(7,2,dtype=dtype,requires_grad=True)
    b2=torch.randn(2,dtype=dtype,requires_grad=True)
    target=torch.randn(5,2,dtype=dtype)
    z=x@w1+b1; h=torch.tanh(z); y=h@w2+b2
    loss=(y-target).square().mean(); loss.backward()
    with torch.no_grad():
        dy=2*(y-target)/y.numel(); dz=(dy@w2.T)*(1-h.square())
        manual=[dz@w1.T,x.T@dz,dz.sum(0),h.T@dy,dy.sum(0)]
        tensors=[x,w1,b1,w2,b2]
        errors=[(a-t.grad).abs().max().item() for a,t in zip(manual,tensors)]
        for a,t in zip(manual,tensors): torch.testing.assert_close(a,t.grad,rtol=1e-12,atol=1e-12)
        # 更新后的函数值也一致，避免只查某个梯度。
        manual_params=[t-0.01*a for t,a in zip(tensors[1:],manual[1:])]
        auto_params=[t-0.01*t.grad for t in tensors[1:]]
        for a,b in zip(manual_params,auto_params): torch.testing.assert_close(a,b)
    print(f'MLP loss={loss.item():.8f}; manual dx/dW1/db1/dW2/db2 max_error={max(errors):.3e}; SGD matches')
    image=torch.randn(2,8,16,16,dtype=dtype)
    for groups in (1,8):
        conv=torch.nn.Conv2d(8,8,3,padding=1,groups=groups,bias=False,dtype=dtype)
        out=conv(image)
        params=8*(8//groups)*3*3
        macs=out.numel()*(8//groups)*3*3
        assert conv.weight.numel()==params and out.shape==(2,8,16,16)
        # 直接unfold/einsum，独立核对groups的通道约束。
        patches=F.unfold(image,kernel_size=3,padding=1).reshape(2,groups,8//groups*9,256)
        weights=conv.weight.reshape(groups,8//groups,8//groups*9)
        explicit=torch.einsum('gok,bgkl->bgol',weights,patches).reshape_as(out)
        torch.testing.assert_close(explicit,out,rtol=1e-12,atol=1e-12)
        print(f'Conv groups={groups}: output={list(out.shape)}, parameters={params}, direct_MACs={macs}, convention_2xMAC_FLOPs={2*macs}')
    pixels=torch.randn(2,3,16,16,dtype=dtype)
    projection=torch.nn.Conv2d(3,12,4,stride=4,bias=False,dtype=dtype)
    tokens=projection(pixels).flatten(2).transpose(1,2)
    flattened=F.unfold(pixels,4,stride=4).transpose(1,2)
    independent=flattened@projection.weight.reshape(12,-1).T
    torch.testing.assert_close(tokens,independent,rtol=1e-12,atol=1e-12)
    assert tokens.shape==(2,16,12)
    print(f'ViT patch projection: image=[2,3,16,16], patch=4, tokens={list(tokens.shape)}; flatten+linear matches; no CLS token')
    residual_x=torch.randn(2,4,dtype=dtype,requires_grad=True)
    branch=torch.randn(4,4,dtype=dtype)
    output=residual_x+residual_x@branch
    output.sum().backward()
    expected=torch.ones_like(residual_x)+torch.ones_like(residual_x)@branch.T
    torch.testing.assert_close(residual_x.grad,expected,rtol=1e-12,atol=1e-12)
    print('Residual gradient: identity + branch Jacobian verified; not a complete ResNet or guaranteed stable deep network')
    print('全部为随机小张量CPU功能实验；未训练RNN/Transformer/ResNet/ViT/U-Net，未评估识别质量或运行时。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/07-extra/47_ml_cv.py END -->

<!-- OUTPUT:exercises/07-extra/outputs/47_ml_cv.txt START -->
```text
MLP loss=2.14008172; manual dx/dW1/db1/dW2/db2 max_error=1.110e-16; SGD matches
Conv groups=1: output=[2, 8, 16, 16], parameters=576, direct_MACs=294912, convention_2xMAC_FLOPs=589824
Conv groups=8: output=[2, 8, 16, 16], parameters=72, direct_MACs=36864, convention_2xMAC_FLOPs=73728
ViT patch projection: image=[2,3,16,16], patch=4, tokens=[2, 16, 12]; flatten+linear matches; no CLS token
Residual gradient: identity + branch Jacobian verified; not a complete ResNet or guaranteed stable deep network
全部为随机小张量CPU功能实验；未训练RNN/Transformer/ResNet/ViT/U-Net，未评估识别质量或运行时。
```
<!-- OUTPUT:exercises/07-extra/outputs/47_ml_cv.txt END -->
