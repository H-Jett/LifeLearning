# 第27章 · 生成范式总览：建模联合分布

看图回答时，图像是已知条件。生成图像时，输出本身是高维随机变量：模型要决定对象、位置、颜色与细节怎样共同出现。仅让每个像素的平均颜色正确，远不足以生成有结构的图像。

## 27.1 从文本自回归迁移什么

图像可以展开为序列，按链式法则写`p(x)=p(x1) × p(x2|x1) × ... × p(xN|x1,...,xN-1)`。这是概率恒等式；学习模型还要近似每个条件分布，并选定顺序。

PixelRNN在像素层建模顺序依赖；VQGAN+Transformer先学习离散图像codebook，再用Transformer建模code序列。后者减少序列长度，但引入编码/重构误差。ViT输出的连续patch hidden不会自动变成离散生成词表，不能把理解模型的视觉token直接当作VQ code。

teacher forcing可以并行计算多个位置的训练损失，朴素因果生成则要依赖先前采样结果。实际采样加速还有额外机制，不能从训练并行推出推理同样并行。

## 27.2 扩散改变了生成顺序

DDPM[^diffusion]训练带噪样本的去噪预测，采样从噪声开始逐步构造数据。每次网络调用可以联合读取和更新多个空间位置，生成顺序主要沿“噪声时间”，不是固定从左上像素排到右下。

```mermaid
flowchart LR
    A[AR：已有位置] --> B[采样下一位置]
    B --> C[更长的已生成前缀]
    N[扩散：整体带噪状态] --> D[读取条件及空间依赖]
    D --> E[整体更新一次]
    E --> N
```

“一轮并行更新位置”不表示位置相互独立。UNet/Transformer去噪器可以让输出位置依赖其他位置；下一轮又依赖上一轮完整状态。反之，分别按像素边缘概率采样，通常无法保留联合结构。

扩散步数和AR token数都是串行调用维度，但每次调用的shape、代价和可用cache不同。仅比较“20步对4096 token”不能得出端到端速度结论，还要计编码/解码、条件网络和采样器。也不能断言图像只能用扩散：本书讨论各自取舍，不给所有任务排一个永久优劣榜。

## 27.3 像素与latent是另一条轴

Latent diffusion[^latent]先用自动编码器将图片映射到较小latent网格，在该空间去噪，再解码成像素。生成范式和表示空间应分别描述：可以在像素或latent上做扩散，也可以在压缩的离散code上做AR。

自动编码器的空间压缩率、通道数、是否离散、重构误差是独立契约。相同latent尺寸不意味着相同信息量或画质；感知质量、文字细节和几何误差需要单独验收。LDM论文研究压缩感知空间中的扩散，本章未运行其编码器或生成模型。

## 27.4 精确小图实验：边缘正确，结构可能错误

枚举2×2二值图的全部16种状态。定义横向相邻像素相同奖励2、纵向相同奖励1，取指数并归一化，得到本书自定义联合分布；上下左右像素的边缘概率均为.5。

按前缀从精确表计算每个条件概率，连乘重构joint，最大误差`1.110e−16`。再按这套AR条件抽20000张小图，经验joint与精确概率最大差.002721。

| 指标 | 精确joint | AR采样 | 独立像素基线 |
|---|---:|---:|---:|
| 上方横向一致率 | .91119 | .91135 | .49905 |
| 下方横向一致率 | .91119 | .91510 | .49600 |
| 左方纵向一致率 | .82484 | .82065 | .49625 |
| 右方纵向一致率 | .82484 | .82430 | .49320 |

独立基线每像素的经验概率仍接近.5，却把相邻关系变成约.5。它没有学联合分布，**不是扩散模型**。此实验只验证精确概率和采样，不训练PixelRNN、DDPM或LDM，不比较真实图像质量或速度。

## 27.5 条件生成不是“加一句提示”这么简单

条件目标是`p(x|c)`，训练数据、条件编码、网络接入和采样均需定义。条件可以是类别、文本、布局、参考图或已知区域；不同条件需要不同约束与验收。

小图实验固定首像素为1，按精确joint在满足条件的状态上重新归一化：约束成功率100%，第二像素为1的精确概率.911185，采样概率.912950。这里直接从已知概率表采样，没有训练条件网络，也没有把这个方法称为真实图片编辑。

真实生成还要同时检查条件遵循、样本质量和多样性。只输出一张漂亮图不能证明覆盖分布；只降低训练损失也不能替代采样检验。后续章节将分别推导加噪/去噪目标、采样器、条件与控制，再做训练闭环。

## 27.6 思考题

1. 每个像素的边缘概率正确，为什么生成图像仍可能缺乏结构？
2. 扩散一轮更新全部位置，为什么不等于独立采样全部位置？
3. latent表示和生成范式分别决定什么？

> 📖 **参考答案**：[Q1](../../qa/27-generation-families-qa.md#q1) · [Q2](../../qa/27-generation-families-qa.md#q2) · [Q3](../../qa/27-generation-families-qa.md#q3)

## 27.7 参考资料

查阅日期：2026-10-13。只介绍原始范式，不引用质量排名或过时速度数字。

- [PixelRNN](https://arxiv.org/abs/1601.06759)：像素条件概率序列。
- [Taming Transformers论文](https://openaccess.thecvf.com/content/CVPR2021/html/Esser_Taming_Transformers_for_High-Resolution_Image_Synthesis_CVPR_2021_paper.html)与[作者仓库](https://github.com/CompVis/taming-transformers)：压缩离散表示上的Transformer；本章未运行该网络。
- [DDPM论文](https://arxiv.org/pdf/2006.11239)：加噪与学习反向过程；下章进一步推导。
- [Latent Diffusion论文](https://arxiv.org/abs/2112.10752)：压缩感知空间中的扩散，未复现其图像质量。

[^diffusion]: [Diffusion](../../glossary.md#diffusion)。
[^latent]: [Latent diffusion](../../glossary.md#latent-diffusion)。

## 附录：代码与真实输出

<!-- CODE:exercises/06-generation/27_generation_families.py START -->
```python
"""精确枚举2x2二值图：AR因子分解与独立像素基线，不训练生成网络。"""
import numpy as np


def main():
    rng=np.random.default_rng(27)
    states=((np.arange(16)[:,None]>>np.arange(4)) & 1).astype(np.int64)
    pairs=[(0,1),(2,3),(0,2),(1,3)]; weights=np.array([2.,2.,1.,1.])
    agreement=np.stack([states[:,i]==states[:,j] for i,j in pairs],1)
    energy=agreement@weights; mass=np.exp(energy-energy.max()); mass/=mass.sum()
    reconstructed=[]
    for state in states:
        prefix=np.ones(16,dtype=bool); product=1.
        for position,bit in enumerate(state):
            selected=prefix & (states[:,position]==bit)
            product*=mass[selected].sum()/mass[prefix].sum(); prefix=selected
        reconstructed.append(product)
    assert np.max(np.abs(np.array(reconstructed)-mass))<1e-15
    print(f'EXACT enumeration: states=16, AR conditional product vs joint max_error={np.max(np.abs(np.array(reconstructed)-mass)):.3e}')
    draws=20000; ar=np.zeros((draws,4),dtype=np.int64)
    for position in range(4):
        for history in range(2**position):
            bits=(history>>np.arange(position)) & 1
            rows=np.all(ar[:,:position]==bits,axis=1)
            eligible=np.all(states[:,:position]==bits,axis=1)
            p1=mass[eligible & (states[:,position]==1)].sum()/mass[eligible].sum()
            ar[rows,position]=(rng.random(rows.sum())<p1)
    histogram=np.bincount(ar@(2**np.arange(4)),minlength=16)/draws
    independent=(rng.random((draws,4))<.5).astype(np.int64)
    target_marginal=mass@states
    print(f'actual sampled AR draws={draws}, empirical_joint_max_error={np.abs(histogram-mass).max():.6f}, exact_pixel_marginals={target_marginal.tolist()}')
    print('pair order=top_horizontal,bottom_horizontal,left_vertical,right_vertical')
    exact=mass@agreement
    observed=np.array([(ar[:,i]==ar[:,j]).mean() for i,j in pairs])
    naive=np.array([(independent[:,i]==independent[:,j]).mean() for i,j in pairs])
    print(f'exact_adjacent_agreement={exact.tolist()}')
    print(f'AR_sample_agreement={observed.tolist()}')
    print(f'parallel_independent_baseline_agreement={naive.tolist()}, empirical_pixel_marginals={independent.mean(0).tolist()}')
    assert np.max(np.abs(observed-exact))<.02 and np.min(exact)>.7
    # 条件生成：固定首像素，按完整joint重新归一化采样。
    allowed=states[:,0]==1; conditional=mass*allowed; conditional/=conditional.sum()
    chosen=rng.choice(16,size=draws,p=conditional)
    assert np.all(states[chosen,0]==1)
    print(f'conditional first_pixel=1: constraint_success={(states[chosen,0]==1).mean():.2f}, exact_next_pixel_probability={conditional@states[:,1]:.6f}, sampled_next_pixel_probability={states[chosen,1].mean():.6f}')
    print('未运行PixelRNN、DDPM或LDM网络；并行独立baseline不是扩散，迭代并行去噪可以有联合依赖。')
    print('4像素精确概率实验不比较真实图像质量、网络速度、VAE重构或生成模型优劣。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/06-generation/27_generation_families.py END -->

<!-- OUTPUT:exercises/06-generation/outputs/27_generation_families.txt START -->
```text
EXACT enumeration: states=16, AR conditional product vs joint max_error=1.110e-16
actual sampled AR draws=20000, empirical_joint_max_error=0.002721, exact_pixel_marginals=[0.5, 0.5, 0.5, 0.5]
pair order=top_horizontal,bottom_horizontal,left_vertical,right_vertical
exact_adjacent_agreement=[0.9111853564806565, 0.9111853564806565, 0.8248417067960103, 0.8248417067960103]
AR_sample_agreement=[0.91135, 0.9151, 0.82065, 0.8243]
parallel_independent_baseline_agreement=[0.49905, 0.496, 0.49625, 0.4932], empirical_pixel_marginals=[0.49435, 0.5015, 0.4974, 0.4924]
conditional first_pixel=1: constraint_success=1.00, exact_next_pixel_probability=0.911185, sampled_next_pixel_probability=0.912950
未运行PixelRNN、DDPM或LDM网络；并行独立baseline不是扩散，迭代并行去噪可以有联合依赖。
4像素精确概率实验不比较真实图像质量、网络速度、VAE重构或生成模型优劣。
```
<!-- OUTPUT:exercises/06-generation/outputs/27_generation_families.txt END -->
