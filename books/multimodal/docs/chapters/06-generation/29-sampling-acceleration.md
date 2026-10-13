# 第29章 · 采样加速：少调用网络还要保留分布

减少采样步数可以减少串行网络工作，但步长变大也会改变误差。要同时记录采样器、时间网格、预测类型、网络调用预算与质量，不能只把循环次数从1000改成20然后宣布等价加速。

## 29.1 三个可以改变的层面

| 层面 | 例子 | 改变什么 |
|---|---|---|
| 采样更新与时间网格 | DDIM、ODE求解 | 用现有预测器怎样走生成轨迹 |
| 训练路径与预测目标 | Flow Matching[^fm] | 学什么场，按什么概率路径训练 |
| 学习少步映射 | 蒸馏、Consistency Models | 重新训练适合少步生成的模型 |

Flow Matching不是将epsilon改名为velocity；蒸馏也不是给普通DDPM checkpoint任意设置steps=1。具体模型训练过的时间/条件/预测接口必须匹配采样器。

## 29.2 DDIM跳步要使用累计噪声

沿用第28章`alpha_bar_t`记号，令s<t且可以不相邻，从当前epsilon预测构造x_0预测，再更新：

```text
x0_hat = (x_t - sqrt(1-alpha_bar_t)*epsilon_hat) / sqrt(alpha_bar_t)
sigma_ts^2 = eta^2 * (1-alpha_bar_s)/(1-alpha_bar_t) * (1-alpha_bar_t/alpha_bar_s)
x_s = sqrt(alpha_bar_s)*x0_hat
      + sqrt(1-alpha_bar_s-sigma_ts^2)*epsilon_hat + sigma_ts*z
```

本章eta取0或1，最终s=0时不加噪声。eta=0在给定初始噪声、模型与配置后是确定性更新，仍可以由不同初始噪声产生不同样本。对**相邻时间**、eta=1和一致方差/预测配置，上式对应相应DDPM更新；跨多个时间则改变了采样网格，不能沿用原单步beta当跳步系数。

DDIM论文给出共享去噪目标的生成过程与跳步方案，Diffusers独立源码也显式处理eta和累计量。本章手写更新，没有运行其scheduler默认配置或论文图像实验。

## 29.3 即使预测器精确，大步长也可能有误差

为了将网络学习误差与采样误差分开，本例目标为二维零均值Gaussian，标准差`[.5,2]`。前向带噪方差为`v_t=alpha_bar_t*sigma²+1-alpha_bar_t`，从联合Gaussian可推得：

`E[epsilon|x_t] = sqrt(1-alpha_bar_t)/v_t × x_t`。

这里知道的是**目标分布**，不读取当前样本的真实x_0；这与第28章的真实epsilon代入不同。使用该解析条件均值，可避免把网络训练不足当成采样器缺陷。终端累计信号约.00004036，仍有小先验近似偏差。

40000个相同初始噪声，CPU float64，按指定网格调用解析场，结果为最大相对标准差误差：

| NFE[^nfe] | DDIM eta=0 | DDIM eta=1 |
|---:|---:|---:|
| 1000 | .004174 | .009015 |
| 100 | .026456 | .059123 |
| 20 | .137459 | .226085 |
| 5 | .548971 | .577521 |
| 1 | .996817 | .996817 |

少步结果明显欠分散，甚至接近条件均值而非目标的随机样本。表中是这个Gaussian与时间网格的观察，不代表所有eta选择的质量排序。标准差只是受限诊断，有限采样和先验偏差也存在；没有测真实网络耗时。

## 29.4 Flow Matching学习概率路径的速度

以本例约定，t=0为噪声、t=1为数据。独立抽噪声z与目标x，定义路径`x_t=(1-t)z+t*x`，条件速度为`x-z`；训练可以直接回归该速度，不必在每次训练中积分完整ODE。实际网络学习的是给定x_t/t的条件平均速度场。

本例独立Gaussian端点的路径方差`v_t=(1-t)²+t²*sigma²`。由Gaussian协方差得到解析平均速度：

`u_t(x_t) = (t*sigma²-(1-t))/v_t × x_t`。

采样从标准Gaussian出发，以Euler更新`x ← x+dt*u_t(x)`。这套时间方向与上节离散扩散相反，代码明确区分。

| Euler NFE | 最大相对标准差误差 |
|---:|---:|
| 1000 | .004081 |
| 100 | .017275 |
| 20 | .073923 |
| 5 | .263462 |
| 1 | 1.000000 |

一步Euler在t=0使用`u=-x`，直接把全部样本送到0，所以方差完全塌缩。流场没有学习误差，数值离散仍然有误差。它与上节采用不同路径，表不能用来给真实图像Flow Matching与DDIM排名；本章也没有训练FM网络。

## 29.5 少步蒸馏需要新的训练证据

蒸馏可以用教师的多个更新训练学生学习较大的生成步或端点映射；学生目标、噪声区间、条件/引导和边界需明确定义。Consistency Models论文提出让同一生成轨迹上的状态映射到一致的低噪端点，可以从教师蒸馏，也可以独立训练。不能将所有consistency训练都说成必需教师。

```mermaid
flowchart LR
    T[教师轨迹或定义的训练路径] --> P[配对状态与训练目标]
    P --> S[学生少步映射]
    S --> E[相同条件/预算下采样评测]
```

少步输出要重新检查模式覆盖、细节、条件遵循和失败类型。没有执行蒸馏训练，只把循环缩短不能构成蒸馏复现。本章未运行任何蒸馏或consistency模型。

## 29.6 报告NFE、耗时与质量

本章NFE表示每个样本沿采样路径的解析场评估次数，不含CFG或额外网络。真实任务要注明一次调用是否包含多路条件batch、高阶求解器是否多次调用、是否有文本编码、VAE和其他控制网络。相同NFE未必有相同计算量。

加速评测先固定checkpoint、分辨率、条件与质量协议，再比较时间网格和调用量；计时包含哪些环节要写清。缓存、编译与批大小也会改变延迟，本章没有将“调用更少”直接写成实测加速比。

## 29.7 思考题

1. 跳步时为什么不能直接复用原来相邻步的beta？
2. 解析预测器没有学习误差，为何少步采样仍欠分散？
3. 一个checkpoint支持很多采样步数，是否意味着它已经做过少步蒸馏？

> 📖 **参考答案**：[Q1](../../qa/29-sampling-acceleration-qa.md#q1) · [Q2](../../qa/29-sampling-acceleration-qa.md#q2) · [Q3](../../qa/29-sampling-acceleration-qa.md#q3)

## 29.8 参考资料

查阅日期：2026-10-13。不引用图像质量排名与速度数字。

- [DDIM论文v4](https://arxiv.org/html/2010.02502v4)与[Diffusers v0.35.1 DDIM源码](https://github.com/huggingface/diffusers/blob/v0.35.1/src/diffusers/schedulers/scheduling_ddim.py)：更新与跳步系数，未运行官方网络。
- [Flow Matching论文v2](https://arxiv.org/html/2210.02747v2)：概率路径与速度回归；Gaussian例子的场和Euler结果由本书推导并运行。
- [Consistency Models论文](https://arxiv.org/abs/2303.01469)：蒸馏与独立训练路径，未复现其训练或性能。

[^fm]: [Flow Matching](../../glossary.md#flow-matching)。
[^nfe]: [NFE](../../glossary.md#nfe)。

## 附录：代码与真实输出

<!-- CODE:exercises/06-generation/29_samplers.py START -->
```python
"""解析Gaussian denoiser/velocity比较步长误差；没有学出的图像网络或速度结论。"""
import torch


def main():
    torch.set_num_threads(1); torch.manual_seed(29)
    dtype=torch.float64; count=40000
    standard=torch.randn(count,2,dtype=dtype); sigma=torch.tensor([.5,2.],dtype=dtype)
    beta=torch.cat([torch.zeros(1,dtype=dtype),torch.linspace(.0001,.02,1000,dtype=dtype)])
    bar=(1-beta).cumprod(0)
    print(f'CPU float64 analytic Gaussian, samples={count}, target_std={sigma.tolist()}, alpha_bar_T={bar[-1].item():.8f}; same initial noise for all runs')
    for eta in [0.,1.]:
        for nfe in [1000,100,20,5,1]:
            times=torch.linspace(1000,1,nfe).round().long().tolist()
            assert len(set(times))==nfe
            x=standard.clone(); generator=torch.Generator().manual_seed(290)
            for index,t in enumerate(times):
                s=times[index+1] if index+1<len(times) else 0
                variance=bar[t]*sigma.square()+1-bar[t]
                # E[epsilon|x_t]，是已知目标分布的解析条件均值，不读取某个真实x0。
                epsilon=(1-bar[t]).sqrt()/variance*x
                x0=(x-(1-bar[t]).sqrt()*epsilon)/bar[t].sqrt()
                stochastic_variance=eta**2*(1-bar[s])/(1-bar[t])*(1-bar[t]/bar[s])
                direction=(1-bar[s]-stochastic_variance).clamp_min(0).sqrt()*epsilon
                noise=torch.randn(x.shape,dtype=dtype,generator=generator) if s>0 and eta>0 else torch.zeros_like(x)
                x=bar[s].sqrt()*x0+direction+stochastic_variance.clamp_min(0).sqrt()*noise
            std=x.std(0); rel=((std-sigma).abs()/sigma).max().item()
            print(f'DDIM analytic eta={eta:g}, NFE={nfe}: empirical_std={std.tolist()}, max_relative_std_error={rel:.6f}')
    # Flow Matching：独立Gaussian端点的线性插值，解析E[x1-x0|x_t]。
    # 这里t=0噪声、t=1数据，和上方离散扩散时间方向相反。
    for nfe in [1000,100,20,5,1]:
        x=standard.clone(); dt=1/nfe
        for step in range(nfe):
            t=step/nfe; var=(1-t)**2+t*t*sigma.square()
            velocity=(t*sigma.square()-(1-t))/var*x
            x=x+dt*velocity
        std=x.std(0); rel=((std-sigma).abs()/sigma).max().item()
        print(f'Flow analytic independent-endpoint path + Euler NFE={nfe}: empirical_std={std.tolist()}, max_relative_std_error={rel:.6f}')
        assert torch.isfinite(x).all()
    print('NFE按每次解析场调用计，不含CFG双条件/额外网络；未训练Flow Matching/蒸馏/Consistency网络，未测真实图像质量或计算时延。')
    print('一维边缘std只是受限诊断；终端先验有小近似偏差，有限样本也有统计误差，不能当精确密度复现。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/06-generation/29_samplers.py END -->

<!-- OUTPUT:exercises/06-generation/outputs/29_samplers.txt START -->
```text
CPU float64 analytic Gaussian, samples=40000, target_std=[0.5, 2.0], alpha_bar_T=0.00004036; same initial noise for all runs
DDIM analytic eta=0, NFE=1000: empirical_std=[0.4994437974579923, 1.9916516117938046], max_relative_std_error=0.004174
DDIM analytic eta=0, NFE=100: empirical_std=[0.486772038642707, 1.9646204810344863], max_relative_std_error=0.026456
DDIM analytic eta=0, NFE=20: empirical_std=[0.43127072247649406, 1.8430412470671313], max_relative_std_error=0.137459
DDIM analytic eta=0, NFE=5: empirical_std=[0.22551432578010255, 1.360026588267014], max_relative_std_error=0.548971
DDIM analytic eta=0, NFE=1: empirical_std=[0.0015912746520768254, 0.025342022929604212], max_relative_std_error=0.996817
DDIM analytic eta=1, NFE=1000: empirical_std=[0.4954925387210411, 1.9883374935804756], max_relative_std_error=0.009015
DDIM analytic eta=1, NFE=100: empirical_std=[0.4704384346510262, 1.9475267573222677], max_relative_std_error=0.059123
DDIM analytic eta=1, NFE=20: empirical_std=[0.3869577127627468, 1.719167122822869], max_relative_std_error=0.226085
DDIM analytic eta=1, NFE=5: empirical_std=[0.21123969726558017, 1.1565448503966407], max_relative_std_error=0.577521
DDIM analytic eta=1, NFE=1: empirical_std=[0.0015912746520768254, 0.025342022929604212], max_relative_std_error=0.996817
Flow analytic independent-endpoint path + Euler NFE=1000: empirical_std=[0.5002096432725636, 1.9918376082686482], max_relative_std_error=0.004081
Flow analytic independent-endpoint path + Euler NFE=100: empirical_std=[0.4935828599886481, 1.965449720021636], max_relative_std_error=0.017275
Flow analytic independent-endpoint path + Euler NFE=20: empirical_std=[0.46513085005185595, 1.8521536566907295], max_relative_std_error=0.073923
Flow analytic independent-endpoint path + Euler NFE=5: empirical_std=[0.3699333249747223, 1.4730765772842187], max_relative_std_error=0.263462
Flow analytic independent-endpoint path + Euler NFE=1: empirical_std=[0.0, 0.0], max_relative_std_error=1.000000
NFE按每次解析场调用计，不含CFG双条件/额外网络；未训练Flow Matching/蒸馏/Consistency网络，未测真实图像质量或计算时延。
一维边缘std只是受限诊断；终端先验有小近似偏差，有限样本也有统计误差，不能当精确密度复现。
```
<!-- OUTPUT:exercises/06-generation/outputs/29_samplers.txt END -->
