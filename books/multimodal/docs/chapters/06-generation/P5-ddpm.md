# 实战项目5 · 从零实现扩散：8×8图案的训练与采样

## 能力目标与前置

前置：[第28章](28-ddpm-basics.md)，第29–33章帮助你区分采样、条件和架构。本项目手写schedule、加噪、反向更新与训练循环，评分器提供小MLP和自包含合成图片。

数据有四种8×8灰度图案：纵向分区、横向分区、棋盘、边框；每种16张，加少量像素噪声。这是**受控分布学习**，不是自然图片或文字生成模型。没有下载模型/数据，也不把记住四类图案当开放域泛化。

源码：[骨架](https://github.com/H-Jett/LifeLearning/blob/main/books/multimodal/projects/P5-ddpm/ddpm.py)、[评分器](https://github.com/H-Jett/LifeLearning/blob/main/books/multimodal/projects/P5-ddpm/check.py)与[绘图脚本](https://github.com/H-Jett/LifeLearning/blob/main/books/multimodal/projects/P5-ddpm/plot_samples.py)。参考实现不入库。

## 任务分解

| Step | 交付物 | 难度/预计耗时 | 核对 |
|---|---|---|---|
| 1 | schedule | 入门/20–30分钟 | 下标0身份、alpha与累计量，dtype与合法范围 |
| 2 | q_sample | 中等/30–45分钟 | 每样本t的广播、噪声系数与梯度 |
| 3 | ddpm_step | 中等/45–60分钟 | epsilon均值、posterior_small方差与最终步 |
| 4 | train | 中等/60–90分钟 | 随机抽样顺序、mean MSE、Adam更新可复现 |
| 5 | 生成与检验 | 中等/30–60分钟 | 从新噪声开始，模式覆盖、未剪裁误差与可视化 |

耗时为作者估计。模型接受`model(x_t,t)`，输出同shape噪声；两层hidden256的MLP处理64像素与8维时间sin/cos。基础题固定T=100、beta=.0001到.12、FP32、batch128、Adam lr=.001、4000步。schedule解析测试使用FP64，训练单独转到实际device/dtype。

训练每步随机操作顺序写在docstring中，用于与独立一步Adam严格对照。这是教学可复现约定，生产训练可以选择其他优化器、数据配比和schedule，但要另记录验证证据。

## 验收标准

五项各20分，全过才退出0：

- schedule与NumPy独立等距序列及累计乘积一致，下标0为beta=0、alpha=alpha_bar=1，非法参数拒绝。
- B=2不同t的闭式加噪与逐样本解析式一致，输入梯度为对应累计信号系数。
- t=1/15/100反向结果与已知x_0的独立后验系数对齐，最后一步不受传入noise影响。
- 固定随机状态的一次训练，对齐评分器独立构造带噪样本、mean MSE与Adam后的参数；rtol1e−5/atol1e−6。
- 实际4000步训练和256张新噪声采样全部有限；超过70%的样本对最近原型MSE<.2，四种最近模式各至少12张。误差基于**未剪裁样本**。

最后一项验收的是采样，不仅是训练loss。原型最近距离与计数只覆盖这个小任务，不能证明完整密度匹配或自然图片美观。网络与训练样本固定、生成起点为独立噪声；采样函数不能读取某一张干净目标来反推真实epsilon。

## 怎么验收

在本书目录运行：

```bash
python projects/P5-ddpm/check.py
```

也可加`--solution your_solution.py`，实现相同接口。需要PyTorch、NumPy；默认有CUDA用GPU，否则用CPU，CPU耗时取决于机器。正确解采样预览可以这样生成：

```bash
MM_P5_SAVE_PREVIEW=1 python projects/P5-ddpm/check.py
python projects/P5-ddpm/plot_samples.py
```

仅通过采样验收后保存中间数组到忽略的`.exercise-artifacts/p5_samples.npz`；绘图不重新训练。图的灰度显示裁到`[-1,1]`，数值指标使用原值。

准备阶段验证：TODO骨架0/100、退出1；内存中临时正确解100/100、退出0；故意最后一步加噪的错误实现被拒绝。正确解在当前GPU上输出：

```text
steps=4000, first_loss=1.005236, last_loss=0.073356
mean_nearest_prototype_MSE=0.129754
fraction_MSE_below_.2=0.789062
mode_counts=[56,81,71,48]
Score: 100/100
```

![项目5真实DDPM样本：首行数据原型，其余为固定顺序前32个生成样本](figures/p5_ddpm_samples.png)

没有筛选最好看的样本，仍有噪声、模糊和混合图案；4000步不能被称为精确重现数据分布。评分通过说明基础机制与受控任务达到约定门槛，不代表读者已完成项目或一般扩散质量复现。

## 提示

<details><summary>排查提示</summary>

从下标和shape开始：每样本系数要广播到其他轴，不要误把alpha当alpha_bar。
先验证已知x_0后验，再用预测epsilon构造均值；最后一步方差与额外noise需按契约处理。
用固定随机状态对齐一步更新，随后才跑4000步。采样不能带训练干净图作隐藏条件。
mode计数与MSE一起检查；只输出同一种好图也会丢失覆盖。

</details>

## 加分项与常见坑

增加固定留出噪声评测、训练前采样对照、多个种子；用第29章DDIM减少调用，测同分布的误差/覆盖变化；增加明确类别条件，再区分普通条件与CFG；换卷积网络或更复杂许可数据集，先保留基础解析测试。

以上需要新证据，不计基础100分。真实数据还要固定来源、预处理、划分和质量协议，不能用本例最近四原型MSE作自然图片指标。

常见坑：schedule下标错位；方差当标准差；不同t广播到错误轴；每步没清梯度；训练和采样的预测类型不匹配；最终步加噪；采样读取真实x_0；剪裁后才算误差；只看loss而不看模式覆盖。

一手依据：[DDPM论文](https://arxiv.org/pdf/2006.11239)、[作者实现](https://github.com/hojonathanho/diffusion/blob/master/diffusion_tf/diffusion_utils.py)、[Diffusers v0.35.1 scheduler](https://github.com/huggingface/diffusers/blob/v0.35.1/src/diffusers/schedulers/scheduling_ddpm.py)，查阅2026-10-13。网络、数据及基础评分由本书设计，没有复制论文图像质量结果。
