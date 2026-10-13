# 第11章 · 参考答案

<a id="q1"></a>
## Q1 · 负优势rho1.5为何仍有梯度？

min选择更负的未裁剪rho×A，继续惩罚概率上升。先把rho硬clip会错误切断这个梯度。

<a id="q2"></a>
## Q2 · old和reference是同一个模型吗？

old是当前rollout批次的采样策略，轮间刷新；reference通常是长期冻结的对齐锚点，各自概率用于不同目标。

<a id="q3"></a>
## Q3 · clip fraction低是否说明完整KL小？

不保证，样本未覆盖动作与状态可能大幅改变；需要明确KL估计口径和独立回报检查。
