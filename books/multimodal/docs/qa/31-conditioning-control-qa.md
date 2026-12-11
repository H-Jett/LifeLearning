# 第31章 · 思考题参考答案

<a id="q1"></a>
## Q1：scale约定为什么重要？

本章uncond+w*(cond-uncond)中w=1为普通条件、w=0无条件；另一约定(1+g)*cond-g*uncond的g=0才是普通条件。还要区分negative baseline与guidance embedding，不能只对照数值标签。

<a id="q2"></a>
## Q2：零连接怎样学习？

连接输出初始0使base不变，连接权重可先获得梯度；更新后梯度进入更早的控制trunk。本例是线性机制，没有完整ControlNet结构、图像控制或训练质量证据。

<a id="q3"></a>
## Q3：mask还缺什么契约？

mask极性、分辨率、插值、逐步约束和VAE编码/解码都影响结果；latent局部影响可传播到像素邻域。需要直接测保留区及边界，而不是只看有一个mask字段。
