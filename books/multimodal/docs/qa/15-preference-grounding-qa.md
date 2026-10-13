# 第15章参考答案

<a id="q1"></a>
## Q1：条件为什么一致？

目标比较同一条件下两个回答相对reference的概率比。图像、问题、模板或mask不一致会混入输入/长度等差异，不再是所定义的回答偏好。图像和prompt是条件，不计入回答生成log概率。

<a id="q2"></a>
## Q2：margin保证什么？

只表示相对reference的chosen/rejected比值差。rejected降得更多时，chosen也可以下降，本章.4→.35的构造仍有正margin。偏好原因若不看视觉，margin提高也不保证视觉事实正确，需独立任务和grounding验收。

<a id="q3"></a>
## Q3：全“没有”的指标陷阱？

负问题占多数时全否可有较高accuracy，却漏掉所有真实对象，recall为0。本章4/6为负，因此全否也2/3 accuracy。同时报告precision/recall及拒答、细节等指标，避免把输出退化当幻觉改善。
