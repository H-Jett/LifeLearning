# 第15章 · 参考答案

<a id="q1"></a>
## Q1 · 为什么需要分别保存old与reference概率？

old定义本轮采样分母，reference提供长期锚点。两者刷新周期与目标不同，混用会改变重要性比率或KL。

<a id="q2"></a>
## Q2 · 末尾奖励为什么不能统一放在数组最后一列？

回答变长，最后一列可能padding；应按每条有效长度把奖励加到最后真实动作，EOS与截断按协议处理。

<a id="q3"></a>
## Q3 · 共享critic如何影响actor骨干？

value head读actor hidden，value loss可对共享骨干传梯度；detach优势只切actor权重分支，不切value loss。
