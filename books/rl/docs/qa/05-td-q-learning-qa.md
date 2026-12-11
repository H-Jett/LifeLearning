# 第5章 · 参考答案

<a id="q1"></a>
## Q1 · Q-learning行为是epsilon-greedy，为何仍off-policy？

目标用了下一状态的greedy最大值，行为可能探索其它动作；行为与目标策略不同。

<a id="q2"></a>
## Q2 · terminal和truncation的目标为何不同？

任务终止后未来回报为0；外部截断只是没继续采样，需要对原final observation自举。

<a id="q3"></a>
## Q3 · 本章误差几乎0能否证明DQN收敛？

不能。表格独立参数与足够访问的条件不等于非线性共享网络，有限实验也不是普遍收敛证明。
