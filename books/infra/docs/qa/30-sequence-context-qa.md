# 第 30 章思考题参考答案

<a id="q1"></a>
## Q1：LayerNorm 与 attention 的 token 依赖有什么区别？

完整 hidden 上的 LayerNorm 每个 token 独立。attention 的归一化包含该 query 的全部可见 key，
只用本地 key 会改变分母与输出。hidden 也被切分时，LayerNorm 需完整统计，不能套用本章前提。

<a id="q2"></a>
## Q2：为什么需要 m、l、u？

m 提供稳定的指数参考点，l 记录概率质量，u 记录同参考点的加权 value 和。
合并必须重新缩放到共同最大值。局部输出丢失概率质量，等权平均不是全局 softmax。
全不可见块应贡献零，避免负无穷相减产生 NaN。

<a id="q3"></a>
## Q3：为什么全局 batch 不能乘 CP？

CP rank 处理同一逻辑序列的不同片段，不是不同数据副本。独立样本副本由 DP 计数，
TP/PP/CP 都不自动增加样本数；有效 token 和梯度分母还需正确归约。
