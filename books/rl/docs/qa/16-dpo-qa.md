# 第16章 · 参考答案

<a id="q1"></a>
## Q1 · DPO为什么要求同prompt？

重参数化中的C(x)只有同prompt才抵消，候选质量也应在同条件下比较；不同prompt不能直接套经典pair损失。

<a id="q2"></a>
## Q2 · 初始loss log2是否意味着候选等概率？

不意味着。actor与reference相同使相对log比值都为0，chosen和rejected原本的概率仍可能不同。

<a id="q3"></a>
## Q3 · chosen概率一定增加吗？

不保证，目标优化相对margin，可以主要压低rejected；必须分别监控两路logp与独立生成质量。
