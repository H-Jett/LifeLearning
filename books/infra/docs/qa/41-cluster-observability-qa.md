# 第 41 章思考题参考答案

<a id="q1"></a>
## Q1：global rank为何不能直接用作本地GPU号？

global rank覆盖所有节点，GPU可见索引是本地映射。应用需读取local rank并确认设备分配。
elastic重建组还可能改变rank，所以不能把它当永久数据身份。

<a id="q2"></a>
## Q2：为什么AllReduce变长不是带宽证据？

同步调用包括等其他rank到达。实验让rank1先等30ms，rank0就把这段等待计入调用。
应比较各rank上游阶段和完成时间；本例没有测GPU或网络传输性能。

<a id="q3"></a>
## Q3：资源分配后还要核对什么？

谁创建worker、进程数量、可见设备映射、rendezvous/通信组、网络和数据路径，
以及完整训练目标与恢复状态。GPU资源声明不自动决定并行或训练语义。
