# 第 36 章思考题参考答案

<a id="q1"></a>
## Q1：17 样本/3 rank 时为何重复或遗漏？

DistributedSampler 为各 rank 相同长度，False 时补到18导致一次重复；True 时截到15遗漏两个。
这是该接口的尾部约定。还要区分 DataLoader 的 batch 尾部处理，记录实际覆盖与重复。

<a id="q2"></a>
## Q2：拼接并用因果 mask 能否保持独立文档目标？

不能。后文档可看前文档，需要同文档 attention 隔离；位置编号与 next-token target 边界也需匹配。
跨文档拼接可以是另一种有意定义的预训练目标，但不能称为独立文档对照等价。

<a id="q3"></a>
## Q3：为什么槽位利用率不是速度收益？

本例仍计算 dense score，再 mask；算子尺寸、kernel、传输和调度也影响时间。
要测有效 target/s 与完整 step，不能把少了多少 pad 直接写成相同比例加速。
