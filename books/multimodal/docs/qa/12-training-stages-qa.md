# 第12章参考答案

<a id="q1"></a>
## Q1：阶段名称为什么不够？

不同模型的“alignment/pretrain/SFT”对应不同目标、参数和mask。原始LLaVA第二阶段仍冻视觉塔，而BLIP-2生成阶段保持大语言模型冻结。应读取具体配方，不能凭标题推断全模型更新。

<a id="q2"></a>
## Q2：冻结后还变，先查什么？

已有.grad是否仍非None、optimizer参数组是否包含它、state/weight decay规则，以及变化的是参数还是buffer。requires_grad=False不清旧grad，本章AdamW旧grad令参数变化0.101；清None后停止该更新。

<a id="q3"></a>
## Q3：三者分别控制什么？

requires_grad控制参数相关梯度记录；eval改变Dropout/BatchNorm等层模式；no_grad不记录区域计算图。三者可以组合但不等价，冻结下游参数仍可反传上游，整段no_grad却切断它。buffer也可能在train模式更新。

<a id="q4"></a>
## Q4：optimizer state改变是否同轨迹？

一般不能。Adam moments与step参与更新，重建会重置它们；保留则延续旧状态，但新增参数组/目标变化也需核对。明确记录选择与恢复语义，再评价效果，不把只恢复权重当精确续训。
