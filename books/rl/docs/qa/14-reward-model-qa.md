# 第14章 · 参考答案

<a id="q1"></a>
## Q1 · 奖励分数加常量和乘尺度分别影响什么？

同prompt两分数加常量不影响pair概率；尺度改变sigmoid概率校准，并改变后续奖励与KL相对权重。

<a id="q2"></a>
## Q2 · pair准确率100%为什么仍会reward hacking？

数据只约束观测比较，混杂模型可把长度当质量；策略搜索训练外极长候选时会利用代理错误。

<a id="q3"></a>
## Q3 · 怎样排查末token取值错误？

记录每条回答有效长度、EOS、padding与attention mask，按真实回答末位置取值，与逐条无padding前向对照。
