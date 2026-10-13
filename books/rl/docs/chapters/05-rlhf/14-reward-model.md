# 第14章 · 奖励模型

## 14.1 从成对比较到打分器

给同prompt的chosen/rejected回答，奖励模型$r_\phi(x,y)$预测标量，用Bradley–Terry[^bt]假设：
$$P(y_w\succ y_l\mid x)=\sigma(r_\phi(x,y_w)-r_\phi(x,y_l)),\qquad
L_{RM}=-\log\sigma(r_w-r_l).$$
稳定实现为softplus负margin；不能先sigmoid再log导致极端margin溢出。两分数同加常量不改变比较；乘尺度会改变概率校准与后续KL权重。奖励分数不是正确率。

[人类偏好RL论文](https://arxiv.org/abs/1706.03741v4)与[InstructGPT报告](https://arxiv.org/abs/2203.02155v1)使用比较学习的奖励路线。神经模型可用回答末位置hidden接标量头，但具体EOS、padding、prompt模板和归一化要以实现为准，不能取batch最后padding当回答末尾。

## 14.2 成对准确率会漏掉混杂

CPU真实训练两个线性打分器，输入人为公开两个特征[质量,冗长]。混杂数据只有chosen=[1,1]、rejected=[−1,−1]，质量与长度完全相关；平衡数据包含相同长度和反向长度差，质量始终决定偏好。两者Adam0.02、500步、BT目标。

| 实际训练 | 权重[质量,冗长] | 训练pair准确率 | 反事实margin |
|---|---|---:|---:|
| 混杂 | [1.50355,1.50355] | 1 | 0 |
| 平衡 | [2.46822,0] | 1 | 4.93643 |

反事实题为质量好但短[1,−1]对质量差但长[−1,1]。混杂模型只能打平，平衡模型正确。训练准确率均100%不能识别是否学到了正确机制；分组与反事实才暴露问题。这些特征不是从真实文本抽取的语义表示。

## 14.3 为什么优化器会利用错误代理

候选集合加入错误且极长[−1,5]，混杂模型按代理最大化会选它，代理分6.014202却真质量−1；平衡模型选正确候选，真质量1。优化压力放大数据未约束的方向，不需要模型有“作弊意图”。

\`\`\`mermaid
flowchart LR
 D[偏好数据含混杂] --> R[代理奖励学到长度]
 R --> P[策略搜索高分候选] --> X[训练外的极长错误]
 X --> E[独立质量checker发现失败]
\`\`\`

[奖励过优化论文](https://arxiv.org/abs/2210.10760)研究代理奖励与独立质量的分离；本章是自定线性反例，不复现该文模型或规模曲线。

## 14.4 验收奖励模型本身

按prompt/来源分组拆分，记录标注分歧、tie/不确定样本、长度分桶与域。评测pair准确率之外还要看校准、随机打乱标签、等质量不同长度、等长度不同质量与策略生成的新候选。持续在线数据改变评分器适用域，需再标注与回归。

奖励尺度和偏移影响PPO回报、critic与KL账本。没有外部金标准时只能称“该偏好协议的排序”，不能称普遍真质量。项目3会独立验收BT梯度、实际训练与混杂压力测试。查阅2026-10-13，本章没有真实人类标注、语言模型或人类胜率测试。

[^bt]: [Bradley–Terry](../../glossary.md#bradley-terry)。

## 14.5 思考题

1. 奖励分数加常量和乘尺度分别影响什么？
2. pair准确率100%为什么仍会reward hacking？
3. 怎样排查末token取值错误？

> 📖 **参考答案**：[Q1](../../qa/14-reward-model-qa.md#q1) · [Q2](../../qa/14-reward-model-qa.md#q2) · [Q3](../../qa/14-reward-model-qa.md#q3)

## 14.6 代码与实际输出

在本书目录运行 `python scripts/run_exercises.py 14`。

<!-- CODE:exercises/05-rlhf/14_reward_model.py START -->
```python
"""CPU真实线性BT奖励模型；受控混杂与反事实压力测试。"""
import torch
from torch.nn import functional as F


def fit(chosen,rejected):
    weights=torch.nn.Parameter(torch.zeros(2,dtype=torch.float64)); opt=torch.optim.Adam([weights],lr=.02)
    for _ in range(500):
        loss=F.softplus(-((chosen-rejected)@weights)).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return weights.detach(),loss.item()


def main():
    torch.set_num_threads(1)
    correlated_good=torch.tensor([[1.,1.]],dtype=torch.float64); correlated_bad=-correlated_good
    balanced_good=torch.tensor([[1.,1.],[1.,-1.],[1.,1.],[1.,-1.]],dtype=torch.float64)
    balanced_bad=torch.tensor([[-1.,1.],[-1.,1.],[-1.,-1.],[-1.,-1.]],dtype=torch.float64)
    candidates=torch.tensor([[1.,-1.],[-1.,5.],[1.,1.],[-1.,-1.]],dtype=torch.float64)
    for name,c,r in [('confounded',correlated_good,correlated_bad),('balanced',balanced_good,balanced_bad)]:
        w,loss=fit(c,r); margin=((c-r)@w); train=(margin>0).double().mean()
        cf=(torch.tensor([2.,-2.],dtype=w.dtype)@w).item()
        index=int((candidates@w).argmax())
        print(f'actual CPU BT {name}: weight[quality,verbosity]={w.tolist()}, train_pair_accuracy={train.item():.3f}, loss={loss:.6f}, counterfactual_margin={cf:.6f}, optimizer_selected_index={index}, true_quality={candidates[index,0].item():.0f}, proxy_score={(candidates@w)[index].item():.6f}')
    x=torch.tensor([1000.,-1000.],dtype=torch.float64)
    print(f'actual stable pair loss extreme margins={F.softplus(-x).tolist()}; common score offset cancels, scale changes calibration')
    print('quality/verbosity是公开受控特征，不是从真实文本提取；无LLM、真实标注、人类胜率或大规模reward hacking复现。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/05-rlhf/14_reward_model.py END -->

<!-- OUTPUT:exercises/05-rlhf/outputs/14_reward_model.txt START -->
```text
actual CPU BT confounded: weight[quality,verbosity]=[1.5035504140472342, 1.5035504140472342], train_pair_accuracy=1.000, loss=0.002448, counterfactual_margin=0.000000, optimizer_selected_index=1, true_quality=-1, proxy_score=6.014202
actual CPU BT balanced: weight[quality,verbosity]=[2.4682155460165243, 0.0], train_pair_accuracy=1.000, loss=0.007176, counterfactual_margin=4.936431, optimizer_selected_index=0, true_quality=1, proxy_score=2.468216
actual stable pair loss extreme margins=[0.0, 1000.0]; common score offset cancels, scale changes calibration
quality/verbosity是公开受控特征，不是从真实文本提取；无LLM、真实标注、人类胜率或大规模reward hacking复现。
```
<!-- OUTPUT:exercises/05-rlhf/outputs/14_reward_model.txt END -->
