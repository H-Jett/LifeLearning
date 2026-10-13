# 第 12 章 训练阶段与冻结策略：阶段切换也是算法

> 从文本世界类比：预训练与SFT都需要目标、数据和参数范围；VLM还需明确视觉塔、连接器和语言塔之间怎样传梯度。

## 12.1 先写阶段契约

冻结策略[^freezing]不是一个统一的“第一阶段冻、第二阶段全开”。
每阶段至少记录数据/目标、更新参数、train/eval状态、optimizer/scheduler与验收任务。

[^freezing]: [冻结策略](../../glossary.md#freezing-policy)

| 责任 | 切换时要确认 |
|---|---|
| 输入/监督 | 采样混合、模板、label mask、有效目标分母 |
| 参数 | 哪些requires_grad，哪些实际在optimizer中 |
| 运行状态 | dropout/归一化状态，模块train/eval |
| 优化 | 旧grad是否清空，moment/scheduler是否保留 |
| 验收 | 接入、任务、纯文本及视觉依赖是否退化 |

```mermaid
flowchart LR
    A["定义阶段目标与数据"] --> B["清旧grad/设置冻结与模式"] --> C["建立参数组/处理optimizer状态"] --> D["检查实际梯度和更新"] --> E["任务验收与checkpoint"]
```

## 12.2 两条论文路线，阶段名称不等价

原始LLaVA第一阶段冻结视觉和LLM，训练projector；第二阶段冻结视觉，更新projector与LLM。[1]
BLIP-2先对Q-Former做视觉语言表示学习，再连接冻结LLM学习生成；两边的大模型冻结保留。[2]
同叫“对齐”却可能使用不同目标、可训练模块与mask，不能直接交换配方。
Qwen2.5-VL等其他系列还包含自身视觉训练与更广的训练阶段，阅读其报告而非套用LLaVA两阶段。[3]
本章不复现论文训练量/学习率或声称某一配方 universally 更好。

| 阶段目的（教学抽象） | 常见要回答的问题 |
|---|---|
| 接口/表示对齐 | 新视觉向量能否被语言塔利用？ |
| 更广多模态学习 | 视觉/文本表征和任务覆盖是否足够？ |
| 指令适配 | 能否按问题、格式与对话约定输出？ |

表格表达设计目的，不规定阶段必须是三段，也不规定每段解冻谁。

## 12.3 CPU小模型检查更新范围

实验三段分别为vision(12→8+tanh)、connector(8→16)、language(16→4)，随机输入与MSE目标。
串行切换阶段，先清grad，再设置requires_grad，为每阶段新建AdamW。

| 小模型策略 | 可训练参数数 | 实际更新模块 |
|---|---:|---|
| alignment | 144 | connector |
| instruction | 212 | connector+language |
| joint | 316 | 三段全更新 |

每项都在step前后比较实际参数，冻结段最大变化0。
这些名称是本章策略标签，不代表完成了真实多模态对齐/SFT；
三个step按顺序沿用模型权重，不是公平质量比较。
本章选择重建optimizer，明确**不保留跨阶段Adam moments**，没有比较重建与沿用的收敛结果。

## 12.4 requires_grad=False不清理旧gradient

PyTorch的requires_grad控制后续计算图/梯度记录；已有.grad是另一个状态。[4]
optimizer也有自己的参数组和更新规则。
本章先对p=1计算梯度，再requires_grad=False，却保留旧grad并调用已有AdamW：参数实际改变0.101。
清为grad=None后再step，实际变化为0。

固定PyTorch2.8的AdamW依托Adam更新路径，收集有grad的参数，不凭requires_grad标志自动忽略旧grad。[5][6]
因此冻结切换不能只改一个flag：清旧grad，并检查参数组和state处理。
grad为0 tensor与None也不相同：有grad的参数可能仍受moment/weight decay影响。
本章只实际测了stale非零grad和None两种，不给任意optimizer通用结论。

## 12.5 冻结参数、eval与no_grad三者不同

`eval()`改变特定层的运行模式，不是关闭autograd。[4][7]
实验Dropout没有参数可训练，在train仍给不同输出；eval后同输入重复输出一致。
BatchNorm参数requires_grad=False、forward在no_grad下，训练模式running_mean仍实际更新0.3。
buffer变化不是参数梯度，冻结参数不能据此认为整个模块状态不动。

这里的Dropout/BatchNorm是机制实验，不声称所有视觉塔包含相同层。
对真实视觉塔按具体实现检查norm、随机增强、dropout与缓存。
冻结视觉塔且输入无需梯度时，可选no_grad执行视觉侧；
冻结下游语言参数但要训练上游连接器时，不能把语言forward整段no_grad，否则切断梯度（第6章）。

## 12.6 阶段切换验收

运行一个小batch，核对目标数、各模块梯度/参数变化及buffer变化。
保存checkpoint时记录阶段名、参数组、冻结/运行模式、optimizer/scheduler、RNG与数据进度；
仅保存权重再“继续”未必是同一个训练过程。
若保留optimizer state，验证它映射到同一参数和目标阶段；若重建，明确这是新优化轨迹。

loss下降只能说明指定训练目标变小。还应分别评估视觉依赖、回答格式、目标任务、纯文本保持和失败切片。
本章没有灾难遗忘、语义对齐或长程收敛结果，后续数据/评测章节负责这些验收设计。

## 12.7 思考题

1. 为什么一个阶段的名字不足以确定解冻范围？
2. 设requires_grad=False后参数仍变化，先查哪些状态？
3. 参数冻结、eval与no_grad分别控制什么？
4. 重建与保留optimizer state可以称为同一条训练轨迹吗？

> 📖 **参考答案**：[Q1](../../qa/12-training-stages-qa.md#q1) · [Q2](../../qa/12-training-stages-qa.md#q2) · [Q3](../../qa/12-training-stages-qa.md#q3) · [Q4](../../qa/12-training-stages-qa.md#q4)

## 12.8 一手资料

查阅日期：2026-10-13。阶段导读以原论文为准，梯度/模式/更新机制同时核对文档、固定源码和CPU实验。

1. [原始LLaVA §4.2](https://arxiv.org/html/2304.08485v2)。
2. [BLIP-2 §3](https://arxiv.org/html/2301.12597v3)。
3. [Qwen2.5-VL报告](https://arxiv.org/html/2502.13923v1)。
4. [PyTorch2.8 autograd](https://docs.pytorch.org/docs/2.8/notes/autograd.html)。
5. [PyTorch2.8 AdamW](https://docs.pytorch.org/docs/2.8/generated/torch.optim.AdamW.html)。
6. [v2.8.0 Adam源码](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/optim/adam.py)、[AdamW源码](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/optim/adamw.py)。
7. [PyTorch2.8 Module](https://docs.pytorch.org/docs/2.8/generated/torch.nn.Module.html)：eval/train/requires_grad。

## 12.9 附录：代码与真实输出

本书目录运行 `python scripts/run_exercises.py 12`，仅CPU PyTorch，无需权重。

<!-- CODE:exercises/03-training-paradigms/12_training_stages.py START -->
```python
"""CPU训练阶段契约与stale grad反例；随机三段MLP不代表VLM质量。"""
import torch


class ThreeParts(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.vision=torch.nn.Sequential(torch.nn.Linear(12,8),torch.nn.Tanh())
        self.connector=torch.nn.Linear(8,16)
        self.language=torch.nn.Linear(16,4)
    def forward(self,x): return self.language(self.connector(self.vision(x)))


def main():
    torch.manual_seed(12); torch.set_num_threads(1)
    x=torch.randn(5,12); target=torch.randn(5,4); model=ThreeParts()
    print(f'CPU stage mechanics, torch={torch.__version__}; random MLP, MSE targets')
    for stage,unfreeze in [('alignment',('connector',)),('instruction',('connector','language')),
                           ('joint',('vision','connector','language'))]:
        model.zero_grad(set_to_none=True); model.requires_grad_(False)
        for name in unfreeze: getattr(model,name).requires_grad_(True)
        optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=.001,weight_decay=.01)
        before={name:p.detach().clone() for name,p in model.named_parameters()}
        loss=(model(x)-target).square().mean(); loss.backward(); optimizer.step()
        changes={name:max((p-before[f'{name}.{key}']).abs().max().item()
                          for key,p in getattr(model,name).named_parameters())
                 for name in ('vision','connector','language')}
        for name,change in changes.items(): assert (change>0)==(name in unfreeze)
        groups=[name for name,p in model.named_parameters() if p.requires_grad]
        print(f'{stage}: trainable_parameters={sum(p.numel() for p in model.parameters() if p.requires_grad)}, loss={loss.item():.6f}, update_max={changes}, optimizer_names={groups}')
    # requires_grad=False不清已有.grad；optimizer沿用时会用到旧值。
    p=torch.nn.Parameter(torch.tensor([1.]))
    optimizer=torch.optim.AdamW([p],lr=.1,weight_decay=.01)
    p.square().sum().backward(); p.requires_grad_(False)
    before=p.detach().clone(); optimizer.step(); stale_change=(p-before).abs().max().item()
    assert stale_change>0
    optimizer.zero_grad(set_to_none=True); before=p.detach().clone(); optimizer.step()
    assert torch.equal(p,before)
    print(f'freeze with stale grad: AdamW parameter_change={stale_change:.6f}; clear grad=None then step change=0 PASS')
    dropout=torch.nn.Dropout(.5).requires_grad_(False); inputs=torch.ones(64)
    dropout.train(); train_a=dropout(inputs); train_b=dropout(inputs)
    assert not torch.equal(train_a,train_b)
    dropout.eval(); assert torch.equal(dropout(inputs),dropout(inputs))
    batchnorm=torch.nn.BatchNorm1d(4).requires_grad_(False).train()
    old=batchnorm.running_mean.clone()
    with torch.no_grad(): batchnorm(torch.ones(8,4)*3)
    assert not torch.equal(batchnorm.running_mean,old)
    print(f'freeze does not set eval: dropout_train_different=True, eval_same=True; BN running_mean_change={(batchnorm.running_mean-old).abs().max().item():.6f} under no_grad')
    print('每阶段新建optimizer且先清grad；不保留跨阶段Adam状态。未评估真实对齐/SFT、灾难遗忘或收敛。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/03-training-paradigms/12_training_stages.py END -->

<!-- OUTPUT:exercises/03-training-paradigms/outputs/12_training_stages.txt START -->
```text
CPU stage mechanics, torch=2.8.0a0+5228986c39.nv25.05; random MLP, MSE targets
alignment: trainable_parameters=144, loss=0.980640, update_max={'vision': 0.0, 'connector': 0.0010034739971160889, 'language': 0.0}, optimizer_names=['connector.weight', 'connector.bias']
instruction: trainable_parameters=212, loss=0.976487, update_max={'vision': 0.0, 'connector': 0.0010034739971160889, 'language': 0.0010024458169937134}, optimizer_names=['connector.weight', 'connector.bias', 'language.weight', 'language.bias']
joint: trainable_parameters=316, loss=0.968241, update_max={'vision': 0.0010027885437011719, 'connector': 0.0010034739971160889, 'language': 0.0010024309158325195}, optimizer_names=['vision.0.weight', 'vision.0.bias', 'connector.weight', 'connector.bias', 'language.weight', 'language.bias']
freeze with stale grad: AdamW parameter_change=0.101000; clear grad=None then step change=0 PASS
freeze does not set eval: dropout_train_different=True, eval_same=True; BN running_mean_change=0.300000 under no_grad
每阶段新建optimizer且先清grad；不保留跨阶段Adam状态。未评估真实对齐/SFT、灾难遗忘或收敛。
```
<!-- OUTPUT:exercises/03-training-paradigms/outputs/12_training_stages.txt END -->
