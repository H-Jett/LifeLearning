# 第 39 章 训练稳定性与调试：找到第一处偏离

> 目标：验证全局梯度裁剪、非有限值检查与异常反向，建立可复现的排查顺序。

## 39.1 Loss spike 是现象，不是诊断

先保留更新前可恢复状态、样本ID、有效target数、loss分母、lr、scale和版本。
观察是单批次突变、持续发散、某rank异常，还是显示口径改变。
以下是排查假设，需要数据和中间值证据，不是通用根因判定：

| 现象 | 核查对象 |
|---|---|
| 新数据来源后loss突变 | 来源、长度、标签/mask、异常值与混配 |
| batch/积累改变后梯度量级变 | mean/sum分母、rank和有效token权重 |
| 混合精度后非有限值 | 前向范围、cast、梯度、scale、实际跳步 |
| 恢复后轨迹立即变化 | optimizer、RNG、数据cursor、scheduler、精度状态 |
| 不同rank走到不同分支 | 数据、参数结构、通信顺序与未使用梯度 |

loss有限也不保证反向有限；本章自定义函数故意返回NaN梯度验证这一点。
裁剪无法把已出现的NaN变成正确梯度。

## 39.2 全局范数裁剪不是逐参数裁剪

梯度裁剪[^clip] 将所选参数梯度视为一个向量，L2范数为 `sqrt(sum_all_elements g*g)`，
有限梯度在超阈值时统一乘一个系数。PyTorch `clip_grad_norm_` 原地改梯度并返回裁剪前范数。[1]
这与逐参数各自裁到阈值、逐元素截断数值是不同操作。

本章两个标量梯度3和4，整体范数5，裁到1后约0.6/0.8，总范数1。
逐参数各裁到1则约1/1，总范数1.414213，改变了方向与阈值语义。
API用小epsilon避免除零，因此这里“约”不是遗漏精度细节。

分片训练还需计算所有**唯一参数梯度**的全局范数。
复制的同一份梯度不能跨rank重复计数；FSDP/TP/PP的局部参数集也不等于完整集合。
应使用与并行布局一致的归约/框架方法，本章没有验证分布式裁剪实现。

## 39.3 AMP 顺序：unscale 后再裁

第35章的scale放大了反向梯度，裁剪应作用于还原后的真实梯度。[2]
代码用scale10模拟错误顺序：3/4先放大成30/40，裁到1，再除10，最终范数只有0.1。
等于把目标阈值意外缩小了十倍。
梯度积累也要在完整周期上保持分母和scale一致，不能每个micro-batch都套同一裁剪结论。

## 39.4 在更新前截住非有限值

```mermaid
flowchart LR
    I["输入 / mask / 分母"] --> F["前向中间值与loss"] --> B["反向梯度"]
    B --> U["unscale / 归约 / 全局范数"] --> V["有限性与阈值"]
    V -->|"有效"| O["optimizer update"]
    V -->|"异常"| D["保留现场，定位最早偏离"]
```

本章 `error_if_nonfinite=True` 拒绝NaN范数，调用者不执行optimizer.step，参数严格不变。[1]
这属于实验策略；AMP GradScaler有自己的跳步规则，其他训练循环也需显式约定处理行为。
不要捕获错误后默默继续更新，或用nan_to_num把症状抹掉而不核对目标。

`detect_anomaly(check_nan=True)` 能在反向NaN时报告产生它的函数，并为相关前向提供诊断线索。[3]
本章有限前向、故意NaN反向的例子被检测。它有调试成本，也不是任意Inf/语义错误的全面检测器。
正常训练无需每步开完整异常追踪；应在能复现的问题附近缩小检查范围。

## 39.5 复现的条件比一个seed多

固定输入/数据顺序、torch/Python/其他库RNG、参数状态、精度、版本与算法选项。
PyTorch明确不保证不同版本、平台或CPU/GPU间完全一致。[4]
`use_deterministic_algorithms(True)` 有范围和成本，遇到没有确定实现的操作可能报错，
不能把它当跨环境bitwise承诺。

本实验CPU单线程、固定版本，MLP+Dropout+Adam跑四步。
同seed与配置的loss列表和最终参数严格一致；改变seed后loss列表不同。
没有实际GPU确定性对照、真实loss spike或长期收敛测试。

## 39.6 本章练习结果

| 检查 | 结果 |
|---|---|
| 全局3/4梯度裁剪 | 前范数5，后范数约1 |
| 逐参数裁剪反例 | 总范数1.414213 |
| 先裁scaled gradient反例 | unscale后范数0.1 |
| NaN范数拒绝 | 未执行step，参数不变 |
| 有限前向、NaN反向 | anomaly捕获 |
| 同CPU配置回放 | 四步loss和最终权重严格一致 |

调试目标是找到第一处偏离：先确认数据与目标，再沿前向、反向、归约和更新缩小范围。
一次“没有NaN”不足以证明优化方法稳定，也不能替代质量和长期训练验收。

## 39.7 思考题

1. 全局范数、逐参数范数和逐元素裁剪有何不同？
2. 为什么先裁剪再unscale会改变阈值？
3. 固定seed和开启确定算法能否保证跨GPU/版本一致？

> 📖 **参考答案**：[Q1](../../qa/39-stability-qa.md#q1) · [Q2](../../qa/39-stability-qa.md#q2) · [Q3](../../qa/39-stability-qa.md#q3)

[^clip]: [Gradient Clipping](../../glossary.md#gradient-clipping)。

## 39.8 一手资料

查阅日期：2026-10-12，接口固定到PyTorch2.8。

1. [clip_grad_norm_](https://docs.pytorch.org/docs/2.8/generated/torch.nn.utils.clip_grad_norm_.html)：范数、原地裁剪和非有限值。
2. [AMP examples](https://docs.pytorch.org/docs/2.8/notes/amp_examples.html)：unscale/clip顺序，与练习反例交叉验证。
3. [Autograd anomaly detection](https://docs.pytorch.org/docs/2.8/autograd.html#torch.autograd.detect_anomaly)：反向NaN诊断。
4. [Reproducibility](https://docs.pytorch.org/docs/2.8/notes/randomness.html)：RNG与确定性边界。

## 39.9 附录：代码与真实输出

本书目录运行 `python scripts/run_exercises.py 39`，使用CPU。
故意异常被捕获，stderr可能打印诊断栈；下列stdout归档功能结果。

<!-- CODE:exercises/05-training/39_stability.py START -->
```python
"""CPU：全局范数裁剪、非有限梯度拦截、异常反向与同配置复现。"""
import torch


def parameters():
    p=torch.nn.Parameter(torch.tensor([0.])); q=torch.nn.Parameter(torch.tensor([0.]))
    p.grad=torch.tensor([3.]); q.grad=torch.tensor([4.])
    return p,q


def replay(seed):
    torch.manual_seed(seed)
    model=torch.nn.Sequential(torch.nn.Linear(3,8),torch.nn.Dropout(0.3),torch.nn.Linear(8,1))
    optimizer=torch.optim.Adam(model.parameters(),lr=0.01)
    losses=[]
    for _ in range(4):
        x=torch.randn(5,3); target=torch.randn(5,1)
        optimizer.zero_grad(set_to_none=True)
        loss=(model(x)-target).square().mean(); loss.backward(); optimizer.step()
        losses.append(loss.item())
    return losses,torch.cat([p.detach().flatten() for p in model.parameters()])


class BadBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x): return x.clone()
    @staticmethod
    def backward(ctx,gradient): return gradient*float('nan')


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    p,q=parameters()
    before=torch.nn.utils.clip_grad_norm_([p,q],1.0,error_if_nonfinite=True)
    after=torch.cat([p.grad,q.grad]).norm()
    torch.testing.assert_close(before,torch.tensor(5.))
    torch.testing.assert_close(after,torch.tensor(1.),rtol=1e-6,atol=1e-6)
    print(f'global clip: returned preclip_norm={before.item():.6f}, after_norm={after.item():.6f}')
    p,q=parameters()
    for parameter in (p,q): torch.nn.utils.clip_grad_norm_([parameter],1.0)
    separate=torch.cat([p.grad,q.grad]).norm().item()
    assert separate>1.4
    print(f'per-parameter clip is different: combined_norm={separate:.6f}')
    p,q=parameters(); p.grad.mul_(10); q.grad.mul_(10)
    torch.nn.utils.clip_grad_norm_([p,q],1.0)
    p.grad.div_(10); q.grad.div_(10)
    print(f'wrong clip-before-unscale, scale=10: final_norm={torch.cat([p.grad,q.grad]).norm().item():.6f}, desired=1')
    parameter=torch.nn.Parameter(torch.tensor([1.]))
    optimizer=torch.optim.SGD([parameter],lr=0.1)
    parameter.grad=torch.tensor([float('nan')])
    preserved=parameter.detach().clone()
    try:
        torch.nn.utils.clip_grad_norm_([parameter],1.0,error_if_nonfinite=True)
    except RuntimeError:
        print('non-finite norm rejected; optimizer.step was not called')
    else: raise AssertionError('NaN should be rejected')
    torch.testing.assert_close(parameter,preserved,rtol=0,atol=0)
    try:
        with torch.autograd.detect_anomaly(check_nan=True):
            BadBackward.apply(parameter).sum().backward()
    except RuntimeError as error:
        assert 'returned nan' in str(error)
        print('anomaly detection caught intentionally bad backward despite finite forward')
    else: raise AssertionError('bad backward should fail')
    a,b=replay(39),replay(39)
    assert a[0]==b[0]; torch.testing.assert_close(a[1],b[1],rtol=0,atol=0)
    c=replay(40); assert c[0]!=a[0]
    print('same CPU seed/config: 4-step losses and final weights match exactly; changed seed differs')
    print('仅 CPU 功能和同版本复现；无 GPU 跨版本确定性、真实 loss spike 或长期稳定性结论。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/05-training/39_stability.py END -->

<!-- OUTPUT:exercises/05-training/outputs/39_stability.txt START -->
```text
global clip: returned preclip_norm=5.000000, after_norm=1.000000
per-parameter clip is different: combined_norm=1.414213
wrong clip-before-unscale, scale=10: final_norm=0.100000, desired=1
non-finite norm rejected; optimizer.step was not called
anomaly detection caught intentionally bad backward despite finite forward
same CPU seed/config: 4-step losses and final weights match exactly; changed seed differs
仅 CPU 功能和同版本复现；无 GPU 跨版本确定性、真实 loss spike 或长期稳定性结论。
```
<!-- OUTPUT:exercises/05-training/outputs/39_stability.txt END -->
