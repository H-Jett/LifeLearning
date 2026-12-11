# 实战项目2 · PPO裁剪与GAE

> 前置第10–12章；CPU/torch/numpy；难度★★★☆☆，预计3–4小时。

## 能力目标与交付

完成 `projects/P2-ppo-gae/ppo.py` 的三个TODO。独立验收公式、梯度、结束信号和padding，再接在线环境；本项目基础评分不要求完整PPO控制训练。

| Step | 交付 | 时间/难度 |
|---|---|---|
| 1 | GAE逆递推、bootstrap与episode延续mask、target=A+V | 60分钟/★★★ |
| 2 | PPO min目标、有效token均值、old/advantage detach | 45分钟/★★★ |
| 3 | Bernoulli新logp、一次SGD、清旧grad | 30分钟/★★ |
| 4 | 检查边界、跑分与解释错误 | 30分钟/★★ |

## 硬验收

运行 `python projects/P2-ppo-gae/check.py`。四项各25分：lambda0/.95/1与独立有限和对齐；单步terminal目标2、truncation目标6.5；正负优势四个比率分支、mask梯度与detach对齐、空mask报错；解析一次SGD theta0→0.1，无stale grad影响。全100退出0，其它退出1。float64误差按torch.testing.assert_close默认严格容差验收。

基础只检查一次PPO更新，不把得满分称为控制任务已解决。

## 提示与加分

<details><summary>两个容易混淆的地方</summary>

终止不自举；截断保留final observation尾值，却切断数组里跨reset的优势。裁剪必须先分别得到两个乘优势的分支再取min，不能直接硬clip全部比率。
</details>

加分：用第11章bandit在线采样，固定每轮old_logp，比较epoch数与精确KL；把GAE接入第9章两步环境，报告成功概率、value误差与多seed分布。

## 常见坑与范围

把terminal/ended合并、拿reset后的值bootstrap、对padding取mean、漏负号、优势未detach、每epoch刷新old概率、裁剪后直接乘优势。这些错误可能loss仍很小，必须用梯度和独立解析目标验收。

维护验证（2026-10-13）：骨架0/100退出1；临时内存实现100/100退出0；硬clip所有比率的错误被梯度验收拒绝。浮点mask也要保留输入dtype，先让Python浮点乘bool tensor可能得到float32再提升，破坏float64严格边界检查。参考实现未落盘。
