# 实战项目4 · VLM服务压测与调优

## 能力目标与前置

前置：[第23章](23-vlm-inference.md)到[第26章](26-quantization-edge.md)。完成后你能正确采集流式文本时间、区分发出的负载和完成吞吐、按SLO计算goodput，并将这套指标接到实际VLM服务。

基础评分无需GPU或引擎，验收客户端与指标；进阶任务要求连接固定版本vLLM/SGLang服务、固定模型与多模态工作负载，测出曲线后选择配置。准备阶段**没有运行真实引擎压测，没有已达成的生产SLO**。基础评分的stub只返回合成文本并人为暂停，不能作为模型性能数据。

源码：[骨架](https://github.com/H-Jett/LifeLearning/blob/main/books/multimodal/projects/P4-serving-bench/bench.py)与[评分器](https://github.com/H-Jett/LifeLearning/blob/main/books/multimodal/projects/P4-serving-bench/check.py)。

## 任务分解

| Step | 交付物 | 难度/预计耗时 | 要点 |
|---|---|---|---|
| 1 | parse_sse | 中等/45–60分钟 | UTF8与SSE帧可任意跨网络chunk，忽略role/空delta |
| 2 | summarize | 中等/30–60分钟 | 总窗口、失败、TTFT/TPOT与分位数口径 |
| 3 | arrival_schedule | 入门/15–30分钟 | 生成开放环到达计划，不等待上一请求完成 |
| 4 | stream_request | 中等/60–120分钟 | 实时读取并记录首/末文本与完成时间，保留HTTP失败 |
| 5 | 实际服务压测与调优 | 进阶/半天起 | 固定任务与版本，比较负载/SLO/质量和配置 |

耗时为作者估计。基础函数的字段与边界以docstring为准。参考实现不入库。

## 指标契约

本项目从发HTTP请求前的monotonic时间起计TTFT，直到首次**非空文本delta**；role事件不算文本。末文本时间与响应完成时间分开记录。令decode_seconds为首到末文本delta的间隔，输出token数由调用方的tokenizer/计数函数确定：

- 本项目的客户端交付TPOT为`decode_seconds/(output_tokens-1)`，单token不检查TPOT。
- 成功且有输出、时间有限非负的记录计completed；其他计failed。失败仍进入requests总数。
- 同时满足TTFT和TPOT阈值的请求才计good，`goodput=good/总测量窗口秒数`。
- output_tokens_per_second只累计成功有效输出token；p95 TTFT在completed子集上线性插值，没有成功时为None。

网络delta可能含多个模型token，所以这里测的是**交付观察**，不能将delta间隔直接称为服务端每token计算延迟。实际tokenizer又可能将特殊token、停止标记或不可见输出另计，须固定口径。不能以SSE帧数替代token数。

只看成功子集的延迟会漏掉失败/超时，必须一并报告成功率。模型质量达标也应独立验证；本项目goodput仅按这些延迟SLO，不包含语义质量判定。

## 验收标准

四项各25分，全过才退出0：

- 相同UTF8/SSE数据按1、2、7字节及整块分割，得到相同两段非空文本；坏JSON抛ValueError。只验收骨架定义的SSE子集，不声称覆盖标准所有事件形式。
- 6条独立fixture、2秒窗口中，completed=4、failed=2、good=2，goodput=1请求/秒，输出4.5 token/秒，p95 TTFT=.27秒；无成功、无效窗口和NaN时间按契约处理。
- rate=4、count=5得到`[0,.25,.5,.75,1]`，拒绝无效rate/count；这是确定性开放环计划，未运行实际并发调度，也不是Poisson过程。
- 真实有限HTTP/SSE stub返回`red square`，调用方示例计数为2；客户端能区分首文本、末文本与完成，HTTP400留下失败记录。人为暂停仅检查流式采集，不是已测模型TTFT。

评分器核对已定义边界，不是任意服务/输入上的形式化证明。

## 怎么验收

从本书目录运行：

```bash
cd projects/P4-serving-bench
python check.py
```

也可`python check.py --solution your_solution.py`。基础评分依赖Python标准库和NumPy，有限stub只在loopback处理固定请求数后自然返回，不留下服务。

准备阶段实测：TODO骨架0/100、退出1；内存中临时正确解100/100、退出0；故意把所有成功请求都计为goodput的错误实现被拒绝。参考实现未保存或提交；100分不代表你已完成真实引擎调优。

## 实际VLM服务任务

1. 按第25章核实架构与功能组合，在独立环境中固定引擎和checkpoint revision，记录启动配置与ready状态。
2. 定义图片来源、分辨率/视觉token、文本和输出长度分布，包含新图/重复图；固定tokenizer、模板和质量协议。先完成单请求及错图/多图顺序验证。
3. 用到达计划按总时间发起请求；别将同步等待响应的for循环称为开放环。记录计划到达、实际发送、客户端排队和服务器返回，确认负载发生器未饱和。
4. 固定一个配置，逐档提高offer rate，报告成功率、TTFT p50/p95、交付TPOT、完成吞吐与goodput，并注明缓存冷/热状态和整个统计窗口。参数调整一次改一项。
5. 在事先定义的成功率、SLO和质量约束下选择配置；“未找到满足约束的配置”也是有效结论。保持任务预算相同，再比较缓存/并发/视觉预算等改变的作用。

官方`vllm bench serve`也可作交叉检查，但其到达过程、字段、单位和TPOT定义须按安装版本对齐。查阅时CLI的goodput阈值使用毫秒，request-rate与max-concurrency控制不同层；基础骨架使用秒且只生成确定性计划。没有核对这些差异时，不要要求两个工具数字完全相同。

## 提示

<details><summary>流式与统计提示</summary>

先把UTF8字节边界和SSE空行边界分开处理。完成一帧不等于完成一个token。
边读边记录文本到达时间，不要先read全部响应再回填TTFT。
总窗口由压测协议定义，不能取每条请求耗时的平均数作吞吐分母。
超时、HTTP失败、零输出与无效时间保留计数；成功率和成功子集分位数一起报告。

</details>

## 加分项与常见坑

增加CRLF、多行data、usage/finish事件、断流与网络超时处理；加入Poisson到达、有限并发、客户端排队指标及分辨率分组。以上未由基础评分完整覆盖。

常见坑：缓冲完整响应后才记首token；首role事件当TTFT；以帧数当token数；把所有成功响应都计good；把毫秒阈值当秒；删除失败记录；缓存命中率变化却不记录；缩短输出/减少分辨率后仍声称同任务加速。

一手依据：[vLLM bench serve](https://docs.vllm.ai/en/latest/cli/bench/serve/)、[DistServe论文](https://arxiv.org/abs/2401.09670)、[WHATWG事件流解析标准](https://html.spec.whatwg.org/multipage/server-sent-events.html#parsing-an-event-stream)，查阅2026-10-13。fixture与SSE子集规则由本书明确设计，未复现论文性能。
