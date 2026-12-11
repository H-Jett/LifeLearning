"""项目4骨架：HTTP流式采集与SLO指标。参考实现不入库。"""


def parse_sse(chunks):
    """任意分割的UTF8 bytes chunks -> 非空choices[0].delta.content列表。

    SSE数据帧以空行结束，每帧单个data: JSON；role/空content忽略，
    data: [DONE]停止；坏JSON抛ValueError。不假定一个chunk是一帧或token。
    """
    raise NotImplementedError('TODO: incremental SSE parsing')


def summarize(records,window_seconds,ttft_slo,tpot_slo):
    """records含success、output_tokens、ttft、decode_seconds、latency。

    成功且tokens>=1、三个时间均有限非负才记completed，否则记failed。
    TPOT定义为last_content_time-first_content_time除(tokens-1)，即decode_seconds/(tokens-1)。
    单token不检查TPOT。good要求TTFT/TPOT不超过SLO。
    返回requests/completed/failed/good/goodput/output_tokens_per_second/p95_ttft。
    p95用成功记录TTFT的线性插值；无成功为None。窗口必须正数。
    """
    raise NotImplementedError('TODO: metrics and denominator')


def arrival_schedule(rate,count):
    """有限正rate、非负整数count -> 确定性开放环相对到达时间[i/rate]。

    只生成计划，不启动请求；rate非正/非有限、count负值时抛ValueError。
    这不是Poisson采样，也不是等待完成后再发的封闭环。
    """
    raise NotImplementedError('TODO: offered workload')


def stream_request(url,payload,token_count,timeout=5.):
    """真实POST JSON并逐帧读取SSE，返回summarize所需record外加text。

    用monotonic时间。ttft从发请求前到首次非空文本delta，decode_seconds从
    首次到最后非空文本delta；latency到响应完成。token_count(text)由调用方提供。
    不把帧数当token数。HTTP失败返回success=False、tokens=0、text=''、时间None。
    成功记录success=True；关闭HTTP响应资源。不得写入伪造延迟或用解析结束时间代替首文本时间。
    """
    raise NotImplementedError('TODO: streaming client')
