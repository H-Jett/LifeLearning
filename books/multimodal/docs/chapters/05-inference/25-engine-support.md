# 第25章 · 引擎支持：模型、接口和优化是三层契约

“引擎支持多模态”至少包含三件事：能加载该架构，能正确接收它的输入，能在指定功能组合下正确运行。支持某个语言骨干，不表示自动支持其视觉塔、grid、位置或chat template。

## 25.1 支持表只是部署入口

本章核对日期为2026-10-13。下面仅记录**官方文档声明**，不是本机部署成功列表；latest/main未固定发布版本，部署时需重新核对安装版本的表和源码。

| 入口 | 查阅时看到的证据 | 不能由此推出 |
|---|---|---|
| vLLM支持模型页 | 列出Qwen2.5-VL的架构与图像/视频输入，示例含3B checkpoint | 所有revision、量化和并行组合均支持 |
| SGLang多模态表及Vision API示例 | 列出Qwen-VL等家族，Vision示例使用Qwen2.5-VL-7B | 任意同家族checkpoint或功能组合已经验证 |
| 两者在线多模态接口说明 | 使用typed content中的text/image_url等输入 | tokenizer、预处理、调度和输出完全一致 |

先读checkpoint的`architectures/model_type`、processor、tokenizer与模板，再找引擎对应实现。特殊网格和位置接口需与模型匹配；不能把不受支持的视觉模块换成纯文本路径，然后将“没有报错”记为支持。

量化、TP、LoRA、prefix缓存、chunked prefill、CUDA Graph、视频、音频等功能应按组合验证。支持矩阵中的符号也有自己的图例，不要只看一行的勾号数量。

## 25.2 三条调用路径不要混用

```mermaid
flowchart LR
    O[离线引擎接口] --> P[引擎预处理和模型执行]
    H[在线typed content HTTP] --> R[服务路由与模板渲染]
    R --> P
    E[预计算embedding接口] --> C[严格shape与grid契约]
    C --> P
```

离线接口可以直接接受Python中的PIL图片或引擎定义的多模态对象。HTTP需要序列化，图片通常用URL或data URL。预计算embedding则绕过一部分处理，必须提供模型要求的hidden、grid和内容身份；不能把一个PIL对象直接塞进普通JSON，也不能把任意视觉向量叫该模型的embedding。

查阅时两者的Vision在线示例都使用`/v1/chat/completions`，消息的content是有序列表：`{"type":"text","text":...}`与`{"type":"image_url","image_url":{"url":...}}`。请求中的model应与实际服务名称一致。本文不讨论OpenAI托管接口，只讨论这些引擎的兼容传输形式。

模板渲染与placeholder插入由相应引擎/processor契约决定。vLLM在线说明不要求用户再手工拼图像占位；离线原始prompt接口则要按对应示例检查。不能把两条路径的处理各做一次，导致重复占位。

## 25.3 图片数量限制与token预算不同

“最多2张图”只限制个数，不限制每张图的视觉token。还要控制resize、crop、帧采样和总序列长度，保证输入加输出容量足够。请求base64编码也有传输体积，远程URL还引入读取时间；相同model输入限制不等于相同HTTP字节限制。

SGLang Vision示例说明多图及图文交错还依赖模型支持。顺序应传递到模板与模态映射，不能客户端按类型重新排序。视频文件输入与“按若干图片传帧”也可能使用不同的时间/位置处理，必须逐路径验证。

## 25.4 真机：本地协议探针

当前环境没有安装vLLM/SGLang，所以本章不伪装成引擎推理复现。练习用标准库在loopback启动一个有限请求HTTP探针，真实发送5个请求、base64解码并用Pillow读取PNG：

| 请求 | 实际HTTP状态 | 验证 |
|---|---:|---|
| text后image_url | 200 | 顺序保留，图片16×16、首像素[200,40,10] |
| image_url后text | 200 | 反向顺序保留，像素不变 |
| 两张图 | 400 | 违反**探针自己**的一图限制 |
| 错误base64 | 400 | 确认是无效编码 |
| 将image_url类型写成image | 400 | 不符合探针typed content子集 |

响应是解析报告，明确`inference_executed=False`，不是模型的chat completion。状态码和限制属于本书探针，不代表两引擎的完整schema或错误码。它没有tokenizer、模型、streaming和调度，也没有证明图片参与答案生成。处理固定请求数后线程正常返回并关闭socket，不留下常驻服务。

这一层通过后，真实引擎还需验证渲染后的输入、视觉token、实际模型输出及质量。例如同问题换关键图像时应观察与任务相符的变化；如果模型在一组题中都回答相同，不能只凭200响应证明多模态链路正确。

## 25.5 真正部署时如何留下可复现证据

记录引擎版本/构建、checkpoint revision、processor/模板、dtype、attention后端与启动参数。下面是根据官方入口写的**未运行启动示意**，仅在已安装并核对版本的独立环境中使用；固定模型与预算后再调整并发：

```bash
export MM_VLM=Qwen/Qwen2.5-VL-7B-Instruct
vllm serve "$MM_VLM" --host 127.0.0.1 --port 8000
```

另一种服务入口，分别运行，不是将两命令串成同一部署：

```bash
python -m sglang.launch_server --model-path "$MM_VLM" --host 127.0.0.1 --port 30000
```

它们不是本章已测命令，也没有保证当前硬件容量。以安装版本的help、支持文档和启动日志确定预算参数；服务ready后先做一张图的完整请求，再测多图、错误输入、不同分辨率、缓存及并发。最后按第23–24章拆时间、按固定质量协议验收，不能把本地探针速度当引擎吞吐。

## 25.6 思考题

1. 架构在支持表里，为什么还要验证功能组合？
2. HTTP请求200并返回文本，为什么还不证明模型用到了图像？
3. 为什么“一图限制”不能直接当作视觉token预算？

> 📖 **参考答案**：[Q1](../../qa/25-engine-support-qa.md#q1) · [Q2](../../qa/25-engine-support-qa.md#q2) · [Q3](../../qa/25-engine-support-qa.md#q3)

## 25.7 参考资料

查阅日期：2026-10-13；仅以官方文档为支持声明，不报引擎性能或排名。

- [vLLM支持模型](https://docs.vllm.ai/en/latest/models/supported_models/)与[多模态输入](https://docs.vllm.ai/en/latest/features/multimodal_inputs/)：架构列表、在线/离线形式与模板边界。
- [SGLang官方多模态表源码](https://github.com/sgl-project/sglang/blob/main/docs/docs/supported-models/multimodal_language_models.mdx)与[Vision API源码](https://github.com/sgl-project/sglang/blob/main/docs/docs/basic_usage/openai_api_vision.mdx)：查阅时的模型和请求示例；使用源码链接避免旧站点路径迁移影响。

## 附录：代码与真实输出

<!-- CODE:exercises/05-inference/25_engine_contracts.py START -->
```python
"""真实loopback HTTP协议探针：不是vLLM/SGLang，也没有模型生成。"""
import base64
import copy
import io
import json
import threading
from http.server import HTTPServer,BaseHTTPRequestHandler
from urllib.request import Request,urlopen
from urllib.error import HTTPError
from PIL import Image


def validate(payload):
    # 本探针自定义严格子集；不代表引擎的完整schema或错误码。
    if payload.get('model')!='protocol-probe': raise ValueError('unknown model')
    messages=payload.get('messages')
    if not isinstance(messages,list) or len(messages)!=1 or messages[0].get('role')!='user':
        raise ValueError('one user message required')
    content=messages[0].get('content')
    if not isinstance(content,list): raise ValueError('typed content list required')
    order=[]; images=[]; text=[]
    for part in content:
        kind=part.get('type'); order.append(kind)
        if kind=='text':
            if not isinstance(part.get('text'),str): raise ValueError('text must be string')
            text.append(part['text'])
        elif kind=='image_url':
            url=part.get('image_url',{}).get('url','')
            if not url.startswith('data:image/png;base64,'): raise ValueError('only inline PNG supported')
            raw=base64.b64decode(url.split(',',1)[1],validate=True)
            with Image.open(io.BytesIO(raw)) as image:
                image.load(); images.append({'size':list(image.size),'mode':image.mode,'pixel':list(image.convert('RGB').getpixel((0,0)))})
        else: raise ValueError('unsupported content type')
    if len(images)!=1: raise ValueError('exactly one image required by probe policy')
    return {'order':order,'texts':text,'images':images,'inference_executed':False}


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    def do_POST(self):
        try:
            if self.path!='/v1/chat/completions': raise ValueError('unsupported route')
            length=int(self.headers.get('Content-Length','0'))
            result=validate(json.loads(self.rfile.read(length))); status=200
        except (ValueError,KeyError,TypeError,OSError) as error:
            result={'error':str(error),'inference_executed':False}; status=400
        body=json.dumps(result,ensure_ascii=False).encode()
        self.send_response(status); self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(body))); self.end_headers(); self.wfile.write(body)


def main():
    blob=io.BytesIO(); Image.new('RGB',(16,16),(200,40,10)).save(blob,format='PNG')
    url='data:image/png;base64,'+base64.b64encode(blob.getvalue()).decode()
    good={'model':'protocol-probe','messages':[{'role':'user','content':[
        {'type':'text','text':'读取图片后的问题'}, {'type':'image_url','image_url':{'url':url}}]}]}
    cases=[('valid text then image',good,200)]
    reversed_order=copy.deepcopy(good); reversed_order['messages'][0]['content'].reverse()
    cases.append(('valid image then text',reversed_order,200))
    duplicated=copy.deepcopy(good); duplicated['messages'][0]['content'].append(duplicated['messages'][0]['content'][1])
    cases.append(('two images violates probe limit',duplicated,400))
    invalid=copy.deepcopy(good); invalid['messages'][0]['content'][1]['image_url']['url']='data:image/png;base64,%%%'
    cases.append(('malformed base64',invalid,400))
    typo=copy.deepcopy(good); typo['messages'][0]['content'][1]['type']='image'
    cases.append(('wrong type in probe schema',typo,400))
    server=HTTPServer(('127.0.0.1',0),Handler); server.timeout=3
    def serve():
        # 处理固定数量请求后自然返回，不留下常驻服务。
        for _ in cases: server.handle_request()
    thread=threading.Thread(target=serve); thread.start()
    try:
        for name,payload,expected in cases:
            request=Request(f'http://127.0.0.1:{server.server_port}/v1/chat/completions',
                            data=json.dumps(payload,ensure_ascii=False).encode(),headers={'Content-Type':'application/json'})
            try:
                with urlopen(request,timeout=3) as response: status=response.status; result=json.load(response)
            except HTTPError as error:
                with error: status=error.code; result=json.load(error)
            assert status==expected and result['inference_executed'] is False
            if status==200:
                assert result['images'][0]['pixel']==[200,40,10] and result['images'][0]['size']==[16,16]
            print(f'{name}: actual HTTP status={status}, parsed_result={result}')
    finally:
        thread.join(); server.server_close()
    print('真实发送5个loopback HTTP请求并解码PNG；协议探针没有tokenizer、模型、streaming、调度或引擎支持验证。')
    print('此环境未安装vLLM/SGLang；官方文档支持项与本地HTTP验证必须分开报告。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/05-inference/25_engine_contracts.py END -->

<!-- OUTPUT:exercises/05-inference/outputs/25_engine_contracts.txt START -->
```text
valid text then image: actual HTTP status=200, parsed_result={'order': ['text', 'image_url'], 'texts': ['读取图片后的问题'], 'images': [{'size': [16, 16], 'mode': 'RGB', 'pixel': [200, 40, 10]}], 'inference_executed': False}
valid image then text: actual HTTP status=200, parsed_result={'order': ['image_url', 'text'], 'texts': ['读取图片后的问题'], 'images': [{'size': [16, 16], 'mode': 'RGB', 'pixel': [200, 40, 10]}], 'inference_executed': False}
two images violates probe limit: actual HTTP status=400, parsed_result={'error': 'exactly one image required by probe policy', 'inference_executed': False}
malformed base64: actual HTTP status=400, parsed_result={'error': 'Only base64 data is allowed', 'inference_executed': False}
wrong type in probe schema: actual HTTP status=400, parsed_result={'error': 'unsupported content type', 'inference_executed': False}
真实发送5个loopback HTTP请求并解码PNG；协议探针没有tokenizer、模型、streaming、调度或引擎支持验证。
此环境未安装vLLM/SGLang；官方文档支持项与本地HTTP验证必须分开报告。
```
<!-- OUTPUT:exercises/05-inference/outputs/25_engine_contracts.txt END -->
