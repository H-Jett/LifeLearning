# 第 42 章 本地推理服务综合项目：缓存、调度与图捕获一起验证

> 目标：实际通过HTTP调用GPU小attention模型，连接分页KV、连续入槽、固定地址Graph和INT8权重存储。

## 42.1 项目边界与独立真源

本项目是单层、单头、词表32、hidden16的随机attention，不是下载的LLM。
每个token的Q/K/V由embedding线性投影，最后一个query对当前完整前缀attention后产生logits。
没有位置编码、多层Transformer、训练质量或文本tokenizer。
这个受限模型仍允许检查“缓存是否等价于重新计算同一前缀”。

每次生成都用完整前缀重新算logits作真源，和缓存/Graph结果对照，再核对greedy token。
量化模式使用**同一量化权重反量化后的完整前缀计算**作真源，不能要求它天然等于原FP32模型。
该检查开销保留在执行中，因此本章没有用其响应时间报告优化速度。

## 42.2 把状态责任分开

```mermaid
flowchart LR
    H["POST /generate：一批请求"] --> Q["待入槽队列"] --> A["预算内分配页 / prefill"]
    A --> T["更新token、length、block table内容"] --> G["Graph replay / 当前token写KV"]
    G --> V["完整前缀logits核对"] --> O["greedy token"]
    O -->|"继续"| T
    O -->|"完成"| F["返回页 / 接纳下一请求"] --> A
```

HTTP接口接收一批请求，内部调度后返回全部结果。它不是跨多个客户端连接的在线到达调度，
没有streaming、取消、超时或生产服务协议。Python http.server用于本地教学接口。[3]
脚本只绑定loopback，完成两次测试请求后线程正常退出、关闭监听，不保留后台服务。

## 42.3 页表与真实KV

请求预算4个物理页、每页4个token。页表将逻辑位置映射为 `page_id*4+offset`，
实际GPU K/V张量在这些位置写入并通过页表读取。
本例在接纳时按已知最大context保守预留所需页，结束立即归还；
没有按decode逐页增长、共享前缀、COW或抢占重算。

为固定两个Graph槽位，各有一个独立dummy页，避免空槽写入活动请求页。
总GPU KV有6页，其中2页是dummy，实测payload3072 B；预算4页不能当全部实际存储。
前次请求留下的页内容无需全清零，但当前前缀必须写全，并按当前length屏蔽旧尾部。
每次请求结束与全部结束后的页归还均检查。

本代码先按页表gather再做普通tensor attention，**没有实现生产PagedAttention专用kernel**。
它验证分页映射与缓存生命周期，论文中的IO/吞吐改进不能当本章结果。[1]

## 42.4 Graph保存的是地址，动态值由内容更新

token、length、table和KV始终使用固定GPU存储；每tick用 `copy_` 更新内容，再replay。[2]
代码核对这些data_ptr始终不变。
shape固定为两个槽位、最大context16；未使用槽位映射dummy页，保留一个有效位置以避免全mask softmax。
长度变化不会改变Graph执行形状，但页表内容会改变逻辑读取。

prefill在Graph之外执行，本例只捕获decode。
捕获/预热、CPU调度、元数据搬运、同步取greedy结果也都有成本，不能称为“整个服务无CPU开销”。
有效地址、生命周期与读写依赖仍需正确，Graph不会修复错误页表。

## 42.5 INT8存储与INT8计算分开

QKV权重768个元素，FP32存储3072 B；对称per-tensor INT8存储768 B，另有4 B scale。
embedding和输出head仍FP32。
量化mode在decode内将QKV反量化到FP32再矩阵乘，Graph也会持有对应工作空间。
因此不能把权重存储减少写成全服务显存减少75%，更不能称为原生INT8 GEMM加速。

第18章强调的dtype、scale、真实计算路径仍适用。
本例四条greedy序列在两mode间均未变化，只是这四个随机输入的观测，没有模型质量结论。
量化模型与原模型的评价还需要真实数据分布、任务指标和性能检查。

## 42.6 实际HTTP与GPU结果

四个prompt长度3/5/2/4，最大新增token6/4/5/3，共18个输出token，最多两个活动槽位。

| HTTP模式 | decode ticks | 每步logit检查 | 最大logit绝对差 | peak请求页 |
|---|---:|---:|---:|---:|
| FP32 QKV | 9 | 18 | 4.470e−8 | 4 |
| INT8 QKV存储 | 9 | 18 | 2.235e−8 | 4 |

两次HTTP响应的每请求生成数量、greedy token、页归还和固定地址均通过。
同负载若固定两请求分组、等一组都完成才开始下一组，轮数模型为6+5=11；
实际连续入槽为9tick。它说明本次调度减少空槽等待轮数，不证明端到端加速11/9。
真实时间还受batch形状、prefill、控制与验证成本影响。

## 42.7 扩展到实际LLM服务时怎样验收

把模型替换为真实预训练模型，固定引擎/模型/量化版本和生成条件，先验证质量，再比较服务性能。
量化格式与执行backend、真实paged kernel、batch/token预算、Graph覆盖范围分别记录。
按第8章测TTFT/TPOT、吞吐、尾延迟及SLO内goodput，包含排队、prefill和decode的真实负载。
分别测基线和每个变更，最后测组合，不能相乘单项加速数字。

本章已经实现并检查上述小项目的机制路径；这段是生产扩展的验收路线，
没有实际vLLM/SGLang部署、LLM质量评价或生产SLO结果。

## 42.8 思考题

1. 为什么dummy页和保守预留也要计入资源说明？
2. INT8权重存储和Graph为什么不自动说明原生低精度加速？
3. 9tick对11轮的比较为什么不是服务吞吐倍率？

> 📖 **参考答案**：[Q1](../../qa/42-local-serving-qa.md#q1) · [Q2](../../qa/42-local-serving-qa.md#q2) · [Q3](../../qa/42-local-serving-qa.md#q3)

## 42.9 一手资料

查阅日期：2026-10-12。

1. [PagedAttention论文](https://arxiv.org/abs/2309.06180)：分页KV与生产kernel设计，非本项目性能复现。
2. [PyTorch2.8 CUDA Graph](https://docs.pytorch.org/docs/2.8/notes/cuda.html#cuda-graphs)：固定地址与replay，和实验的指针检查交叉核对。
3. [Python3.12 http.server](https://docs.python.org/3.12/library/http.server.html)：本地HTTP处理接口。

## 42.10 附录：代码与真实输出

在本书目录运行 `python scripts/run_exercises.py 42`，需要CUDA和本机loopback访问，无模型下载。
程序自动调用两种模式并正常结束，无需手工终止服务。

<!-- CODE:exercises/06-capstone/42_local_serving.py START -->
```python
"""本地有限 HTTP 实战：随机小 attention、分页 KV、连续入槽、CUDA Graph。

INT8仅QKV权重存储，计算前反量化为FP32；不是生产LLM/PagedAttention kernel或性能压测。
"""
from http.server import BaseHTTPRequestHandler,HTTPServer
import json
import math
import threading
from urllib.request import Request,urlopen
import torch


class Engine:
    def __init__(self,quantized):
        self.quantized=quantized
        torch.manual_seed(42)
        self.embedding=torch.randn(32,16,device='cuda')*0.2
        weight=torch.randn(16,48,device='cuda')*0.2
        self.head=torch.randn(16,32,device='cuda')*0.2
        self.scale=weight.abs().max()/127
        self.weight=torch.round(weight/self.scale).clamp(-127,127).to(torch.int8) if quantized else weight
        self.block_size,self.max_length,self.pool_pages=4,16,4
        # 两个独立dummy页供空槽使用，不占请求页预算，但计入实际存储。
        self.keys=torch.zeros(6*4,16,device='cuda'); self.values=torch.zeros_like(self.keys)
        self.tokens=torch.zeros(2,dtype=torch.long,device='cuda')
        self.lengths=torch.ones(2,dtype=torch.long,device='cuda')
        self.table=torch.tensor([[4]*4,[5]*4],device='cuda')
        self.rows=torch.arange(2,device='cuda')
        self.positions=torch.arange(16,device='cuda')
        stream=torch.cuda.Stream(); stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3): self.decode()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph): self.output=self.decode()
        self.pointers=(self.tokens.data_ptr(),self.lengths.data_ptr(),self.table.data_ptr(),self.keys.data_ptr())

    def dequantized(self):
        return self.weight.float()*self.scale if self.quantized else self.weight

    def decode(self):
        q,k,v=(self.embedding[self.tokens]@self.dequantized()).split(16,dim=-1)
        position=self.lengths-1
        physical=self.table[self.rows,position//4]*4+position%4
        self.keys.index_copy_(0,physical,k); self.values.index_copy_(0,physical,v)
        indices=self.table[:,self.positions//4]*4+self.positions%4
        keys=self.keys[indices]; values=self.values[indices]
        scores=(q[:,None,:]*keys).sum(-1)/4
        scores=scores.masked_fill(self.positions[None,:]>=self.lengths[:,None],-torch.inf)
        attended=(scores.softmax(-1)[:,:,None]*values).sum(1)
        return attended@self.head

    def reference(self,tokens):
        source=torch.tensor(tokens,device='cuda')
        q,k,v=(self.embedding[source]@self.dequantized()).split(16,dim=-1)
        return ((q[-1:]@k.T/4).softmax(-1)@v@self.head)[0]

    def prefill(self,tokens,pages):
        source=torch.tensor(tokens,device='cuda')
        _,k,v=(self.embedding[source]@self.dequantized()).split(16,dim=-1)
        indices=torch.tensor([pages[i//4]*4+i%4 for i in range(len(tokens))],device='cuda')
        self.keys.index_copy_(0,indices,k); self.values.index_copy_(0,indices,v)

    @torch.no_grad()
    def generate(self,requests):
        if not 1<=len(requests)<=8: raise ValueError('request count must be 1..8')
        queue=[]
        for identifier,item in enumerate(requests):
            tokens=list(item['prompt']); new=int(item['max_new_tokens'])
            if not tokens or not 1<=new<=8 or len(tokens)+new-1>16: raise ValueError('invalid length')
            if any(not isinstance(token,int) or not 0<=token<32 for token in tokens): raise ValueError('invalid token')
            needed=math.ceil((len(tokens)+new-1)/4)
            if needed>self.pool_pages: raise ValueError('request exceeds page budget')
            queue.append({'id':identifier,'tokens':tokens,'new':new,'generated':[],'needed':needed})
        free=list(range(4)); slots=[None,None]; results=[None]*len(requests)
        ticks=0; peak=0; comparisons=0; max_error=0.0
        while queue or any(slots):
            for slot in range(2):
                if slots[slot] is None and queue and queue[0]['needed']<=len(free):
                    item=queue.pop(0); item['pages']=[free.pop() for _ in range(item['needed'])]
                    self.prefill(item['tokens'],item['pages']); slots[slot]=item
            if not any(slots): raise RuntimeError('no progress')
            peak=max(peak,4-len(free))
            token_values=[0,0]; lengths=[1,1]; table=[[4]*4,[5]*4]
            for slot,item in enumerate(slots):
                if item is not None:
                    token_values[slot]=item['tokens'][-1]; lengths[slot]=len(item['tokens'])
                    table[slot][:len(item['pages'])]=item['pages']
            self.tokens.copy_(torch.tensor(token_values,device='cuda'))
            self.lengths.copy_(torch.tensor(lengths,device='cuda'))
            self.table.copy_(torch.tensor(table,device='cuda'))
            self.graph.replay(); ticks+=1
            for slot,item in enumerate(slots):
                if item is None: continue
                expected=self.reference(item['tokens'])
                torch.testing.assert_close(self.output[slot],expected,rtol=1e-5,atol=1e-6)
                max_error=max(max_error,(self.output[slot]-expected).abs().max().item()); comparisons+=1
                token=int(self.output[slot].argmax().item())
                assert token==int(expected.argmax().item())
                item['tokens'].append(token); item['generated'].append(token)
                if len(item['generated'])==item['new']:
                    results[item['id']]=item['generated']; free.extend(item['pages']); slots[slot]=None
        assert sorted(free)==list(range(4))
        assert self.pointers==(self.tokens.data_ptr(),self.lengths.data_ptr(),self.table.data_ptr(),self.keys.data_ptr())
        return {'outputs':results,'decode_ticks':ticks,'peak_request_pages':peak,'logit_checks':comparisons,
                'max_logit_error':max_error,'qkv_storage_bytes':self.weight.numel()*self.weight.element_size(),
                'scale_bytes':4 if self.quantized else 0,'kv_pool_bytes':2*self.keys.numel()*self.keys.element_size()}


def main():
    if not torch.cuda.is_available(): raise RuntimeError('requires CUDA')
    torch.backends.cuda.matmul.allow_tf32=False
    engines={False:Engine(False),True:Engine(True)}
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def do_POST(self):
            try:
                payload=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                answer=engines[bool(payload['quantized'])].generate(payload['requests'])
                data=json.dumps(answer).encode(); self.send_response(200)
            except Exception as error:
                data=json.dumps({'error':str(error)}).encode(); self.send_response(500)
            self.send_header('Content-Type','application/json'); self.send_header('Content-Length',str(len(data)))
            self.end_headers(); self.wfile.write(data)
    workload=[{'prompt':prompt,'max_new_tokens':new} for prompt,new in
              [([1,2,3],6),([4,5,6,7,8],4),([2,9],5),([10,3,1,8],3)]]
    replies=[]
    with HTTPServer(('127.0.0.1',0),Handler) as server:
        def serve_two():
            for _ in range(2): server.handle_request()
        thread=threading.Thread(target=serve_two); thread.start()
        for quantized in (False,True):
            data=json.dumps({'quantized':quantized,'requests':workload}).encode()
            request=Request(f'http://127.0.0.1:{server.server_port}/generate',data=data,
                            headers={'Content-Type':'application/json'},method='POST')
            with urlopen(request) as response: replies.append(json.load(response))
        thread.join()  # 有限请求处理完后正常退出，不调用终止或shutdown。
    for quantized,reply in zip((False,True),replies):
        assert [len(row) for row in reply['outputs']]==[6,4,5,3]
        print(f'HTTP quantized={quantized}: generated=18, ticks={reply["decode_ticks"]}, peak_request_pages={reply["peak_request_pages"]}, '
              f'logit_checks={reply["logit_checks"]}, max_logit_error={reply["max_logit_error"]:.3e}')
        print(f'  QKV storage={reply["qkv_storage_bytes"]} B, scale={reply["scale_bytes"]} B, KV incl dummy pages={reply["kv_pool_bytes"]} B')
    differing=sum(a!=b for a,b in zip(replies[0]['outputs'],replies[1]['outputs']))
    print(f'greedy sequences differing between FP32 and INT8-storage models={differing}/4; no quality conclusion')
    print('fixed two-request batch groups require 11 modeled decode rounds; actual continuous admission used 9')
    print('loopback HTTP closed normally after two requests; all request pages returned; captured pointers stayed fixed')
    print('随机小单层attention；完整前缀逐步真源检查计入执行。无LLM质量、生产PagedAttention kernel或服务性能结论。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/06-capstone/42_local_serving.py END -->

<!-- OUTPUT:exercises/06-capstone/outputs/42_local_serving.txt START -->
```text
HTTP quantized=False: generated=18, ticks=9, peak_request_pages=4, logit_checks=18, max_logit_error=4.470e-08
  QKV storage=3072 B, scale=0 B, KV incl dummy pages=3072 B
HTTP quantized=True: generated=18, ticks=9, peak_request_pages=4, logit_checks=18, max_logit_error=2.235e-08
  QKV storage=768 B, scale=4 B, KV incl dummy pages=3072 B
greedy sequences differing between FP32 and INT8-storage models=0/4; no quality conclusion
fixed two-request batch groups require 11 modeled decode rounds; actual continuous admission used 9
loopback HTTP closed normally after two requests; all request pages returned; captured pointers stayed fixed
随机小单层attention；完整前缀逐步真源检查计入执行。无LLM质量、生产PagedAttention kernel或服务性能结论。
```
<!-- OUTPUT:exercises/06-capstone/outputs/42_local_serving.txt END -->
