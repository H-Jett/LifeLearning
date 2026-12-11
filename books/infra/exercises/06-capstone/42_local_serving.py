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
