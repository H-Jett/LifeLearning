"""评分器：独立指标fixture与真实有限HTTP/SSE stub；不运行vLLM。"""
import argparse
import copy
import importlib.util
import json
import math
from pathlib import Path
import sys
import threading
import time
from http.server import HTTPServer,BaseHTTPRequestHandler
import numpy as np


def load(path):
    spec=importlib.util.spec_from_file_location('reader_bench',path)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module


def check_parser(reader):
    frames=[{'choices':[{'delta':{'role':'assistant'}}]},
            {'choices':[{'delta':{'content':'红色'}}]},
            {'choices':[{'delta':{'content':' 正方形'}}]},
            {'choices':[{'delta':{},'finish_reason':'stop'}]}]
    wire=(''.join('data: '+json.dumps(f,ensure_ascii=False)+'\n\n' for f in frames)+'data: [DONE]\n\n').encode()
    for width in [1,2,7,len(wire)]:
        result=reader.parse_sse([wire[i:i+width] for i in range(0,len(wire),width)])
        assert result==['红色',' 正方形']
    try: reader.parse_sse([b'data: {bad}\n\n'])
    except ValueError: pass
    else: raise AssertionError('bad JSON must fail')


def fixtures():
    records=[]
    for n,ttft,decode in [(3,.1,.08),(2,.3,.02),(3,.1,.3),(1,.1,0.)]:
        records.append({'success':True,'output_tokens':n,'ttft':ttft,'decode_seconds':decode,'latency':ttft+decode})
    records.append({'success':False,'output_tokens':0,'ttft':None,'decode_seconds':None,'latency':None})
    records.append({'success':True,'output_tokens':0,'ttft':None,'decode_seconds':None,'latency':.2})
    return records


def check_metrics(reader):
    records=fixtures(); saved=copy.deepcopy(records); got=reader.summarize(records,2.,.2,.05)
    expected={'requests':6,'completed':4,'failed':2,'good':2,'goodput':1.,'output_tokens_per_second':4.5,
              'p95_ttft':float(np.quantile([.1,.3,.1,.1],.95,method='linear'))}
    for key,value in expected.items(): assert math.isclose(got[key],value,rel_tol=1e-10,abs_tol=1e-10),(key,got,value)
    assert records==saved
    bad=records+[{**records[0],'ttft':float('nan')}]
    assert reader.summarize(bad,2.,.2,.05)['failed']==3
    empty=reader.summarize([],2.,.2,.05)
    assert empty['goodput']==0 and empty['p95_ttft'] is None
    try: reader.summarize(records,0.,.2,.05)
    except ValueError: pass
    else: raise AssertionError('window must be positive')


def check_schedule(reader):
    assert reader.arrival_schedule(4.,5)==[0.,.25,.5,.75,1.]
    assert reader.arrival_schedule(1.,0)==[]
    for rate,count in [(0,3),(-1,3),(float('inf'),3),(2,-1)]:
        try: reader.arrival_schedule(rate,count)
        except ValueError: pass
        else: raise AssertionError('invalid schedule accepted')


class Stub(BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    def do_POST(self):
        payload=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if payload.get('fail'):
            self.send_response(400); self.send_header('Content-Length','0'); self.end_headers(); return
        self.send_response(200); self.send_header('Content-Type','text/event-stream'); self.end_headers()
        # 合成内容与人为暂停，仅验收客户端流式读取，不是模型推理或性能数据。
        for delta in [{'role':'assistant'},{'content':'red'},{'content':' square'},{}]:
            frame=('data: '+json.dumps({'choices':[{'delta':delta}]})+'\n\n').encode()
            self.wfile.write(frame); self.wfile.flush(); time.sleep(.04)
        self.wfile.write(b'data: [DONE]\n\n'); self.wfile.flush()


def check_client(reader):
    server=HTTPServer(('127.0.0.1',0),Stub); server.timeout=3
    def serve():
        for _ in range(2): server.handle_request()
    thread=threading.Thread(target=serve); thread.start()
    try:
        url=f'http://127.0.0.1:{server.server_port}/v1/chat/completions'
        result=reader.stream_request(url,{'model':'synthetic-stub'},lambda text:len(text.split()),timeout=3.)
        bad=reader.stream_request(url,{'fail':True},lambda text:len(text.split()),timeout=3.)
        assert result['success'] and result['text']=='red square' and result['output_tokens']==2
        assert 0<=result['ttft']<=result['latency'] and result['decode_seconds']>=.02
        assert result['latency']-result['ttft']-result['decode_seconds']>=.02
        assert not bad['success'] and bad['output_tokens']==0 and bad['text']==''
        print('    actual HTTP/SSE stub: text/red square, token_count=2, first/last/completion separately observed; injected delays are not model performance')
    finally:
        thread.join(); server.server_close()


def score(reader):
    total=0
    for name,check in [('SSE fragments/UTF8',check_parser),('metrics/SLO/failures',check_metrics),
                        ('open-loop schedule',check_schedule),('real streaming HTTP',check_client)]:
        try: check(reader)
        except Exception as error: print(f'❌ {name}: {type(error).__name__}: {error}')
        else: total+=25; print(f'✅ {name}: 25/25')
    print(f'Score: {total}/100'); return 0 if total==100 else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--solution',default=str(Path(__file__).with_name('bench.py')))
    args=parser.parse_args(); sys.exit(score(load(args.solution)))
