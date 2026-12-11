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
