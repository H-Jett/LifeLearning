#!/usr/bin/env python
"""第 24 章：block pool 引用计数与 COW 的 CPU 教学模型。

只存 token 列表，不存真实 KV；不执行 vLLM/SGLang，不模拟缓存淘汰或并发。
"""
from collections import Counter


class Pool:
    def __init__(self,count=4,size=4):
        self.size=size
        self.blocks={i:[] for i in range(count)}
        self.refs=Counter()
        self.requests={}
        self.free=list(range(count))

    def allocate(self,tokens):
        if len(tokens)>self.size: raise ValueError("超出 block 容量")
        if not self.free: raise ValueError("无空闲 block")
        index=self.free.pop(0)
        self.blocks[index]=list(tokens)
        return index

    def attach(self,request,block):
        if block in self.free: raise ValueError("不能引用空闲 block")
        self.requests.setdefault(request,[]).append(block)
        self.refs[block]+=1

    def append(self,request,token):
        block=self.requests[request][-1]
        if len(self.blocks[block])==self.size:
            block=self.allocate([])
            self.attach(request,block)
        elif self.refs[block]>1:
            # 先分配，成功后才转移引用，防止分配失败破坏旧状态。
            cloned=self.allocate(self.blocks[block])
            self.refs[block]-=1
            self.requests[request][-1]=cloned
            self.refs[cloned]=1
            block=cloned
        self.blocks[block].append(token)
        self.validate()

    def finish(self,request):
        for block in self.requests.pop(request):
            self.refs[block]-=1
            if self.refs[block]==0:
                self.blocks[block]=[]
                self.free.append(block)
        self.validate()

    def validate(self):
        actual=Counter(block for chain in self.requests.values() for block in chain)
        assert all(self.refs[i]==actual[i] for i in self.blocks)
        assert set(self.free)=={i for i in self.blocks if self.refs[i]==0}
        assert len(set(self.free))==len(self.free)
        assert all(len(tokens)<=self.size for tokens in self.blocks.values())


def main():
    p=Pool()
    shared=p.allocate([11,12])
    p.attach("A",shared); p.attach("B",shared); p.validate()
    print(f"共享 partial block: A={p.requests['A']} B={p.requests['B']} refs={p.refs[shared]}")
    p.append("A",13)
    assert p.blocks[p.requests['A'][0]]==[11,12,13]
    assert p.blocks[p.requests['B'][0]]==[11,12]
    print("A 追加后 COW：B 保持 [11,12]；A 得到独立 [11,12,13]")
    p.append("A",14); p.append("A",15)
    assert len(p.requests["A"])==2
    print("A 尾部满后分配新 block，block table 长度=2")
    p.finish("A")
    assert p.refs[shared]==1 and p.blocks[shared]==[11,12]
    print("A 完成：B 的共享 block 仍存活")
    p.finish("B")
    assert len(p.free)==4
    print("B 完成：全部 4 blocks 归还；引用计数账本闭合")
    # 满池分配失败必须显式报错。每分配后立即挂入引用表。
    for i in range(4):
        block=p.allocate([i]); p.attach(str(i),block)
    try: p.allocate([])
    except ValueError: print("满池分配显式拒绝，已有请求内容保持")
    else: raise AssertionError("不应分配成功")
    p.validate()
    print("CPU 模型只验证引用/COW/边界；与生产缓存 ownership、调度策略或性能不等价。")


if __name__=="__main__": main()
