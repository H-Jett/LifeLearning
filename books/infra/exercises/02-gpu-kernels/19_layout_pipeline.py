#!/usr/bin/env python
"""第 19 章：CPU 布局枚举与双缓冲协议模型；不是 TMA/CuTe kernel。

可选 torch 仅报告真实 GPU 型号。模型验证 acquire/ready/release 与 generation，
不模拟 GPU 内存模型、barrier transaction bytes、真实异步完成或吞吐。
"""
from dataclasses import dataclass
import importlib.util


def layouts():
    rows,cols=3,4
    row_major=[r*cols+c for r in range(rows) for c in range(cols)]
    col_major=[r+c*rows for r in range(rows) for c in range(cols)]
    assert sorted(row_major)==sorted(col_major)==list(range(rows*cols))
    assert row_major!=col_major
    print("shape=(3,4), row-major stride=(4,1):",row_major)
    print("shape=(3,4), col-major stride=(1,3):",col_major)
    # 各个 (thread,value) 共同覆盖一个 8×8 教学 tile，非硬件 MMA fragment。
    mapping={(thread,value):thread+32*value for thread in range(32) for value in range(2)}
    assert set(mapping.values())==set(range(64))
    assert len(set(mapping.values()))==len(mapping)
    print("thread/value 教学映射：32 threads×2 values，无遗漏、无重复覆盖 64 elements")


@dataclass
class Slot:
    generation:int=0
    state:str="free"
    tile:int|None=None


class Pipeline:
    def __init__(self,stages):
        self.slots=[Slot() for _ in range(stages)]

    def acquire(self,tile):
        slot=self.slots[tile%len(self.slots)]
        generation=tile//len(self.slots)
        if slot.state!="free" or slot.generation!=generation:
            raise ValueError("slot 尚未释放或 generation 不匹配")
        slot.state,slot.tile="loading",tile

    def complete(self,tile):
        slot=self.slots[tile%len(self.slots)]
        if slot.state!="loading" or slot.tile!=tile:
            raise ValueError("错误 tile 的完成信号")
        slot.state="ready"

    def consume(self,tile):
        slot=self.slots[tile%len(self.slots)]
        if slot.state!="ready" or slot.tile!=tile:
            raise ValueError("尚未完成或旧 generation 的数据")
        slot.state="using"

    def release(self,tile):
        slot=self.slots[tile%len(self.slots)]
        if slot.state!="using" or slot.tile!=tile:
            raise ValueError("consumer 尚未完成")
        slot.state,slot.tile="free",None
        slot.generation+=1


def protocol():
    pipe=Pipeline(2)
    for tile in [0,1]:
        pipe.acquire(tile); pipe.complete(tile)
    for tile in range(6):
        slot=pipe.slots[tile%2]
        print(f"consume tile={tile} slot={tile%2} generation={slot.generation} phase={slot.generation%2}")
        pipe.consume(tile); pipe.release(tile)
        next_tile=tile+2
        if next_tile<6:
            pipe.acquire(next_tile); pipe.complete(next_tile)
    assert all(s.state=="free" and s.generation==3 for s in pipe.slots)
    invalid=Pipeline(2)
    invalid.acquire(0)
    for fn in [lambda:invalid.consume(0),lambda:invalid.acquire(2),lambda:invalid.release(0)]:
        try: fn()
        except ValueError: pass
        else: raise AssertionError("非法协议顺序必须被拒绝")
    print("未 ready 就读、覆盖未释放 slot、提前 release：模型全部拒绝")


def main():
    if importlib.util.find_spec("torch"):
        import torch
        if torch.cuda.is_available():
            print(f"GPU={torch.cuda.get_device_name(0)}, capability={torch.cuda.get_device_capability(0)}")
    print(f"cutlass Python module available={importlib.util.find_spec('cutlass') is not None}")
    layouts(); protocol()
    print("所有协议与布局验证在 CPU；没有执行 CuTe DSL/TMA，也没有测性能。")


if __name__=="__main__": main()
