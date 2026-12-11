"""实际 torchrun 单节点双 CPU worker，控制注入晚到并观察等待。

worker 正常退出，不注入故障、不触发重启、不部署集群服务。
"""
from datetime import timedelta
import os
import subprocess
import sys
import time
import torch
import torch.distributed as dist


def worker():
    rank=int(os.environ['RANK']); local=int(os.environ['LOCAL_RANK'])
    world=int(os.environ['WORLD_SIZE']); local_world=int(os.environ['LOCAL_WORLD_SIZE'])
    assert world==2 and local_world==2 and rank==local
    torch.set_num_threads(1)
    dist.init_process_group('gloo',timeout=timedelta(seconds=30))
    identities=[None]*world
    dist.all_gather_object(identities,{'rank':rank,'local_rank':local,'world':world})
    if rank==0: print(f'torchrun assigned identities={identities}',flush=True)
    for injected in (False,True):
        dist.barrier()
        begin=time.perf_counter()
        if injected and rank==1: time.sleep(0.03)
        ready=time.perf_counter()
        payload=torch.tensor(float(rank+1))
        collective_begin=time.perf_counter()
        dist.all_reduce(payload)
        complete=time.perf_counter()
        assert payload.item()==3.0
        record={'rank':rank,'work_ms':(ready-begin)*1000,'allreduce_call_ms':(complete-collective_begin)*1000,
                'phase_ms':(complete-begin)*1000}
        records=[None]*world; dist.all_gather_object(records,record)
        if rank==0:
            print(f'injected_rank1_delay={injected}',flush=True)
            for row in records:
                print(f'  rank={row["rank"]}: work_ms={row["work_ms"]:.3f}, allreduce_call_ms={row["allreduce_call_ms"]:.3f}, phase_ms={row["phase_ms"]:.3f}',flush=True)
    dist.destroy_process_group()


def main():
    if '--worker' in sys.argv:
        worker(); return
    print(f'torch={torch.__version__}; launch torch.distributed.run --standalone, nodes=1, workers=2, backend=gloo',flush=True)
    child=subprocess.Popen([sys.executable,'-m','torch.distributed.run','--standalone','--nnodes=1',
                            '--nproc-per-node=2','--max-restarts=0',__file__,'--worker'])
    status=child.wait()
    if status!=0: raise RuntimeError(f'torchrun exit={status}')
    print('真实单机启动/环境/归约检查通过；30ms注入仅解释等待，不是网络性能或故障恢复测试。')


if __name__=='__main__': main()
