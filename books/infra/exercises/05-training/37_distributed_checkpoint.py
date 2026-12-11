"""两个 CPU/Gloo rank 实际保存 DTensor 分片，再以完整 CPU tensor 读取。

每次使用新目录并保留产物；不覆盖或清理已有 checkpoint。
"""
from datetime import timedelta
from pathlib import Path
import socket
import subprocess
import sys
import uuid
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Shard


def worker(rank,port,directory):
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method=f'tcp://127.0.0.1:{port}',
                            rank=rank,world_size=2,timeout=timedelta(seconds=60))
    mesh=DeviceMesh('cpu',[0,1])
    expected=torch.arange(rank*4,(rank+1)*4,dtype=torch.float32)+rank*100
    sharded=DTensor.from_local(expected.clone(),mesh,[Shard(0)],shape=torch.Size([8]),stride=(1,))
    state={'weight':sharded}
    dcp.save(state,checkpoint_id=directory)
    sharded.to_local().zero_()
    dcp.load(state,checkpoint_id=directory)
    torch.testing.assert_close(state['weight'].to_local(),expected,rtol=0,atol=0)
    print(f'rank={rank}: local shard restored exactly',flush=True)
    dist.destroy_process_group()


def main():
    if len(sys.argv)>1 and sys.argv[1]=='--worker':
        worker(int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]); return
    directory=Path('.exercise-artifacts')/'37-dcp'/uuid.uuid4().hex
    directory.mkdir(parents=True,exist_ok=False)
    with socket.socket() as probe:
        probe.bind(('127.0.0.1',0)); port=probe.getsockname()[1]
    print(f'torch={torch.__version__}; DCP save ranks=2, CPU DTensor Shard(0)',flush=True)
    children=[subprocess.Popen([sys.executable,__file__,'--worker',str(rank),str(port),str(directory)]) for rank in range(2)]
    statuses=[child.wait() for child in children]
    if statuses!=[0,0]: raise RuntimeError(f'worker exit={statuses}')
    # no_dist 完整张量作为不同布局的读取目标，实际读取两个保存分片。
    target={'weight':torch.empty(8)}
    dcp.load(target,checkpoint_id=str(directory),no_dist=True)
    expected=torch.tensor([0.,1.,2.,3.,104.,105.,106.,107.])
    torch.testing.assert_close(target['weight'],expected,rtol=0,atol=0)
    print(f'single-process full tensor restored={target["weight"].tolist()}')
    print('实际 DCP 分片保存/本地恢复/完整布局读取通过；非完整训练的弹性恢复。')
    print('产物保留在 .exercise-artifacts/37-dcp/ 的新子目录，不覆盖或清理旧产物。')


if __name__=='__main__': main()
