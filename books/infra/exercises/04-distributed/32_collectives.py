"""两进程集合通信：NCCL 双 GPU 或 CPU/Gloo，语义对照与计时。"""
from datetime import timedelta
import os
import socket
import statistics
import subprocess
import sys
import torch
import torch.distributed as dist


def worker(rank, port, backend):
    torch.set_num_threads(1)
    device = torch.device('cuda', rank) if backend=='nccl' else torch.device('cpu')
    if backend=='nccl':
        torch.cuda.set_device(device)
    dist.init_process_group(backend, init_method=f'tcp://127.0.0.1:{port}',
                            rank=rank, world_size=2, timeout=timedelta(seconds=60))
    original = torch.arange(8, dtype=torch.float32, device=device)+rank*10
    actual = original.clone(); dist.all_reduce(actual)
    expected = 2*torch.arange(8, dtype=torch.float32, device=device)+10
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    shard = torch.empty(4, device=device)
    dist.reduce_scatter_tensor(shard, original)
    torch.testing.assert_close(shard, expected[rank*4:(rank+1)*4], rtol=0, atol=0)
    pieces = [torch.empty_like(shard) for _ in range(2)]
    dist.all_gather(pieces, shard)
    torch.testing.assert_close(torch.cat(pieces), actual, rtol=0, atol=0)
    root = torch.full((4,), rank+1.0, device=device)
    dist.broadcast(root, src=1)
    torch.testing.assert_close(root, torch.full_like(root, 2), rtol=0, atol=0)
    sent = torch.tensor([rank*10, rank*10+1], dtype=torch.float32, device=device)
    received = torch.empty_like(sent); dist.all_to_all_single(received, sent)
    torch.testing.assert_close(received, torch.tensor([rank, 10+rank], dtype=torch.float32, device=device), rtol=0, atol=0)
    if rank==0:
        print('SUM AllReduce == ReduceScatter + AllGather; rank-ordered shards, Broadcast and AllToAll passed', flush=True)
    if backend=='nccl':
        if rank==0:
            print(f'GPU={torch.cuda.get_device_name(device)}, NCCL={torch.cuda.nccl.version()}', flush=True)
        for byte_count in (1024, 1024**2, 32*1024**2):
            payload = torch.zeros(byte_count//4, device=device)
            for _ in range(5): dist.all_reduce(payload)
            samples = []
            for _ in range(5):
                dist.barrier(); torch.cuda.synchronize()
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(20): dist.all_reduce(payload)
                end.record(); end.synchronize()
                samples.append(start.elapsed_time(end)/20)
            durations = torch.tensor(samples, device=device)
            dist.all_reduce(durations, op=dist.ReduceOp.MAX)
            median_ms = statistics.median(durations.cpu().tolist())
            if rank==0:
                alg = byte_count/(median_ms/1000)/1e9
                print(f'AllReduce {byte_count} bytes: median max-rank CUDA ms/op={median_ms:.4f}, alg_GB/s={alg:.3f}, bus_GB/s={alg:.3f}', flush=True)
    dist.destroy_process_group()


def main():
    if len(sys.argv)>1 and sys.argv[1]=='--worker':
        worker(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]); return
    backend = os.environ.get('INFRA_COLLECTIVE_BACKEND', 'nccl' if torch.cuda.device_count()>=2 else 'gloo')
    if backend not in ('nccl', 'gloo'):
        raise ValueError('backend must be nccl or gloo')
    if backend=='nccl' and torch.cuda.device_count()<2:
        raise RuntimeError('NCCL requires two visible GPUs')
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0)); port=probe.getsockname()[1]
    print(f'torch={torch.__version__}, backend={backend}, ranks=2', flush=True)
    children = [subprocess.Popen([sys.executable, __file__, '--worker', str(rank), str(port), backend]) for rank in range(2)]
    statuses=[child.wait() for child in children]
    if statuses!=[0,0]: raise RuntimeError(f'worker exit={statuses}')
    print('No forced NCCL algorithm/protocol; measured path is not proof of Ring/Tree or NVLink use.')


if __name__=='__main__': main()
