#!/usr/bin/env python
"""第 26 章：两个真实 CPU/Gloo 进程的 DDP 梯度与全局 batch 对照。

不使用 NCCL/GPU，不测多机扩展性；子进程正常退出，不主动终止进程。
"""
from datetime import timedelta
import socket
import subprocess
import sys
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


def worker(rank,port):
    torch.set_num_threads(1)
    dist.init_process_group("gloo",init_method=f"tcp://127.0.0.1:{port}",
                            rank=rank,world_size=2,timeout=timedelta(seconds=30))
    x=torch.tensor([[1.,2.],[2.,1.],[-1.,1.],[1.,-2.]])
    target=torch.tensor([[1.],[0.],[0.5],[-1.]])
    for sizes,weighted in [([2,2],False),([1,3],False),([1,3],True)]:
        torch.manual_seed(26)
        model=torch.nn.Linear(2,1,bias=False)
        truth=torch.nn.Linear(2,1,bias=False)
        truth.load_state_dict(model.state_dict())
        ddp=DDP(model)
        begin=sum(sizes[:rank]); end=begin+sizes[rank]
        loss=(ddp(x[begin:end])-target[begin:end]).square().mean()
        if weighted: loss=loss*(2*sizes[rank]/sum(sizes))
        loss.backward()
        global_loss=(truth(x)-target).square().mean()
        global_loss.backward()
        error=(model.weight.grad-truth.weight.grad).abs().max().item()
        if sizes==[2,2] or weighted:
            torch.testing.assert_close(model.weight.grad,truth.weight.grad,rtol=1e-6,atol=1e-6)
            torch.optim.SGD(model.parameters(),lr=0.1).step()
            torch.optim.SGD(truth.parameters(),lr=0.1).step()
            torch.testing.assert_close(model.weight,truth.weight,rtol=1e-6,atol=1e-6)
        else:
            assert error>0.01
        gathered=[torch.empty_like(model.weight) for _ in range(2)]
        dist.all_gather(gathered,model.weight.detach())
        torch.testing.assert_close(gathered[0],gathered[1],rtol=0,atol=0)
        if rank==0:
            print(f"sizes={sizes}, weighted={weighted}: grad_max_error_vs_global={error:.3e}; ranks agree",flush=True)
    dist.destroy_process_group()


def main():
    if len(sys.argv)>1 and sys.argv[1]=="--worker":
        worker(int(sys.argv[2]),int(sys.argv[3])); return
    with socket.socket() as probe:
        probe.bind(("127.0.0.1",0)); port=probe.getsockname()[1]
    print(f"torch={torch.__version__}, backend=gloo, device=CPU, ranks=2",flush=True)
    children=[subprocess.Popen([sys.executable,__file__,"--worker",str(rank),str(port)]) for rank in range(2)]
    statuses=[child.wait() for child in children]
    if statuses!=[0,0]: raise RuntimeError(f"worker 退出码={statuses}")
    print("真实 DDP：等样本数对齐；不等样本数的未经加权均值不对齐；加权后梯度与一步更新对齐。")
    print("CPU/Gloo 功能实验不是 GPU/NCCL、吞吐或收敛评测。")


if __name__=="__main__": main()
