"""真实2进程CPU/Gloo DDP：变长视觉特征、冻结与全局监督量归约。"""
import copy
import socket
from datetime import timedelta
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP


class ThreePart(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision=nn.Linear(6,8)
        self.connector=nn.Linear(8,12)
        self.language=nn.Linear(12,5)
        self.vision.requires_grad_(False)

    def forward(self,x):
        h=self.connector(self.vision(x).tanh()).tanh()
        # 因果平均读取视觉前缀，非Transformer或完整图像VLM。
        context=h.cumsum(0)/torch.arange(1,len(h)+1,dtype=h.dtype)[:,None]
        return self.language(h+context)


def sample(rank):
    n,answers=[(4,2),(11,5)][rank]
    g=torch.Generator().manual_seed(190+rank)
    x=torch.randn(n,6,generator=g,dtype=torch.float64)
    y=torch.full((n,),-100); y[-answers:]=torch.randint(0,5,(answers,),generator=g)
    return x,y,answers


def worker(rank,port):
    torch.set_num_threads(1); torch.manual_seed(19)
    dist.init_process_group('gloo',init_method=f'tcp://127.0.0.1:{port}',rank=rank,
                            world_size=2,timeout=timedelta(seconds=60))
    try:
        module=ThreePart().double(); reference=copy.deepcopy(module)
        frozen=module.vision.weight.detach().clone()
        ddp=DDP(module); x,y,count=sample(rank)
        global_count=torch.tensor(float(count),dtype=torch.float64)
        dist.all_reduce(global_count)
        local_sum=F.cross_entropy(ddp(x),y,ignore_index=-100,reduction='sum')
        (2*local_sum/global_count).backward()
        ref_sum=sum(F.cross_entropy(reference(sample(r)[0]),sample(r)[1],
                                   ignore_index=-100,reduction='sum') for r in range(2))
        (ref_sum/7).backward()
        err=max((p.grad-q.grad).abs().max().item() for p,q in zip(module.parameters(),reference.parameters()) if p.requires_grad)
        assert err<1e-12 and all(p.grad is None for p in module.vision.parameters())
        torch.optim.SGD((p for p in module.parameters() if p.requires_grad),lr=.1).step()
        torch.optim.SGD((p for p in reference.parameters() if p.requires_grad),lr=.1).step()
        update_err=max((p-q).abs().max().item() for p,q in zip(module.parameters(),reference.parameters()))
        assert update_err<1e-12 and torch.equal(frozen,module.vision.weight)
        reports=[None,None]
        dist.all_gather_object(reports,{'rank':rank,'sequence':len(x),'targets':count,
                                      'gradient_error':err,'SGD_error':update_err})
        if rank==0:
            print(f'actual backend=gloo, world_size=2, CPU float64, global_targets={int(global_count.item())}',flush=True)
            for report in reports: print(report,flush=True)
            print(f'frozen_visual_parameters={sum(p.numel() for p in module.vision.parameters())}, trainable_parameters={sum(p.numel() for p in module.parameters() if p.requires_grad)}; frozen_weight_unchanged=True',flush=True)
    finally:
        dist.destroy_process_group()


def partition_algebra():
    torch.manual_seed(19)
    x=torch.randn(7,6,dtype=torch.float64,requires_grad=True)
    w=torch.randn(10,6,dtype=torch.float64,requires_grad=True)
    ref=x@w.T
    column=torch.cat([x@part.T for part in w.chunk(2,0)],-1)
    row=sum(part@weight.T for part,weight in zip(x.chunk(2,-1),w.chunk(2,-1)))
    grad_ref=torch.autograd.grad(ref.square().sum(),(x,w),retain_graph=True)
    grad_part=torch.autograd.grad(row.square().sum(),(x,w))
    err=max((a-b).abs().max().item() for a,b in zip(grad_ref,grad_part))
    assert (column-ref).abs().max()<1e-12 and (row-ref).abs().max()<1e-12 and err<1e-10
    print(f'SINGLE-PROCESS linear partition algebra: column_error={(column-ref).abs().max().item():.3e}, row_error={(row-ref).abs().max().item():.3e}, row_gradient_error={err:.3e}')


def main():
    print(f'torch={torch.__version__}; input=synthetic patch features, no images/checkpoints',flush=True)
    with socket.socket() as listener:
        listener.bind(('127.0.0.1',0)); port=listener.getsockname()[1]
    context=mp.get_context('spawn')
    processes=[context.Process(target=worker,args=(rank,port)) for rank in range(2)]
    for process in processes: process.start()
    for process in processes: process.join()
    assert all(process.exitcode==0 for process in processes),'worker failed'
    partition_algebra()
    print('没有GPU/NCCL性能、FSDP/TP/PP/CP/SP/MoE复现；线性分片仅为单进程代数验证。')


if __name__=='__main__': main()
