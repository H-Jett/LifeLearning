"""双 GPU 实际 Megatron Core TP Linear 的前向、梯度与更新对照。"""
from datetime import timedelta
import os
import socket
import subprocess
import sys
import torch
import torch.distributed as dist


def worker(rank,port):
    import megatron.core as core
    from megatron.core import parallel_state
    from megatron.core.model_parallel_config import ModelParallelConfig
    from megatron.core.tensor_parallel import ColumnParallelLinear,RowParallelLinear
    torch.set_num_threads(1); torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32=False
    dist.init_process_group('nccl',init_method=f'tcp://127.0.0.1:{port}',
                            rank=rank,world_size=2,timeout=timedelta(seconds=60))
    parallel_state.initialize_model_parallel(tensor_model_parallel_size=2)
    torch.manual_seed(40)
    x0=torch.randn(5,4); w1=torch.randn(8,4); w2=torch.randn(3,8); target=torch.randn(5,3).cuda()
    config=ModelParallelConfig(tensor_model_parallel_size=2,use_cpu_initialization=True,
                               params_dtype=torch.float32,gradient_accumulation_fusion=False,
                               sequence_parallel=False)
    col=ColumnParallelLinear(4,8,config=config,init_method=torch.nn.init.normal_,bias=False,gather_output=False).cuda()
    row=RowParallelLinear(8,3,config=config,init_method=torch.nn.init.normal_,bias=False,
                          input_is_parallel=True,skip_bias_add=False).cuda()
    with torch.no_grad():
        col.weight.copy_(w1[rank*4:(rank+1)*4]); row.weight.copy_(w2[:,rank*4:(rank+1)*4])
    x=x0.cuda().requires_grad_(True); xr=x0.cuda().requires_grad_(True)
    ref1=w1.cuda().requires_grad_(True); ref2=w2.cuda().requires_grad_(True)
    hidden,_=col(x); output,_=row(torch.nn.functional.gelu(hidden))
    expected=torch.nn.functional.linear(torch.nn.functional.gelu(torch.nn.functional.linear(xr,ref1)),ref2)
    torch.testing.assert_close(output,expected,rtol=1e-5,atol=1e-5)
    (output-target).square().mean().backward(); (expected-target).square().mean().backward()
    pairs=[(x.grad,xr.grad),(col.weight.grad,ref1.grad[rank*4:(rank+1)*4]),
           (row.weight.grad,ref2.grad[:,rank*4:(rank+1)*4])]
    for a,b in pairs: torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-5)
    error=max((a-b).abs().max().item() for a,b in pairs)
    parameters=list(col.parameters())+list(row.parameters())
    torch.optim.SGD(parameters,lr=0.01).step()
    torch.optim.SGD([ref1,ref2],lr=0.01).step()
    torch.testing.assert_close(col.weight,ref1[rank*4:(rank+1)*4],rtol=1e-5,atol=1e-5)
    torch.testing.assert_close(row.weight,ref2[:,rank*4:(rank+1)*4],rtol=1e-5,atol=1e-5)
    print(f'rank={rank}, core={core.__version__}, col_weight={tuple(col.weight.shape)}, row_weight={tuple(row.weight.shape)}, grad_max_error={error:.3e}; forward and SGD step passed',flush=True)
    parallel_state.destroy_model_parallel(); dist.destroy_process_group()


def main():
    if len(sys.argv)>1 and sys.argv[1]=='--worker':
        worker(int(sys.argv[2]),int(sys.argv[3])); return
    if os.environ.get('INFRA_RUN_MEGATRON','0')!='1':
        print('Optional actual Megatron TP: set INFRA_RUN_MEGATRON=1 and expose two GPUs; no experiment executed')
        return
    if torch.cuda.device_count()<2: raise RuntimeError('requires two visible GPUs')
    with socket.socket() as probe:
        probe.bind(('127.0.0.1',0)); port=probe.getsockname()[1]
    print(f'torch={torch.__version__}; actual Megatron Core TP2, NCCL, FP32; no performance benchmark',flush=True)
    children=[subprocess.Popen([sys.executable,__file__,'--worker',str(rank),str(port)]) for rank in range(2)]
    statuses=[child.wait() for child in children]
    if statuses!=[0,0]: raise RuntimeError(f'worker exit={statuses}')
    print('仅验证安装版的两个 TP Linear；无完整 Megatron/DeepSpeed/torchtitan/NeMo 训练或性能排名。')


if __name__=='__main__': main()
