"""真实 GPU 训练：常规、activation checkpoint、保存张量到 CPU。

小 MLP + Adam，不是大模型/ZeRO-offload；wall 时间包含传输和同步，不含数据加载。
"""
from contextlib import nullcontext
import statistics
import time
import torch
from torch.utils.checkpoint import checkpoint


def run(mode):
    torch.manual_seed(34)
    blocks = torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Linear(512,512), torch.nn.Tanh(),
                                                     torch.nn.Dropout(0.1)) for _ in range(12)]).cuda()
    optimizer = torch.optim.Adam(blocks.parameters(), lr=1e-3, foreach=False)
    x = torch.randn(2048,512,device='cuda')

    def forward():
        h=x
        for start in range(0,12,3):
            def segment(value, start=start):
                for block in blocks[start:start+3]: value=block(value)
                return value
            h=checkpoint(segment,h,use_reentrant=False) if mode=='checkpoint' else segment(h)
        return h.square().mean()

    def step(seed, verify=False):
        optimizer.zero_grad(set_to_none=True)
        torch.manual_seed(seed)
        context=torch.autograd.graph.save_on_cpu(pin_memory=True) if mode=='save_on_cpu' else nullcontext()
        with context:
            loss=forward()
        loss.backward()
        gradients=[p.grad.detach().cpu().clone() for p in blocks.parameters()] if verify else None
        optimizer.step()
        if verify:
            return loss.item(), gradients, [p.detach().cpu().clone() for p in blocks.parameters()]

    step(100)  # 分配 Adam 状态并预热，每个模式使用相同种子/初值。
    verified=step(200,verify=True)
    parameter_bytes=sum(p.numel()*p.element_size() for p in blocks.parameters())
    optim_gpu_bytes=sum(v.numel()*v.element_size() for state in optimizer.state.values()
                        for v in state.values() if isinstance(v,torch.Tensor) and v.is_cuda)
    times=[]; peaks=[]; starts=[]
    for trial in range(7):
        optimizer.zero_grad(set_to_none=True); torch.cuda.synchronize()
        starts.append(torch.cuda.memory_allocated())
        torch.cuda.reset_peak_memory_stats()
        begin=time.perf_counter(); step(300+trial); torch.cuda.synchronize()
        times.append((time.perf_counter()-begin)*1000)
        peaks.append(torch.cuda.max_memory_allocated())
    print(f'{mode}: param_bytes={parameter_bytes}, optimizer_GPU_tensor_bytes={optim_gpu_bytes}, '
          f'start_allocated_MiB={statistics.median(starts)/2**20:.3f}, '
          f'peak_allocated_MiB={max(peaks)/2**20:.3f}, median_wall_ms={statistics.median(times):.3f}')
    return verified


def main():
    if not torch.cuda.is_available(): raise RuntimeError('requires CUDA')
    torch.backends.cuda.matmul.allow_tf32=False
    print(f'torch={torch.__version__}, GPU={torch.cuda.get_device_name(0)}, dtype=float32')
    truth=run('eager')
    for mode in ('checkpoint','save_on_cpu'):
        actual=run(mode)
        torch.testing.assert_close(torch.tensor(actual[0]),torch.tensor(truth[0]),rtol=1e-5,atol=1e-7)
        for a,b in zip(actual[1]+actual[2],truth[1]+truth[2]):
            torch.testing.assert_close(a,b,rtol=1e-4,atol=1e-7)
        print(f'{mode}: same-seed dropout loss, gradients and Adam update match eager')
    print('峰值为 PyTorch allocated，非进程总显存；CPU 主机占用未测。没有分布式/offloaded optimizer。')


if __name__=='__main__': main()
