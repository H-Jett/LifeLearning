"""真实小attention block训练：BF16 math/flash/compile对照与优化路径恢复。

单GPU、随机向量MSE、SGD；不报告大模型MFU，不把分布式/FP8单项结果当组合收益。
"""
import io
import statistics
import time
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1=torch.nn.LayerNorm(128); self.qkv=torch.nn.Linear(128,384)
        self.projection=torch.nn.Linear(128,128); self.norm2=torch.nn.LayerNorm(128)
        self.ffn=torch.nn.Sequential(torch.nn.Linear(128,256),torch.nn.GELU(),torch.nn.Linear(256,128))
    def forward(self,x):
        b,s,d=x.shape
        q,k,v=self.qkv(self.norm1(x)).reshape(b,s,3,4,32).unbind(2)
        q,k,v=[z.transpose(1,2) for z in (q,k,v)]
        attention=torch.nn.functional.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0.0)
        h=x+self.projection(attention.transpose(1,2).reshape(b,s,d))
        return h+self.ffn(self.norm2(h))


def step(model,optimizer,x,target,backend,verify=False):
    optimizer.zero_grad(set_to_none=True)
    with sdpa_kernel(backend),torch.autocast('cuda',dtype=torch.bfloat16):
        output=model(x); loss=(output-target).square().mean()
    loss.backward()
    if verify:
        gradients=torch.cat([p.grad.flatten() for p in model.parameters()]).detach().cpu()
        assert torch.isfinite(gradients).all()
    optimizer.step()
    if verify:
        weights=torch.cat([p.detach().flatten() for p in model.parameters()]).cpu()
        return output.detach().cpu(),gradients,weights


def run(name,backend,compiled,truth=None):
    torch.manual_seed(43)
    raw=Block().cuda(); model=torch.compile(raw,fullgraph=True,dynamic=False) if compiled else raw
    optimizer=torch.optim.SGD(raw.parameters(),lr=1e-3,foreach=False)
    x=torch.randn(4,128,128,device='cuda'); target=torch.randn_like(x)
    torch.cuda.synchronize(); begin=time.perf_counter()
    checked=step(model,optimizer,x,target,backend,verify=True); torch.cuda.synchronize()
    first_seconds=time.perf_counter()-begin
    if truth is not None:
        errors=[((a.float()-b.float()).norm()/b.float().norm()).item() for a,b in zip(checked,truth)]
        assert all(error<0.02 for error in errors)
        print(f'{name} vs BF16 math: relL2 output/grad/updated weights={errors}')
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as profile:
        step(model,optimizer,x,target,backend); torch.cuda.synchronize()
    operators=sorted({event.key for event in profile.key_averages() if 'scaled_dot_product' in event.key})
    print(f'{name}: observed SDPA operators={operators}')
    for _ in range(8): step(model,optimizer,x,target,backend)
    times=[]; peaks=[]; starts=[]
    for _ in range(5):
        optimizer.zero_grad(set_to_none=True); torch.cuda.synchronize()
        starts.append(torch.cuda.memory_allocated()); torch.cuda.reset_peak_memory_stats()
        begin=time.perf_counter()
        for _ in range(20): step(model,optimizer,x,target,backend)
        torch.cuda.synchronize(); times.append((time.perf_counter()-begin)*1000/20)
        peaks.append(torch.cuda.max_memory_allocated())
    print(f'{name}: first checked train step seconds={first_seconds:.3f}, median wall ms/step={statistics.median(times):.4f}, '
          f'start_allocated_MiB={statistics.median(starts)/2**20:.3f}, peak_allocated_MiB={max(peaks)/2**20:.3f}')
    if compiled:
        buffer=io.BytesIO()
        torch.save({'model':raw.state_dict(),'optimizer':optimizer.state_dict(),
                    'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state()},buffer)
        blob=buffer.getvalue()
        for _ in range(2): step(model,optimizer,x,target,backend)
        expected={k:v.detach().cpu().clone() for k,v in raw.state_dict().items()}
        saved=torch.load(io.BytesIO(blob),map_location='cuda',weights_only=True)
        restored=Block().cuda(); restored.load_state_dict(saved['model'])
        restored_optimizer=torch.optim.SGD(restored.parameters(),lr=1e-3,foreach=False)
        restored_optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['cpu_rng'].cpu()); torch.cuda.set_rng_state(saved['cuda_rng'].cpu())
        restored_model=torch.compile(restored,fullgraph=True,dynamic=False)
        for _ in range(2): step(restored_model,restored_optimizer,x,target,backend)
        maximum=0.0
        for key,value in restored.state_dict().items():
            torch.testing.assert_close(value.cpu(),expected[key],rtol=1e-5,atol=1e-6)
            maximum=max(maximum,(value.cpu()-expected[key]).abs().max().item())
        print(f'optimized path BytesIO restore: next two fixed-batch SGD steps match; max weight error={maximum:.3e}')
    return checked


def main():
    if not torch.cuda.is_available(): raise RuntimeError('requires CUDA with Flash SDPA support')
    torch.backends.cuda.matmul.allow_tf32=False
    print(f'torch={torch.__version__}, GPU={torch.cuda.get_device_name(0)}; B=4 S=128 D=128 H=4; BF16 autocast')
    truth=run('math eager',SDPBackend.MATH,False)
    run('flash eager',SDPBackend.FLASH_ATTENTION,False,truth)
    run('flash compile',SDPBackend.FLASH_ATTENTION,True,truth)
    print('单GPU小block；无真实语言模型数据、质量、分布式/FP8组合、故障持久性或MFU结论。')


if __name__=='__main__': main()
