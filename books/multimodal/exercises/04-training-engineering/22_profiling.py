"""tiny VLM形状账本、真实GPU整步计时与profiler覆盖；不报硬件MFU。"""
import statistics
import time
import torch
from torch import nn
from torch.nn import functional as F
from torch.profiler import profile,record_function,ProfilerActivity


class Mini(nn.Module):
    def __init__(self,freeze):
        super().__init__()
        self.vision=nn.Conv2d(3,32,8,stride=8)
        self.connector=nn.Linear(32,64)
        self.text=nn.Parameter(torch.randn(1,4,64)*.02)
        self.qkv=nn.Linear(64,192); self.out=nn.Linear(64,64)
        self.ff1=nn.Linear(64,128); self.ff2=nn.Linear(128,64)
        self.head=nn.Linear(64,16)
        self.vision.requires_grad_(not freeze)

    def forward(self,pixels):
        with record_function('vision'):
            v=self.vision(pixels).flatten(2).transpose(1,2).tanh()
        with record_function('connector'):
            visual=self.connector(v)
        with record_function('language'):
            h=torch.cat([visual,self.text.expand(len(pixels),-1,-1)],1)
            q,k,v=self.qkv(h).chunk(3,-1); n=h.shape[1]
            mask=torch.ones(n,n,device=h.device,dtype=torch.bool).tril()
            a=(q@k.transpose(-1,-2)/8).masked_fill(~mask,float('-inf')).softmax(-1)
            h=h+self.out(a@v); h=h+self.ff2(F.gelu(self.ff1(h)))
            return self.head(h)


def budget(size,freeze):
    b=2; nv=(size//8)**2; s=nv+4; d=64
    vision=2*b*nv*32*(3*8*8)
    connector=2*b*nv*32*d
    language=2*b*s*(3*d*d+d*d+2*d*128+d*16)+4*b*s*s*d
    # 常量像素不求梯度，视觉conv训练仅算weight梯度；冻结还省connector输入梯度。
    training=vision*(1 if freeze else 2)+connector*(2 if freeze else 3)+3*language
    return nv,s,vision,connector,language,training


def trial(size,freeze):
    torch.manual_seed(22); model=Mini(freeze).cuda().train()
    pixels=torch.randn(2,3,size,size,device='cuda')
    optimizer=torch.optim.SGD((p for p in model.parameters() if p.requires_grad),lr=.001)
    def step():
        optimizer.zero_grad(set_to_none=True)
        logits=model(pixels)
        loss=F.cross_entropy(logits[:,-2:,:].reshape(-1,16),torch.tensor([3,4,3,4],device='cuda'))
        loss.backward(); optimizer.step()
        return loss.detach()
    for _ in range(5): step()
    durations=[]
    for _ in range(5):
        torch.cuda.synchronize(); begin=time.perf_counter()
        for _ in range(20): loss=step()
        torch.cuda.synchronize(); durations.append((time.perf_counter()-begin)/20)
    assert torch.isfinite(loss)
    nv,s,v,c,l,training=budget(size,freeze); median=statistics.median(durations)
    print(f'size={size}, frozen_vision={freeze}, raw_patches_per_image={nv}, language_tokens_per_sample={s}, targets_per_step=4')
    print(f'  ANALYTICAL major forward FLOPs vision={v}, connector={c}, language={l}, sum={v+c+l}; major train FLOPs={training}')
    print(f'  actual FP32 GPU full_step host_wall: warm5, 5groups*20steps median_ms={median*1000:.3f}, min_ms={min(durations)*1000:.3f}, max_ms={max(durations)*1000:.3f}, images_per_second={2/median:.1f}, language_tokens_per_second={2*s/median:.1f}, major_model_GFLOP_per_second={training/median/1e9:.3f}')
    if size==64 and not freeze:
        # profiler另跑一段，只用于观察，不混入上面的性能计时。
        with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],record_shapes=True,with_flops=True) as prof:
            with torch.no_grad(): model(pixels)
            torch.cuda.synchronize()
        events=prof.key_averages()
        major={'aten::conv2d','aten::mm','aten::addmm','aten::bmm'}
        counted=sum(event.flops for event in events if event.key in major)
        print(f'  actual profiler major forward counted_FLOPs={counted}, analytical={v+c+l}')
        assert counted==v+c+l
        for event in events:
            if event.key in ('vision','connector','language'):
                print(f'  profiler scope={event.key}, event_device={event.device_type}: CPU_total_us={event.cpu_time_total:.3f}, device_total_us={event.device_time_total:.3f}; inclusive, not additive wall time')
    print('  MFU未计算：没有选定并核实与实际dtype/稀疏性/时钟匹配的硬件峰值分母。')


def main():
    torch.set_num_threads(1); torch.backends.cuda.matmul.allow_tf32=False
    print(f'GPU={torch.cuda.get_device_name()}, torch={torch.__version__}; custom tiny random model, one attention head, eager dense, FP32, SGD')
    for size,freeze in [(32,False),(64,False),(128,False),(128,True)]: trial(size,freeze)
    print('FLOPs只计conv/线性/attention矩阵乘加，FMA=2，排除bias、激活、softmax、优化器、解码、H2D和通信；不代表完整VLM质量或端到端数据管线。')


if __name__=='__main__': main()
