"""单 GPU BF16 小 MLP 的完整训练步；只估计主要 GEMM FLOPs，不报告硬件 MFU。"""
import statistics
import time
import torch


def main():
    if not torch.cuda.is_available(): raise RuntimeError('requires CUDA')
    print(f'torch={torch.__version__}, GPU={torch.cuda.get_device_name(0)}; BF16 autocast, FP32 parameters')
    for batch in (32,256,1024):
        torch.manual_seed(38)
        model=torch.nn.Sequential(torch.nn.Linear(512,1024),torch.nn.Tanh(),torch.nn.Linear(1024,512)).cuda()
        x=torch.randn(batch,512,device='cuda',requires_grad=True)
        optimizer=torch.optim.SGD(model.parameters(),lr=1e-4,foreach=False)
        def step():
            optimizer.zero_grad(set_to_none=True); x.grad=None
            with torch.autocast('cuda',dtype=torch.bfloat16):
                output=model(x)
                loss=output.float().square().mean()
            loss.backward(); optimizer.step()
        for _ in range(10): step()
        times=[]
        for _ in range(5):
            torch.cuda.synchronize(); begin=time.perf_counter()
            for _ in range(30): step()
            torch.cuda.synchronize(); times.append((time.perf_counter()-begin)/30)
        assert all(torch.isfinite(p).all() for p in model.parameters())
        assert torch.isfinite(x.grad).all()
        seconds=statistics.median(times)
        # 两个 Linear 都求 input/weight 梯度，FMA=2，主要 GEMM 共 3 次/层。
        useful_gemm_flops=6*batch*(512*1024+1024*512)
        print(f'B={batch}: median full step ms={seconds*1000:.4f}, examples/s={batch/seconds:.1f}, '
              f'estimated useful GEMM TFLOP/s={useful_gemm_flops/seconds/1e12:.3f}')
    useful,extra,peak,time_seconds=100e12,50e12,8*50e12,1.0
    print(f'ASSUMED NUMBERS ONLY: MFU={useful/(time_seconds*peak):.3f}, HFU={(useful+extra)/(time_seconds*peak):.3f}')
    baseline=0.1
    for world,seconds in ((1,0.1),(2,0.06),(4,0.04)):
        speedup=baseline/seconds
        print(f'ASSUMED strong scaling: W={world}, seconds={seconds:.2f}, speedup={speedup:.3f}, efficiency={speedup/world:.3f}')
    print('实际 GPU 未采用核实的对应精度 dense peak 分母，不报告 MFU/HFU；非多 GPU 扩展评测。')


if __name__=='__main__': main()
