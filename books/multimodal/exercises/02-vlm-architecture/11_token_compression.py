"""压缩的数学特例、query敏感反例和GPU算子边界计时；非任务质量。"""
import statistics
import torch
import torch.nn.functional as F


def attention(q,k,v,bias=None):
    logits=q@k.T/(k.shape[-1]**.5)
    if bias is not None: logits=logits+bias
    return torch.softmax(logits,-1)@v


def event_ms(fn):
    for _ in range(10): fn()
    torch.cuda.synchronize(); values=[]
    for _ in range(5):
        start=torch.cuda.Event(enable_timing=True); end=torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(20): fn()
        end.record(); end.synchronize(); values.append(start.elapsed_time(end)/20)
    return statistics.median(values)


def main():
    torch.manual_seed(11); torch.set_num_threads(1)
    k=torch.tensor([[2.,0.],[2.,0.],[-1.,1.]],dtype=torch.float64)
    v=torch.tensor([[1.,2.],[1.,2.],[3.,4.]],dtype=torch.float64)
    q=torch.tensor([[.5,1.],[-1.,2.]],dtype=torch.float64)
    full=attention(q,k,v)
    merged_k=k[[0,2]]; merged_v=v[[0,2]]; sizes=torch.tensor([2.,1.],dtype=torch.float64)
    corrected=attention(q,merged_k,merged_v,sizes.log())
    unweighted=attention(q,merged_k,merged_v)
    torch.testing.assert_close(full,corrected,rtol=1e-12,atol=1e-12)
    assert (full-unweighted).abs().max()>1e-3
    print(f'duplicate identical K/V: 3->2 tokens, mass={sizes.tolist()}, proportional_error={(full-corrected).abs().max().item():.3e}, no_mass_error={(full-unweighted).abs().max().item():.6f}')
    rare_k=torch.tensor([[1.,0.],[0.,1.]],dtype=torch.float64)
    rare_v=torch.tensor([[0.],[1.]],dtype=torch.float64)
    calibration=torch.tensor([[4.,0.]],dtype=torch.float64)
    important=torch.tensor([[0.,8.]],dtype=torch.float64)
    weights=torch.softmax(calibration@rare_k.T/(2**.5),-1)
    keep=int(weights.argmax())
    reference=attention(important,rare_k,rare_v)
    pruned=attention(important,rare_k[[keep]],rare_v[[keep]])
    assert keep==0 and reference.item()>.99 and pruned.item()==0.
    print(f'pruning calibration weights={weights.tolist()[0]}, kept={keep}; different_query original={reference.item():.6f}, pruned={pruned.item():.6f}')
    if torch.cuda.is_available():
        q=torch.randn(1,4,128,32,device='cuda',dtype=torch.float32)
        k=torch.randn(1,4,1024,32,device='cuda',dtype=torch.float32); v=torch.randn_like(k)
        def pool(x): return x.reshape(1,4,256,4,32).mean(3)
        small_k=pool(k); small_v=pool(v)
        with torch.no_grad():
            full=lambda:F.scaled_dot_product_attention(q,k,v)
            cached=lambda:F.scaled_dot_product_attention(q,small_k,small_v)
            combined=lambda:F.scaled_dot_product_attention(q,pool(k),pool(v))
            baseline=full(); compressed=cached()
            rel=(compressed-baseline).norm()/baseline.norm()
            print(f'GPU={torch.cuda.get_device_name()}; FP32 Q=[1,4,128,32], KV N=1024->256; mean-group output_rel_L2={rel.item():.6f}')
            for name,fn in [('original_SDPA',full),('precomputed_compressed_SDPA',cached),('pool_plus_SDPA',combined)]:
                print(f'{name} GPU_event_median_ms={event_ms(fn):.6f}; warmup=10, repeats=5x20')
    else: print('无CUDA：跳过GPU计时，未产生性能数字。')
    print('duplicate特例不是一般merge等价证明；计时不含CPU预处理/H2D/视觉塔/LLM，随机mean-group非ToMe或FastV完整实现。')


if __name__=='__main__': main()
