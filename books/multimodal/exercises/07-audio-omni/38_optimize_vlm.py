"""加载第37章真实权重，比较视觉cache命中/BF16与留出集回归。"""
import importlib.util
from pathlib import Path
import statistics
import time
import copy
import torch


def measure(fn):
    for _ in range(5): fn()
    times=[]
    for _ in range(5):
        torch.cuda.synchronize(); start=time.perf_counter()
        for _ in range(20): fn()
        torch.cuda.synchronize(); times.append((time.perf_counter()-start)*1000/20)
    return statistics.median(times),min(times),max(times)


@torch.inference_mode()
def main():
    torch.set_num_threads(1); torch.backends.cuda.matmul.allow_tf32=False
    here=Path(__file__).resolve(); base=here.parents[2]
    spec=importlib.util.spec_from_file_location('mm37',here.with_name('37_train_vlm.py'))
    chapter=importlib.util.module_from_spec(spec); spec.loader.exec_module(chapter)
    checkpoint=base/'.exercise-artifacts/mm37_model.pt'
    if not checkpoint.exists(): raise RuntimeError('先运行第37章生成 .exercise-artifacts/mm37_model.pt')
    model=chapter.make_model().cuda().eval(); model.load_state_dict(torch.load(checkpoint,weights_only=True)['state_dict'])
    batch={k:v.cuda() for k,v in chapter.data(372,10,.75).items()}; ids=batch['input_ids'][:,:-1]; pixels=batch['pixel_values']
    def full(m,inputs,images): return m(input_ids=inputs,pixel_values=images,use_cache=False).logits[:,-1]
    def encode(m,images): return torch.cat(m.get_image_features(images,-2,'default'),0)
    def cached(m,inputs,features):
        embedded=m.get_input_embeddings()(inputs).clone(); embedded[inputs==15]=features
        return m(inputs_embeds=embedded,use_cache=False).logits[:,-1]
    ref=full(model,ids,pixels); features=encode(model,pixels)
    hit=cached(model,ids,features); error=(ref-hit).abs().max().item(); assert error<1e-5
    reduced=copy.deepcopy(model).to(torch.bfloat16); bf=full(reduced,ids,pixels.to(torch.bfloat16))
    target=batch['labels'][:,-1]
    for name,out in [('FP32 full',ref),('FP32 feature hit',hit),('BF16 full',bf)]:
        print(f'actual heldout {name}: accuracy={(out.argmax(-1)==target).float().mean().item():.6f}, vs_reference_logit_max_error={(out.float()-ref).abs().max().item():.6f}, answer_disagreements={(out.argmax(-1)!=ref.argmax(-1)).sum().item()}/120')
    wrong=cached(model,ids,features.reshape(120,16,64).roll(2,0).flatten(0,1))
    print(f'negative cache mismatch accuracy={(wrong.argmax(-1)==target).float().mean().item():.6f}')
    print(f'feature cache payload for120 requests={features.numel()*features.element_size()} bytes; no key lookup, eviction, copying or miss costs timed')
    f1=encode(model,pixels[:1])
    for name,fn in [('FP32 visual+connector',lambda:encode(model,pixels[:1])),
                    ('FP32 full',lambda:full(model,ids[:1],pixels[:1])),
                    ('FP32 feature hit',lambda:cached(model,ids[:1],f1)),
                    ('BF16 full',lambda:full(reduced,ids[:1],pixels[:1].to(torch.bfloat16)))]:
        median,lo,hi=measure(fn); print(f'actual batch1 synchronized host timing {name}: median_ms={median:.3f}, group_min={lo:.3f}, group_max={hi:.3f}')
    print('5 warmups, 5 groups x20, same tiny trained weights/input, eager, GPU='+torch.cuda.get_device_name())
    print('模型forward窗口含CPU调度；不含图片解码/H2D/HTTP/排队/生成token，不是服务TTFT或通用不掉点结论。')


if __name__=='__main__': main()
