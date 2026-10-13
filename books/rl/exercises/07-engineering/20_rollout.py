"""实际GPU随机tiny LM rollout/update计时、真实2-rank CPU DDP归一化。"""
import socket
import statistics
import time
import torch
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from transformers import LlamaConfig,LlamaForCausalLM


def rank_worker(rank,port,queue):
    torch.set_num_threads(1); torch.manual_seed(20)
    torch.distributed.init_process_group('gloo',init_method=f'tcp://127.0.0.1:{port}',rank=rank,world_size=2)
    layer=torch.nn.Linear(2,2).double(); wrapped=DistributedDataParallel(layer)
    x=torch.arange(14,dtype=torch.float64).reshape(7,2)/10
    actions=torch.tensor([0,1,0,1,1,0,1]); advantages=torch.tensor([1.,.5,-1.,1.,-.5,.2,1.],dtype=torch.float64)
    index=slice(0,2) if rank==0 else slice(2,7)
    local=-wrapped(x[index]).log_softmax(-1).gather(1,actions[index,None]).squeeze(1)*advantages[index]
    count=torch.tensor(local.numel()); torch.distributed.all_reduce(count)
    (2*local.sum()/count).backward()
    gold=torch.nn.Linear(2,2).double(); gold.load_state_dict(layer.state_dict())
    loss=(-gold(x).log_softmax(-1).gather(1,actions[:,None]).squeeze(1)*advantages).mean(); loss.backward()
    error=max((p.grad-q.grad).abs().max().item() for p,q in zip(layer.parameters(),gold.parameters()))
    queue.put((rank,local.numel(),count.item(),error))
    torch.distributed.destroy_process_group()


def distributed_check():
    context=torch.multiprocessing.get_context('spawn'); queue=context.Queue()
    with socket.socket() as sock: sock.bind(('127.0.0.1',0)); port=sock.getsockname()[1]
    processes=[context.Process(target=rank_worker,args=(rank,port,queue)) for rank in (0,1)]
    for process in processes: process.start()
    results=[queue.get(timeout=60) for _ in processes]
    for process in processes:
        process.join(); assert process.exitcode==0
    for rank,local,total,error in sorted(results):
        assert error<1e-12
        print(f'actual CPU DDP rank={rank}, local_valid_tokens={local}, allreduce_total={total}, gradient_vs_global_mean_error={error:.3e}')


def measure(fn):
    for _ in range(2): fn()
    times=[]
    for _ in range(5):
        torch.cuda.synchronize(); begin=time.perf_counter()
        for _ in range(3): fn()
        torch.cuda.synchronize(); times.append((time.perf_counter()-begin)*1000/3)
    return statistics.median(times)


def main():
    torch.set_num_threads(1); torch.manual_seed(20); torch.backends.cuda.matmul.allow_tf32=False
    c=LlamaConfig(vocab_size=32,hidden_size=64,intermediate_size=128,num_hidden_layers=2,
                  num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=64,pad_token_id=0)
    c._attn_implementation='eager'; model=LlamaForCausalLM(c).cuda().eval(); prompt=torch.randint(1,32,(4,8),device='cuda')
    @torch.inference_mode()
    def rollout():
        out=model(input_ids=prompt,use_cache=True); cache=out.past_key_values; actions=[]; logps=[]
        for step in range(16):
            logits=out.logits[:,-1]; token=torch.multinomial(logits.softmax(-1),1)
            actions.append(token); logps.append(logits.log_softmax(-1).gather(1,token))
            if step<15: out=model(input_ids=token,past_key_values=cache,use_cache=True)
        return torch.cat(actions,1),torch.cat(logps,1)
    actions,old_logp=rollout()
    # inference_mode输出供gather反向保存时需转为普通tensor。
    actions=actions.clone(); old_logp=old_logp.clone()
    full=torch.cat([prompt,actions],1)
    with torch.no_grad():
        replay=model(input_ids=full,use_cache=False).logits[:,7:-1].log_softmax(-1).gather(-1,actions[...,None]).squeeze(-1)
        error=(replay-old_logp).abs().max().item(); assert error<1e-5
    reward=torch.where(actions[:,-1]%2==0,1.,-1.); optimizer=torch.optim.SGD(model.parameters(),lr=.0001)
    def update():
        logits=model(input_ids=full,use_cache=False).logits[:,7:-1]
        lp=logits.log_softmax(-1).gather(-1,actions[...,None]).squeeze(-1)
        loss=-(lp*reward[:,None]).sum(1).mean()
        optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
    rollout_ms=measure(rollout); update_ms=measure(update)
    print(f'actual GPU={torch.cuda.get_device_name()},FP32,eager,tiny LM,batch4,prompt8,response16,host synchronized: rollout_ms={rollout_ms:.3f}, teacher_forced_update_ms={update_ms:.3f}, sampled_tokens_per_second={64/(rollout_ms/1000):.1f}, cache_vs_replay_logp_error={error:.3e}')
    print('update计时重复固定样本只测计算窗口，不作为有效online训练；无HTTP/排队/权重传输，未测生产RL吞吐。')
    lengths=[8,64,12,72,16,80]; assigned=[lengths[::2],lengths[1::2]]
    print(f'SIMULATED two rollout workers output-token loads={[sum(x) for x in assigned]}, total={sum(lengths)}; token count is not measured duration')
    old=torch.tensor([.5,.5]); new=torch.tensor([.9,.1]); ratios=new/old
    print(f'declared version lag binary ratios={ratios.tolist()}, approximate weight ESS for two equally weighted old outcomes={(ratios.sum()**2/ratios.square().sum()).item():.6f}/2')
    distributed_check()


if __name__=='__main__': main()
