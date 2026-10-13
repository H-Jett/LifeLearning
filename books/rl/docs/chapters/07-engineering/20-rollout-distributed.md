# 第20章 · rollout与分布式

## 20.1 rollout和训练是两种负载

生成先prefill再逐token decode，保留KV；训练在已知回答上并行teacher forcing并反向，保存激活与optimizer状态。长度变化、奖励执行等待、组内G候选都会影响吞吐。应该分开测生成token/s、更新时间、权重同步、评分和等待，而不是只报GPU利用率。

[HybridFlow v2报告](https://arxiv.org/abs/2409.19256v2)与[verl HybridFlow编程说明](https://verl.readthedocs.io/en/latest/hybrid_flow.html)讨论将多角色数据流映射到训练/生成并行，权重reshard与角色切换；本章未运行该框架或复现其速度数字。

\`\`\`mermaid
flowchart LR
 W[固定版本生成权重] --> R[rollout引擎与KV]
 R --> D[token/behavior logp/版本]
 D --> S[规则或奖励模型]
 S --> T[训练并行与激活]
 T --> C[同步或异步权重更新] --> W
\`\`\`

## 20.2 实际同模型计算窗口

单RTX5090随机tiny HF Llama、FP32/eager，batch4、prompt8、每条回答16token。真实按模型分布采样并保存logp，再完整前向重算；cached rollout与重算logp最大误差4.768e−7。

2次warmup，5组×3次，两端CUDA同步的host计时：rollout31.255ms（64生成token，2047.7 token/s）；teacher-forced前向/反向/SGD9.069ms。小模型上的差异不推出生产任务比例；窗口不含HTTP、排队、权重传输和数据加载。更新计时重复固定样本仅测计算，不能当有效online学习或质量提升。

实际排查还发现：inference_mode产生的动作tensor被gather反向保存时会报错。离开inference_mode后clone为普通tensor，再用于训练；no_grad和inference_mode的张量限制不同。不要把生成时“不求导”扩大成训练时可以使用任意推理tensor。

## 20.3 负载均衡要尊重组与版本

声明六回答长度[8,64,12,72,16,80]，轮流分给两worker得到36/216 token。这里只是token负载模拟，不是实测两个worker耗时；实际decode还依赖batch、上下文、KV和调度。按长度估计调度时保留prompt/group_id，组奖励需完整汇总，不能因组被拆散就各自减局部均值。

异步生成提高重叠，也增加策略滞后[^lag]。记录behavior版本、采样温度、过滤规则和logp；学习时同动作重算current概率。声明old=[.5,.5]、new=[.9,.1]比率为1.8/.2，两权重的近似ESS仅1.219512/2，说明偏移可能降低有效信息；不是实际异步系统指标。

[IMPALA v3](https://arxiv.org/abs/1802.01561v3)采用V-trace纠偏，不能把“异步可行”说成老数据直接用PPO即可无偏。丢旧样本、重要性修正和限制滞后都有成本与假设。

## 20.4 实际两进程归一化

CPU/Gloo两个DDP rank，用线性动作分类的带符号log概率目标，各有2/5个有效动作项。先allreduce总数7；每rank反向$2\,L_{local,sum}/7$，DDP平均后等于全局7项均值。与单进程独立全量梯度最大误差两rank均3.469e−17。

[PyTorch2.8 DDP说明](https://docs.pytorch.org/docs/2.8/generated/torch.nn.parallel.DistributedDataParallel.html)用于核对梯度平均。各rank直接取local mean再平均会让小rank样本权重更高；按回答平均时则应归一为回答数而非token数，与第17章目标一致。

两进程自然join并销毁process group，没有GPU分布式或网络性能测量。整体RL显存账还包括各角色权重、trainable参数状态、训练激活、rollout KV和同步缓冲，省critic不代表生成成本消失。查阅2026-10-13。

[^lag]: [策略滞后](../../glossary.md#policy-lag)。

## 20.5 思考题

1. 生成token/s为何不能等于RL有效吞吐？
2. 为什么各rank local mean后平均可能错？
3. 异步样本只存版本不存概率够吗？

> 📖 **参考答案**：[Q1](../../qa/20-rollout-distributed-qa.md#q1) · [Q2](../../qa/20-rollout-distributed-qa.md#q2) · [Q3](../../qa/20-rollout-distributed-qa.md#q3)

## 20.6 代码与实际输出

在本书目录运行 `python scripts/run_exercises.py 20`。

<!-- CODE:exercises/07-engineering/20_rollout.py START -->
```python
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
```
<!-- CODE:exercises/07-engineering/20_rollout.py END -->

<!-- OUTPUT:exercises/07-engineering/outputs/20_rollout.txt START -->
```text
actual GPU=NVIDIA GeForce RTX 5090,FP32,eager,tiny LM,batch4,prompt8,response16,host synchronized: rollout_ms=31.255, teacher_forced_update_ms=9.069, sampled_tokens_per_second=2047.7, cache_vs_replay_logp_error=4.768e-07
update计时重复固定样本只测计算窗口，不作为有效online训练；无HTTP/排队/权重传输，未测生产RL吞吐。
SIMULATED two rollout workers output-token loads=[36, 216], total=252; token count is not measured duration
declared version lag binary ratios=[1.7999999523162842, 0.20000000298023224], approximate weight ESS for two equally weighted old outcomes=1.219512/2
[Gloo] Rank 0 is connected to 1 peer ranks. Expected number of connected peer ranks is : 1
[Gloo] Rank 1 is connected to 1 peer ranks. Expected number of connected peer ranks is : 1
actual CPU DDP rank=0, local_valid_tokens=2, allreduce_total=7, gradient_vs_global_mean_error=3.469e-17
actual CPU DDP rank=1, local_valid_tokens=5, allreduce_total=7, gradient_vs_global_mean_error=3.469e-17
```
<!-- OUTPUT:exercises/07-engineering/outputs/20_rollout.txt END -->
