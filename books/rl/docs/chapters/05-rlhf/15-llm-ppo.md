# 第15章 · 把PPO用到LLM上

## 15.1 token级MDP长什么样

状态是prompt和已生成前缀，动作是下一token，转移把token追加。末尾奖励可评价完整回答，中间加入KL shaping。文本生成是自然的有限路径，但EOS、最大长度与工具结束都需要明确；长度上限是任务终止还是外部截断由目标定义决定。

因果LM第$i$位置logit预测第$i+1$ token。回答mask[^mask]必须与取出的**动作log概率**对齐，排除prompt与padding，而不是直接沿输入位置截取。EOS有概率、也可能占奖励位置，不能用pad==EOS草率丢掉真实EOS。

## 15.2 四种角色不一定四份完整模型

| 角色 | 输出与更新 | 常见存储选择 |
|---|---|---|
| actor/current | 新token logp，更新 | 训练权重、grad、optimizer |
| old rollout策略 | 采样时logp、old value，固定本轮 | 可存张量或保留快照 |
| reference | 冻结对齐锚点的logp | 完整副本或可验证adapter切换 |
| critic | 状态价值，更新 | 独立骨干或共享骨干＋value head |
| reward | 最终分数，通常固定本轮 | 奖励模型或规则函数 |

经典“四模型账本”常指actor、critic、reference、reward，不含old角色；共享或规则会减少权重，但仍有激活、KV、优化器与切换成本。PPO的old分母与reference KL不能混用。

对于采样自old的token，shaping可写$-\beta(\log\pi_{old}-\log\pi_{ref})$，再在最后有效动作加终局奖励。单个log比值可能负；它在正确采样分布下的期望才对应KL。按token均值与按完整回答求和是不同口径。

## 15.3 实际tiny HF采样与一次更新

CPU transformers4.55.2，随机Llama vocab16、hidden32、1层、eager；批4，prompt两ID，按模型分布、温度1逐条采样长度1/2/3/2，共8个有效回答动作。reward为末token奇偶±1，没有奖励模型；reference复制初始化actor并冻结，critic为共享hidden上的32→1线性头。

训练前重算old logp/value，gamma1、lambda.95，按每序列终止计算GAE。新比率初始均1，最小化回答token均值的PPO loss＋0.5 value MSE；一次SGD0.01后actor发生更新，reference无grad、padding logp直接梯度0。真实采样ID、loss、参数变化与字节见输出。

\`\`\`mermaid
flowchart LR
 P[actor真实采样] --> D[保存token与old logp/value]
 D --> R[reference logp与终局规则]
 R --> A[回答mask与GAE]
 A --> U[PPO加value更新] --> C[参数与mask验收]
\`\`\`

这次初始reference与old相同，KL shaping为0，不能称已检验非零KL控制；更新后new/old比率范围另报。固定长度是本章任务结束条件，未测试真实EOS、开放语言质量或多epoch成功率。

## 15.4 工程检查顺序

先把单条无padding概率与批处理对齐，再验证每条终局奖励位置、GAE边界、冻结参数和loss分母。dropout/采样温度/top-k会改变概率口径，必须记录生成行为分布与训练分布；不能在不相同的概率上声称ratio=1。rollout后再更新，每epoch固定old量，定期重新采样。

参考：[InstructGPT方法](https://arxiv.org/html/2203.02155v1)、[TRL0.11.4 PPO文档](https://huggingface.co/docs/trl/v0.11.4/ppo_trainer)与[固定版本源码](https://github.com/huggingface/trl/blob/v0.11.4/trl/trainer/ppo_trainer.py)，查阅2026-10-13。该旧版本仅用作可核对实例，不称最新接口；本章没有调用TRL或复现其超参。

[^mask]: [回答mask](../../glossary.md#response-mask)。

## 15.5 思考题

1. 为什么需要分别保存old与reference概率？
2. 末尾奖励为什么不能统一放在数组最后一列？
3. 共享critic如何影响actor骨干？

> 📖 **参考答案**：[Q1](../../qa/15-llm-ppo-qa.md#q1) · [Q2](../../qa/15-llm-ppo-qa.md#q2) · [Q3](../../qa/15-llm-ppo-qa.md#q3)

## 15.6 代码与实际输出

在本书目录运行 `python scripts/run_exercises.py 15`。

<!-- CODE:exercises/05-rlhf/15_llm_ppo.py START -->
```python
"""CPU随机tiny HF Llama实际采样与一次token级PPO/value更新。"""
import copy
import torch
from transformers import LlamaConfig,LlamaForCausalLM


def main():
    torch.set_num_threads(1); torch.manual_seed(15)
    config=LlamaConfig(vocab_size=16,hidden_size=32,intermediate_size=64,num_hidden_layers=1,
                       num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=32,pad_token_id=0)
    config._attn_implementation='eager'
    actor=LlamaForCausalLM(config).eval(); reference=copy.deepcopy(actor).requires_grad_(False).eval()
    critic=torch.nn.Linear(32,1); lengths=torch.tensor([1,2,3,2]); ids=torch.zeros(4,5,dtype=torch.long)
    ids[:,:2]=torch.tensor([1,2]); attention=torch.zeros_like(ids); response_mask=torch.arange(3)[None,:]<lengths[:,None]
    with torch.no_grad():
        for i,length in enumerate(lengths.tolist()):
            for t in range(length):
                out=actor(input_ids=ids[i:i+1,:2+t],use_cache=False)
                token=torch.multinomial(out.logits[0,-1].softmax(-1),1)
                ids[i,2+t]=token[0]
            attention[i,:2+length]=1
    actions=ids[:,2:]
    def forward(model):
        out=model(input_ids=ids,attention_mask=attention,use_cache=False,output_hidden_states=True)
        logp=out.logits[:,1:4].log_softmax(-1).gather(-1,actions[...,None]).squeeze(-1)
        values=critic(out.hidden_states[-1][:,1:4]).squeeze(-1)
        return logp,values
    with torch.no_grad():
        old_logp,old_values=forward(actor); ref_logp,_=forward(reference)
        rewards=-.1*(old_logp-ref_logp)*response_mask
        final_token=actions.gather(1,(lengths-1)[:,None]).squeeze(1)
        scores=torch.where(final_token%2==0,1.,-1.)
        rewards[torch.arange(4),lengths-1]+=scores
        advantages=torch.zeros_like(old_values); tail=torch.zeros(4)
        for t in reversed(range(3)):
            terminal=lengths-1==t
            next_value=old_values[:,t+1] if t<2 else torch.zeros(4)
            delta=rewards[:,t]+(~terminal).float()*next_value-old_values[:,t]
            tail=(delta+.95*(~terminal).float()*tail)*response_mask[:,t]
            advantages[:,t]=tail
        targets=advantages+old_values
    before={n:p.detach().clone() for n,p in actor.named_parameters()}
    new_logp,values=forward(actor); new_logp.retain_grad()
    ratio=(new_logp-old_logp).exp(); assert torch.allclose(ratio[response_mask],torch.ones(8))
    policy=-torch.minimum(ratio*advantages,ratio.clamp(.8,1.2)*advantages)[response_mask].mean()
    value=(values-targets).square()[response_mask].mean(); loss=policy+.5*value
    optimizer=torch.optim.SGD(list(actor.parameters())+list(critic.parameters()),lr=.01)
    optimizer.zero_grad(); loss.backward(); assert new_logp.grad[~response_mask].abs().sum()==0
    optimizer.step()
    with torch.no_grad():
        after_logp,_=forward(actor); after_ratio=(after_logp-old_logp).exp()[response_mask]
    changed=max((p-before[n]).abs().max().item() for n,p in actor.named_parameters())
    assert changed>0 and all(p.grad is None for p in reference.parameters())
    print(f'actual CPU tiny Llama, prompt2, response_lengths={lengths.tolist()}, response_valid={response_mask.sum().item()}, sampled_response_IDs={actions.tolist()}, terminal_parity_rewards={scores.tolist()}')
    print(f'actual one update: policy_loss={policy.item():.6f}, value_MSE={value.item():.6f}, actor_parameter_max_change={changed:.6f}, padding_logp_grad=0, reference_grad=None, after_new_old_ratio_range=[{after_ratio.min():.6f},{after_ratio.max():.6f}]')
    print(f'actual tensor parameter bytes: actor={sum(p.numel()*p.element_size() for p in actor.parameters())}, shared_backbone_critic_head={sum(p.numel()*p.element_size() for p in critic.parameters())}, reference={sum(p.numel()*p.element_size() for p in reference.parameters())}; reward is rule, no RM weights')
    print('gamma1 lambda.95；末token奇偶为自定奖励、固定response长度非EOS任务；无真实语义、TRL调用或训练后质量提升结论。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/05-rlhf/15_llm_ppo.py END -->

<!-- OUTPUT:exercises/05-rlhf/outputs/15_llm_ppo.txt START -->
```text
actual CPU tiny Llama, prompt2, response_lengths=[1, 2, 3, 2], response_valid=8, sampled_response_IDs=[[12, 0, 0], [11, 7, 0], [9, 1, 4], [13, 5, 0]], terminal_parity_rewards=[1.0, -1.0, 1.0, -1.0]
actual one update: policy_loss=-0.184743, value_MSE=1.634609, actor_parameter_max_change=0.040526, padding_logp_grad=0, reference_grad=None, after_new_old_ratio_range=[0.901860,1.469261]
actual tensor parameter bytes: actor=41344, shared_backbone_critic_head=132, reference=41344; reward is rule, no RM weights
gamma1 lambda.95；末token奇偶为自定奖励、固定response长度非EOS任务；无真实语义、TRL调用或训练后质量提升结论。
```
<!-- OUTPUT:exercises/05-rlhf/outputs/15_llm_ppo.txt END -->
