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
