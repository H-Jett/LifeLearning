"""CPU同步batch、两步表格Actor-Critic，真实TD更新。"""
import torch


def main():
    torch.set_num_threads(1); torch.manual_seed(9)
    actor=torch.nn.Parameter(torch.zeros(3,2)); critic=torch.nn.Parameter(torch.zeros(3))
    actor_opt=torch.optim.Adam([actor],lr=.02); critic_opt=torch.optim.Adam([critic],lr=.03)
    def exact(): return (actor.softmax(-1)[0,1]*actor.softmax(-1)[2,1]).item()
    before=exact()
    for step in range(800):
        initial=torch.zeros(64,dtype=torch.long)
        d0=torch.distributions.Categorical(logits=actor[initial]); a0=d0.sample(); next_state=a0+1
        d1=torch.distributions.Categorical(logits=actor[next_state]); a1=d1.sample()
        reward=((a0==1)&(a1==1)).float()
        v0=critic[initial]; v1=critic[next_state]
        targets=torch.stack([v1.detach(),reward],1)
        values=torch.stack([v0,v1],1)
        advantages=(targets-values).detach()
        logp=torch.stack([d0.log_prob(a0),d1.log_prob(a1)],1)
        actor_loss=-(logp*advantages).sum(1).mean()
        critic_loss=(targets-values).square().mean()
        actor_opt.zero_grad(); actor_loss.backward(); actor_opt.step()
        critic_opt.zero_grad(); critic_loss.backward(); critic_opt.step()
        if step in (0,99,799): print(f'actual update={step+1}, sample_reward={reward.mean().item():.6f}, critic_MSE={critic_loss.item():.6f}')
    after=exact(); assert after>.98
    probabilities=actor.softmax(-1).detach()
    true_v=torch.tensor([after,0.,probabilities[2,1]])
    print(f'actual CPU synchronous Actor-Critic:800 updates,64 episodes/update,1-step TD,gamma1; exact_success before={before:.6f}, after={after:.6f}, learned_V={critic.detach().tolist()}, true_current_V={true_v.tolist()}, max_value_error={(critic.detach()-true_v).abs().max().item():.6f}')
    print('三种决策状态为start/first_action0/first_action1，第二步后terminal；没有共享网络、异步worker、Gym或A3C成绩复现。')


if __name__=='__main__': main()
