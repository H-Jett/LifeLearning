"""CPU真实组内策略更新、零方差与长度归一化/非负KL估计对照。"""
import torch


def group_advantages(rewards):
    return (rewards-rewards.mean(-1,keepdim=True))/(rewards.std(-1,unbiased=False,keepdim=True)+1e-8)


def main():
    torch.set_num_threads(1); torch.manual_seed(17); dtype=torch.float64
    declared=torch.tensor([[0.,0.,1.,1.],[1.,1.,1.,1.]],dtype=dtype)
    print('actual population-std group advantages:',group_advantages(declared).tolist())
    assert group_advantages(declared)[1].abs().sum()==0
    theta=torch.nn.Parameter(torch.zeros(2,dtype=dtype)); optimizer=torch.optim.SGD([theta],lr=.3)
    targets=torch.tensor([0.,1.],dtype=dtype)[:,None]
    for _ in range(100):
        dist=torch.distributions.Bernoulli(logits=theta[:,None].expand(2,8))
        actions=dist.sample(); old=dist.log_prob(actions).detach()
        rewards=(actions==targets).double(); advantage=group_advantages(rewards)
        ratio=(dist.log_prob(actions)-old).exp()
        loss=-torch.minimum(ratio*advantage,ratio.clamp(.8,1.2)*advantage).mean()
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    success=torch.stack([1-theta[0].sigmoid(),theta[1].sigmoid()])
    assert success.min()>.9
    print(f'actual CPU 100 fresh group updates,prompts2,G8,SGD.3,betaKL0,no critic: exact_success .5->{success.detach().tolist()}')
    mask=torch.tensor([[1.,0.,0.,0.],[1.,1.,1.,1.]],dtype=dtype)
    a=torch.tensor([1.,-1.],dtype=dtype)[:,None]; parameter=torch.zeros(2,dtype=dtype,requires_grad=True)
    contribution=parameter[:,None].exp()*a*mask
    sequence=-((contribution.sum(-1)/mask.sum(-1)).mean())
    token=-contribution.sum()/mask.sum()
    seqgrad=torch.autograd.grad(sequence,parameter,retain_graph=True)[0]
    tokgrad=torch.autograd.grad(token,parameter)[0]
    print(f'actual length1/4 objective gradients: sequence_mean={seqgrad.tolist()}, global_token_mean={tokgrad.tolist()}')
    p=torch.tensor([.2,.8],dtype=dtype); ref=torch.tensor([.5,.5],dtype=dtype)
    ratio=ref/p; k3=ratio-ratio.log()-1; exact=(p*(p.log()-ref.log())).sum()
    estimate=(p*k3).sum(); assert abs(estimate-exact)<1e-12
    print(f'exact current-distribution expectation: nonnegative_k3={k3.tolist()}, E[k3]={estimate:.6f}, new_reference_KL={exact:.6f}')
    print('组std是本例population约定；一次新数据更新不检验off-policy多epoch修正，无DeepSeek/TRL/LLM性能复现。')


if __name__=='__main__': main()
