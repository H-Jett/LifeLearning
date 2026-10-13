"""CPU裁剪值/梯度、未采样动作KL反例与真实小PPO更新。"""
import torch


def main():
    torch.set_num_threads(1); torch.manual_seed(11); dtype=torch.float64
    ratios=torch.tensor([.5,.9,1.1,1.5]*2,dtype=dtype,requires_grad=True)
    advantage=torch.tensor([1.]*4+[-1.]*4,dtype=dtype)
    values=torch.minimum(ratios*advantage,ratios.clamp(.8,1.2)*advantage)
    grad=torch.autograd.grad(values.sum(),ratios)[0]
    assert grad.tolist()==[1.,1.,1.,0.,0.,-1.,-1.,-1.]
    print('actual clip objective values=',values.detach().tolist(),'; derivative wrt ratio=',grad.tolist())
    old=torch.tensor([.001,.499,.5],dtype=dtype); new=torch.tensor([.4,.499,.101],dtype=dtype)
    print(f'negative sample-only check: action1 ratio={new[1]/old[1]:.3f}, full_old_new_KL={(old*(old.log()-new.log())).sum().item():.6f}')
    theta=torch.nn.Parameter(torch.zeros((),dtype=dtype)); opt=torch.optim.SGD([theta],lr=.5)
    for iteration in range(30):
        with torch.no_grad():
            old_theta=theta.detach().clone(); old_dist=torch.distributions.Bernoulli(logits=old_theta)
            actions=old_dist.sample((256,)); old_logp=old_dist.log_prob(actions)
            advantages=actions-old_theta.sigmoid()
        for _ in range(4):
            current=torch.distributions.Bernoulli(logits=theta)
            ratio=(current.log_prob(actions)-old_logp).exp()
            loss=-torch.minimum(ratio*advantages,ratio.clamp(.8,1.2)*advantages).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    expected=theta.sigmoid().item(); assert expected>.9
    print(f'actual CPU PPO-style bandit:30 fresh batches x4 epochs,batch256,SGD.5,clip.2; exact_expected_reward .5->{expected:.6f}')
    print('无critic/GAE，多epoch内old_logp固定；clip不硬约束概率比率、所有状态KL或回报改善。')


if __name__=='__main__': main()
