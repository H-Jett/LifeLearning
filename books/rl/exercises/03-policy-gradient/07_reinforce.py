"""CPU真实REINFORCE更新；两步延迟奖励，精确枚举梯度对照。"""
import torch


def main():
    torch.set_num_threads(1); torch.manual_seed(7)
    theta=torch.tensor([.2,-.4],dtype=torch.float64,requires_grad=True)
    p=theta.sigmoid(); exact=p.prod(); true_grad=torch.autograd.grad(exact,theta)[0]
    samples=50000
    actions=torch.bernoulli(p.detach().expand(samples,2))
    reward=(actions==1).all(1).double()
    logp=torch.distributions.Bernoulli(logits=theta).log_prob(actions).sum(1)
    estimate=torch.autograd.grad((logp*reward).mean(),theta)[0]
    print(f'actual exact J={exact.item():.6f}, grad={true_grad.detach().tolist()}, sample REINFORCE grad={estimate.tolist()}, max_error={(estimate-true_grad).abs().max().item():.6f}, n={samples}')
    assert (estimate-true_grad).abs().max()<.005
    opt=torch.optim.SGD([theta],lr=.3); before=theta.sigmoid().prod().item()
    for _ in range(200):
        distribution=torch.distributions.Bernoulli(logits=theta)
        actions=distribution.sample((256,)); reward=(actions==1).all(1).double()
        loss=-(distribution.log_prob(actions).sum(1)*reward).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    after=theta.sigmoid().prod().item(); assert after>.95
    print(f'actual CPU 200 REINFORCE updates,batch256,SGD.3, gamma1: exact expected reward before={before:.6f}, after={after:.6f}, action1_probabilities={theta.sigmoid().detach().tolist()}')
    print('state=(time,history)，策略只使用time；奖励仅两步均选1时为1，无baseline或critic、无控制benchmark。')


if __name__=='__main__': main()
