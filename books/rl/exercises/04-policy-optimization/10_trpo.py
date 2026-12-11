"""CPU精确categorical带KL约束的一次局部自然梯度与回溯。"""
import torch


def main():
    torch.set_num_threads(1); dtype=torch.float64
    old=torch.tensor([.3,-.2],dtype=dtype); reward=torch.tensor([0.,1.,2.],dtype=dtype)
    def probs(theta): return torch.cat([theta,theta.new_zeros(1)]).softmax(0)
    p0=probs(old); baseline=(p0*reward).sum(); advantage=reward-baseline
    def surrogate(theta): return (probs(theta)*advantage).sum()
    def kl(theta):
        p=probs(theta); return (p0*(p0.log()-p.log())).sum()
    g=torch.func.grad(surrogate)(old); h=torch.func.hessian(kl)(old)
    direction=torch.linalg.solve(h+1e-5*torch.eye(2,dtype=dtype),g)
    delta=.01; full=direction*torch.sqrt(2*delta/(direction@h@direction))
    print(f'actual CPU local quadratic={.5*(full@h@full).item():.6f}, exact_old_new_KL={kl(old+full).item():.6f}, budget={delta}')
    for i in range(10):
        fraction=.5**i; candidate=old+fraction*full
        if kl(candidate)<=delta and surrogate(candidate)>0: break
    else: raise AssertionError('no accepted step')
    print(f'actual accepted backtrack_fraction={fraction:.3f}, KL={kl(candidate).item():.6f}, exact_expected_reward before={baseline.item():.6f}, after={(probs(candidate)*reward).sum().item():.6f}')
    assert kl(candidate)<=delta and surrogate(candidate)>0
    far=old+50*g
    print(f'negative control large unconstrained gradient step: KL={kl(far).item():.6f}, probs={probs(far).tolist()}')
    print('只解单状态bandit的2维局部问题，显式Hessian/solve；没有大网络CG、状态分布变化或TRPO控制性能复现。')


if __name__=='__main__': main()
