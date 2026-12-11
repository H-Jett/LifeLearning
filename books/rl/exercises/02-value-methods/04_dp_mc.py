"""CPU有限吸收链：策略迭代与first-visit MC；独立线性方程。"""
import numpy as np


def transition(s,a):
    next_state=s+(-1 if a==0 else 1)
    return next_state,1. if next_state==4 else -.05


def evaluate(policy):
    p=np.zeros((3,3)); r=np.zeros(3)
    for s in range(1,4):
        for a in (0,1):
            ns,reward=transition(s,a); r[s-1]+=policy[s-1,a]*reward
            if ns not in (0,4): p[s-1,ns-1]+=policy[s-1,a]
    return np.r_[0,np.linalg.solve(np.eye(3)-.9*p,r),0]


def main():
    policy=np.full((3,2),.5); fixed=evaluate(policy)
    for step in range(5):
        v=evaluate(policy); new=np.zeros_like(policy)
        for s in range(1,4):
            q=[transition(s,a)[1]+.9*v[transition(s,a)[0]] for a in (0,1)]
            new[s-1,np.argmax(q)]=1.
        if np.array_equal(new,policy): break
        policy=new
    best=evaluate(policy); assert np.max(abs(best[1:4]-[.715,.85,1]))<1e-12
    print(f'actual CPU equal-policy V={fixed}; policy_iteration stable_after={step+1} evaluations, actions={policy.argmax(1)}, optimal_V={best}')
    rng=np.random.default_rng(4); estimates=[[] for _ in range(5)]
    for _ in range(20000):
        s=1; states=[]; rewards=[]
        while s not in (0,4):
            states.append(s); s,r=transition(s,int(rng.integers(2))); rewards.append(r)
        g=0.; returns=np.zeros(len(states))
        for t in reversed(range(len(states))): g=rewards[t]+.9*g; returns[t]=g
        for state in set(states): estimates[state].append(returns[states.index(state)])
    for s in range(1,4):
        values=np.array(estimates[s]); se=values.std(ddof=1)/np.sqrt(len(values))
        print(f'actual first-visit MC state={s}: visits={len(values)}, mean={values.mean():.6f}, SE={se:.6f}, exact={fixed[s]:.6f}')
        assert abs(values.mean()-fixed[s])<5*se
    print('DP知道模型，MC只用采样奖励；全部episode自然吸收结束，无截断当终止。未运行Gym/Atari。')


if __name__=='__main__': main()
