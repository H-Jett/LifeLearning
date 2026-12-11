"""CPU独立seed的Bernoulli bandit；共享潜在奖励作配对比较。"""
from pathlib import Path
import numpy as np


def trial(seed,name):
    rng=np.random.default_rng(seed); means=np.array([.2,.5,.8])
    potential=rng.random((1000,3))<means; q=np.ones(3) if name=='optimistic' else np.zeros(3)
    n=np.ones(3) if name=='optimistic' else np.zeros(3); regret=[]; total=0
    choices=np.random.default_rng(seed+10000)
    for t in range(1000):
        if name=='ucb' and np.any(n==0): action=int(np.flatnonzero(n==0)[0])
        elif name=='ucb': action=int(np.argmax(q+np.sqrt(2*np.log(t+1)/n)))
        elif name=='epsilon' and choices.random()<.1: action=int(choices.integers(3))
        else: action=int(np.argmax(q))
        reward=float(potential[t,action]); total+=reward
        n[action]+=1; q[action]+=(reward-q[action])/n[action]
        regret.append(.8-means[action])
    return np.cumsum(regret),total


def main():
    curves={}; print('actual CPU stationary 3-arm Bernoulli: means=[.2,.5,.8], 100 independent seeds x1000 pulls')
    for name in ('greedy','epsilon','optimistic','ucb'):
        trials=[trial(seed,name) for seed in range(100)]
        final=np.array([x[0][-1] for x in trials]); curves[name]=np.mean([x[0] for x in trials],axis=0)
        print(f'{name}: pseudo_regret_mean={final.mean():.3f}, across_seed_SE={final.std(ddof=1)/10:.3f}, realized_reward_mean={np.mean([x[1] for x in trials]):.3f}')
    assert abs(curves['greedy'][-1]-600)<1e-8
    target=Path(__file__).resolve().parents[2]/'.exercise-artifacts'; target.mkdir(exist_ok=True)
    np.savez(target/'rl03_bandits.npz',**curves)
    print('pseudo-regret用已知均值评估而非用于agent；argmax确定性打破平局使零初始化纯贪心卡在arm0。无非平稳或LLM复现。')


if __name__=='__main__': main()
