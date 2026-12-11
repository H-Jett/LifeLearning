"""CPU表格Q-learning实际更新、解析最优值及Sarsa/终止目标对照。"""
import numpy as np


def main():
    rng=np.random.default_rng(5); q=np.zeros((5,2)); gamma=.9
    counts=np.zeros_like(q)
    for episode in range(12000):
        s=int(rng.integers(1,4))
        while s not in (0,4):
            a=int(rng.integers(2)) if rng.random()<.2 else int(q[s].argmax())
            ns=s+(-1 if a==0 else 1); reward=1. if ns==4 else -.05
            terminal=ns in (0,4); counts[s,a]+=1
            alpha=1/counts[s,a]**.6
            target=reward+(0 if terminal else gamma*q[ns].max())
            q[s,a]+=alpha*(target-q[s,a]); s=ns
    v=np.array([0,.715,.85,1,0])
    exact=np.array([[(-.05 if s-1!=4 else 1)+gamma*v[s-1],(1 if s+1==4 else -.05)+gamma*v[s+1]] for s in (1,2,3)])
    error=np.max(abs(q[1:4]-exact))
    assert error<.015
    print(f'actual CPU Q-learning12000 episodes, epsilon=.2, visit_count^-0.6; Q={q[1:4]}, min_visits={counts[1:4].min():.0f}, vs_exact_max_error={error:.6f}, greedy={q[1:4].argmax(1)}')
    next_q=np.array([2.,5.]); reward=.3
    print(f'declared next_Q={next_q}: Q-learning_target={reward+gamma*next_q.max():.3f}, Sarsa_if_next_action0={reward+gamma*next_q[0]:.3f}')
    print(f'termination_target={reward:.3f}; external_truncation_target={reward+gamma*5:.3f}; wrong_zero_tail={reward:.3f}')
    print('实际学的是表格确定性链；不证明函数逼近/固定学习率普遍收敛。')


if __name__=='__main__': main()
