"""CPU真实小DQN：在线交互、replay、冻结target，与解析链对照。"""
import copy
from collections import deque
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def main():
    torch.set_num_threads(1); torch.manual_seed(6); rng=np.random.default_rng(6)
    net=nn.Sequential(nn.Linear(5,32),nn.ReLU(),nn.Linear(32,2))
    target=copy.deepcopy(net).requires_grad_(False); opt=torch.optim.Adam(net.parameters(),lr=.003)
    replay=deque(maxlen=1000); features=torch.eye(5); state=1; history=[]
    for step in range(3000):
        with torch.no_grad(): greedy=int(net(features[state]).argmax())
        action=int(rng.integers(2)) if rng.random()<.2 else greedy
        ns=state+(-1 if action==0 else 1); reward=1. if ns==4 else -.05; done=ns in (0,4)
        replay.append((state,action,reward,ns,done))
        state=int(rng.integers(1,4)) if done else ns
        if len(replay)>=32:
            indices=rng.integers(len(replay),size=32); b=[replay[int(i)] for i in indices]
            s,a,r,next_s,terminal=map(torch.tensor,zip(*b))
            with torch.no_grad(): y=r+.9*(~terminal)*target(features[next_s]).max(-1).values
            q=net(features[s]).gather(1,a[:,None]).squeeze(1)
            loss=F.smooth_l1_loss(q,y); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            history.append(loss.item())
        if (step+1)%100==0: target.load_state_dict(net.state_dict())
    v=np.array([0,.715,.85,1,0])
    exact=np.array([[-.05+.9*v[s-1],(1 if s==3 else -.05)+.9*v[s+1]] for s in (1,2,3)])
    with torch.no_grad(): got=net(features[1:4]).numpy()
    error=abs(got-exact).max(); assert error<.05
    assert all(p.grad is None for p in target.parameters())
    print(f'actual CPU neural DQN,3000 transitions,replay1000,batch32,hard_target100: Q={got}, max_error={error:.6f}, greedy={got.argmax(1)}, first_loss={history[0]:.6f}, last_loss={history[-1]:.6f}, target_grad=None')
    online=np.array([3.,5.]); target_values=np.array([8.,2.])
    print(f'declared next estimates: DQN target=.3+.9*8={.3+.9*8:.3f}; DoubleDQN chooses online action1 then target2 =>{.3+.9*2:.3f}')
    noise=rng.normal(size=(100000,2))
    print(f'actual independent zero-mean noisy values: E[max] sample={noise.max(1).mean():.6f} vs true max0')
    print('没有Atari/CartPole复现、target/replay消融或多seed收敛声明；DoubleDQN只验证目标差异。')


if __name__=='__main__': main()
