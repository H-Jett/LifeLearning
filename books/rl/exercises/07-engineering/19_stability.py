"""CPU真实代理目标优化轨迹：奖励/KL/熵与独立质量分离。"""
from pathlib import Path
import numpy as np
import torch


def main():
    torch.set_num_threads(1); dtype=torch.float64
    reference=torch.tensor([.8,.1,.1],dtype=dtype)
    proxy=torch.tensor([1.,1.2,2.],dtype=dtype); true=torch.tensor([1.,.5,0.],dtype=dtype)
    curves={}
    for beta in (0.,.2,2.):
        theta=torch.nn.Parameter(reference.log().clone()); opt=torch.optim.Adam([theta],lr=.05); rows=[]
        for _ in range(200):
            logp=theta.log_softmax(0); p=logp.exp(); kl=(p*(logp-reference.log())).sum()
            score=(p*proxy).sum(); quality=(p*true).sum(); entropy=-(p*logp).sum()
            rows.append([score.item(),quality.item(),kl.item(),entropy.item()])
            loss=-score+beta*kl; opt.zero_grad(); loss.backward(); opt.step()
        curves['beta_'+str(beta)]=np.array(rows)
        print(f'actual CPU population reward optimization beta={beta}: proxy {rows[0][0]:.6f}->{rows[-1][0]:.6f}, independent_quality {rows[0][1]:.6f}->{rows[-1][1]:.6f}, KL={rows[-1][2]:.6f}, entropy={rows[-1][3]:.6f}')
    assert curves['beta_0.0'][-1,1]<.05 and curves['beta_0.0'][-1,0]>1.95
    half=torch.tensor([20.],dtype=torch.float16).exp(); full=torch.tensor([20.],dtype=torch.float32).exp()
    print(f'actual exp(logratio20): FP16_finite={torch.isfinite(half).item()}, FP32_finite={torch.isfinite(full).item()}')
    parameter=torch.nn.Parameter(torch.tensor(1.)); before=parameter.detach().clone()
    nonfinite=parameter*float('inf')
    if torch.isfinite(nonfinite): raise AssertionError('expected nonfinite')
    assert torch.equal(parameter,before)
    print('nonfinite loss检查在backward/step前拒绝，本例参数未更新；不把裁剪梯度当修复inf。')
    target=Path(__file__).resolve().parents[2]/'.exercise-artifacts'; target.mkdir(exist_ok=True)
    np.savez(target/'rl19_stability.npz',**curves)
    print('本例枚举三候选目标，不是PPO/GRPO实训；奖励代理人为错设，KL限制偏移但不修正错误代理。')


if __name__=='__main__': main()
