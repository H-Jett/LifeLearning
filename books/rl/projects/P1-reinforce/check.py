"""独立解析式/梯度/SGD与期望回报验收，无参考实现落盘。"""
import argparse
import importlib.util
from pathlib import Path
import sys
import torch


def load(path):
    spec=importlib.util.spec_from_file_location('reader',path)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module


def check_returns(r):
    rewards=torch.tensor([[1.,2.,3.],[-1.,0.,4.]],dtype=torch.float64)
    for gamma in (0.,.7,1.):
        want=torch.stack([sum(gamma**(k-t)*rewards[:,k] for k in range(t,3)) for t in range(3)],1)
        torch.testing.assert_close(r.returns(rewards,gamma),want)


def check_loss(r):
    lp=torch.tensor([[-.2,-.7],[-.3,-.1]],dtype=torch.float64,requires_grad=True)
    w=torch.tensor([[2.,-1.],[0.,4.]],dtype=torch.float64,requires_grad=True)
    loss=r.reinforce_loss(lp,w)
    assert abs(loss.item()-.05)<1e-12
    g=torch.autograd.grad(loss,(lp,w),allow_unused=True)
    torch.testing.assert_close(g[0],-w.detach()/2)
    assert g[1] is None or torch.equal(g[1],torch.zeros_like(w))


def check_update(r):
    theta=torch.nn.Parameter(torch.tensor([.2,-.4],dtype=torch.float64)); old=theta.detach().clone()
    actions=torch.tensor([[1.,1.],[0.,1.],[1.,0.]],dtype=torch.float64)
    rewards=torch.tensor([[0.,1.],[0.,0.],[0.,0.]],dtype=torch.float64)
    p=old.sigmoid(); grad=(p-actions[0])/3
    expected_loss=-torch.log(p).sum()/3
    theta.grad=torch.full_like(theta,100.)  # 必须清理stale grad。
    loss=r.update(theta,actions,rewards,.3)
    assert abs(loss-expected_loss.item())<1e-12
    torch.testing.assert_close(theta,old-.3*grad)


def check_train(r):
    for seed in (40,41):
        theta=torch.nn.Parameter(torch.zeros(2,dtype=torch.float64))
        history=r.train(theta,200,256,.3,seed)
        expected=theta.sigmoid().prod().item()
        print(f'    actual online seed={seed}: expected_success={expected:.6f}')
        assert len(history)==200 and all(torch.isfinite(torch.tensor(history)))
        assert expected>.93


def score(r):
    torch.set_num_threads(1); total=0
    for name,fn in [('returns',check_returns),('loss/gradient/detach',check_loss),('one SGD/stale grad',check_update),('online learning',check_train)]:
        try: fn(r)
        except Exception as e: print(f'❌ {name}: {type(e).__name__}: {e}')
        else: total+=25; print(f'✅ {name}:25/25')
    print(f'Score:{total}/100'); return 0 if total==100 else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--solution',default=str(Path(__file__).with_name('reinforce.py')))
    args=parser.parse_args(); sys.exit(score(load(args.solution)))
