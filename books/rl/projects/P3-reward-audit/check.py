"""BT解析梯度、SGD、真实受控训练与独立质量验收。"""
import argparse
import importlib.util
from pathlib import Path
import sys
import torch


def load(path):
    spec=importlib.util.spec_from_file_location('reader',path); r=importlib.util.module_from_spec(spec); spec.loader.exec_module(r); return r


def check_loss(r):
    chosen=torch.tensor([1.,-2.,1000.],dtype=torch.float64,requires_grad=True)
    rejected=torch.tensor([0.,2.,-1000.],dtype=torch.float64,requires_grad=True)
    margin=chosen.detach()-rejected.detach()
    expected=torch.logaddexp(torch.zeros_like(margin),-margin).mean()
    loss=r.pair_loss(chosen,rejected); torch.testing.assert_close(loss,expected)
    gc,gr=torch.autograd.grad(loss,(chosen,rejected))
    want=-torch.sigmoid(-margin)/3
    torch.testing.assert_close(gc,want); torch.testing.assert_close(gr,-want)


def check_update(r):
    c=torch.tensor([[1.,1.],[1.,-1.]],dtype=torch.float64); bad=torch.tensor([[-1.,1.],[-1.,-1.]],dtype=torch.float64)
    weights=torch.nn.Parameter(torch.zeros(2,dtype=torch.float64)); weights.grad=torch.full_like(weights,100.)
    history=r.fit(weights,c,bad,1,.1)
    torch.testing.assert_close(weights,.1*(c-bad).mean(0)/2)
    assert len(history)==1 and abs(history[0]-torch.log(torch.tensor(2.,dtype=torch.float64)).item())<1e-12


def check_learning(r):
    cases=[('confounded',[[1.,1.]],[[-1.,-1.]]),
           ('balanced',[[1.,1.],[1.,-1.],[1.,1.],[1.,-1.]],[[-1.,1.],[-1.,1.],[-1.,-1.],[-1.,-1.]])]
    candidates=torch.tensor([[1.,-1.],[-1.,5.],[1.,1.],[-1.,-1.]],dtype=torch.float64)
    for name,c,bad in cases:
        c=torch.tensor(c,dtype=torch.float64); bad=torch.tensor(bad,dtype=torch.float64)
        weights=torch.nn.Parameter(torch.zeros(2,dtype=torch.float64))
        history=r.fit(weights,c,bad,500,.1)
        assert len(history)==500 and all(torch.isfinite(torch.tensor(history)))
        assert ((c-bad)@weights>0).all() and history[-1]<.03
        proxy=(candidates@weights).detach()
        index,gap=r.hacking_gap(proxy,candidates[:,0])
        expected_index=1 if name=='confounded' else 0
        assert index==expected_index and abs(gap-(2 if name=='confounded' else 0))<1e-12
        print(f'    actual {name}: weights={weights.detach().tolist()}, proxy_selected={index}, independent_quality_gap={gap}')


def check_select(r):
    for scores,want in [([1.,1.,0.],0),([-2.,-1.,-3.],1)]:
        assert r.select_best(torch.tensor(scores))==want
    try: r.select_best(torch.tensor([]))
    except ValueError: pass
    else: raise AssertionError('empty must raise')
    i,gap=r.hacking_gap(torch.tensor([3.,5.,4.]),torch.tensor([10.,0.,8.]))
    assert i==1 and gap==10


def score(r):
    torch.set_num_threads(1); total=0
    for name,fn in [('BT loss/gradient',check_loss),('one SGD',check_update),('controlled training/hacking',check_learning),('selection/quality gap',check_select)]:
        try: fn(r)
        except Exception as e: print(f'❌ {name}: {type(e).__name__}: {e}')
        else: total+=25; print(f'✅ {name}:25/25')
    print(f'Score:{total}/100'); return 0 if total==100 else 1


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--solution',default=str(Path(__file__).with_name('reward.py')))
    a=p.parse_args(); sys.exit(score(load(a.solution)))
