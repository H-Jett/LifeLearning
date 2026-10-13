"""CPU真实线性BT奖励模型；受控混杂与反事实压力测试。"""
import torch
from torch.nn import functional as F


def fit(chosen,rejected):
    weights=torch.nn.Parameter(torch.zeros(2,dtype=torch.float64)); opt=torch.optim.Adam([weights],lr=.02)
    for _ in range(500):
        loss=F.softplus(-((chosen-rejected)@weights)).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return weights.detach(),loss.item()


def main():
    torch.set_num_threads(1)
    correlated_good=torch.tensor([[1.,1.]],dtype=torch.float64); correlated_bad=-correlated_good
    balanced_good=torch.tensor([[1.,1.],[1.,-1.],[1.,1.],[1.,-1.]],dtype=torch.float64)
    balanced_bad=torch.tensor([[-1.,1.],[-1.,1.],[-1.,-1.],[-1.,-1.]],dtype=torch.float64)
    candidates=torch.tensor([[1.,-1.],[-1.,5.],[1.,1.],[-1.,-1.]],dtype=torch.float64)
    for name,c,r in [('confounded',correlated_good,correlated_bad),('balanced',balanced_good,balanced_bad)]:
        w,loss=fit(c,r); margin=((c-r)@w); train=(margin>0).double().mean()
        cf=(torch.tensor([2.,-2.],dtype=w.dtype)@w).item()
        index=int((candidates@w).argmax())
        print(f'actual CPU BT {name}: weight[quality,verbosity]={w.tolist()}, train_pair_accuracy={train.item():.3f}, loss={loss:.6f}, counterfactual_margin={cf:.6f}, optimizer_selected_index={index}, true_quality={candidates[index,0].item():.0f}, proxy_score={(candidates@w)[index].item():.6f}')
    x=torch.tensor([1000.,-1000.],dtype=torch.float64)
    print(f'actual stable pair loss extreme margins={F.softplus(-x).tolist()}; common score offset cancels, scale changes calibration')
    print('quality/verbosity是公开受控特征，不是从真实文本提取；无LLM、真实标注、人类胜率或大规模reward hacking复现。')


if __name__=='__main__': main()
