"""CPU float64：验证隔离packing的输出/梯度，统计padding和模拟DP预算。"""
import copy
import torch
from torch import nn
from torch.nn import functional as F


class TinyAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.position=nn.Embedding(32,12)
        self.qkv=nn.Linear(12,36)
        self.head=nn.Linear(12,17)

    def forward(self,x,position,allowed):
        h=x+self.position(position)
        q,k,v=self.qkv(h).chunk(3,-1)
        a=(q@k.T/12**.5).masked_fill(~allowed,float('-inf')).softmax(-1)
        return self.head(h+a@v)


def main():
    torch.set_num_threads(1); torch.manual_seed(18)
    model=TinyAttention().double(); separate=copy.deepcopy(model)
    lengths=[5,9,4]; inputs=[torch.randn(n,12,dtype=torch.float64) for n in lengths]
    # 每段前缀（含假定视觉位置）不监督，最后两位置为答案。
    labels=[]
    for n in lengths:
        y=torch.full((n,),-100); y[-2:]=torch.randint(0,17,(2,)); labels.append(y)
    ids=torch.cat([torch.full((n,),i) for i,n in enumerate(lengths)])
    pos=torch.cat([torch.arange(n) for n in lengths]); x=torch.cat(inputs); y=torch.cat(labels)
    causal=torch.ones(len(x),len(x),dtype=torch.bool).tril()
    allowed=causal & (ids[:,None]==ids[None,:])
    packed=model(x,pos,allowed)
    out=[separate(t,torch.arange(len(t)),torch.ones(len(t),len(t),dtype=torch.bool).tril()) for t in inputs]
    reference=torch.cat(out)
    loss=F.cross_entropy(packed[:-1],y[1:],ignore_index=-100,reduction='sum')/6
    ref_loss=sum(F.cross_entropy(o[:-1],t[1:],ignore_index=-100,reduction='sum') for o,t in zip(out,labels))/6
    loss.backward(); ref_loss.backward()
    err=(packed-reference).abs().max().item()
    grad=max((p.grad-r.grad).abs().max().item() for p,r in zip(model.parameters(),separate.parameters()))
    assert err<1e-12 and grad<1e-12 and abs(loss.item()-ref_loss.item())<1e-12
    leak=(model(x,pos,causal)-reference).abs().max().item()
    wrong_pos=(model(x,torch.arange(len(x)),allowed)-reference).abs().max().item()
    assert leak>1e-4 and wrong_pos>1e-4
    print(f'packing lengths={lengths}, effective_targets=6, logits_max_error={err:.3e}, gradient_max_error={grad:.3e}, loss={loss.item():.6f}')
    print(f'negative controls: cross_sample_attention_error={leak:.6f}, unreset_absolute_position_error={wrong_pos:.6f}')
    # 若全token监督，直接拼接后shift会多出跨段预测；必须屏蔽后段首位置。
    naive=len(x)-1; safe=sum(n-1 for n in lengths)
    print(f'all-token teaching case: naive_shift_targets={naive}, safe_with_boundaries={safe}, extra_boundary_targets={naive-safe}')
    print(f'dense packed score entries={len(x)**2}; separate sum(n^2)={sum(n*n for n in lengths)}; block mask alone does not skip dense matmul')

    # 人工视觉+文本token预算，只统计slots，不计时。
    totals=[16+8,256+8,32+16,128+16,16+12,256+12,32+20,128+20]
    def slots(order):
        return sum(2*max(order[i:i+2]) for i in range(0,len(order),2))
    plain=slots(totals); bucket=slots(sorted(totals)); useful=sum(totals)
    print(f'lengths={totals}, useful={useful}, original_padded_slots={plain}, bucketed_slots={bucket}, utilization={useful/plain:.4f}->{useful/bucket:.4f}')
    costs=[n*n for n in totals]
    round_robin=[sum(costs[r::2]) for r in range(2)]
    loads=[0,0]; assignment=[[],[]]
    for i in sorted(range(len(costs)),key=lambda i:costs[i],reverse=True):
        r=min(range(2),key=lambda k:loads[k]); loads[r]+=costs[i]; assignment[r].append(i)
    print(f'SIMULATED attention-cost DP: round_robin={round_robin}, greedy={loads}, greedy_indices={assignment}; proxy only, not latency')

    # 普通DDP平均梯度的代数模型；两rank监督量不同。
    targets=[torch.tensor([0.,0.],dtype=torch.float64),torch.ones(5,dtype=torch.float64)]
    def gradient(mode):
        p=torch.tensor(.2,dtype=torch.float64,requires_grad=True)
        sums=[((p-t)**2).sum() for t in targets]
        if mode=='global': z=sum(sums)/7
        elif mode=='wrong': z=sum(s/len(t) for s,t in zip(sums,targets))/2
        else: z=sum(s/len(t)*(2*len(t)/7) for s,t in zip(sums,targets))/2
        return torch.autograd.grad(z,p)[0].item()
    g=gradient('global'); wrong=gradient('wrong'); corrected=gradient('corrected')
    assert abs(g-corrected)<1e-12 and abs(g-wrong)>.1
    print(f'SIMULATED DDP average: target_counts=[2,5], global_token_mean_grad={g:.6f}, mean_of_local_means={wrong:.6f}, count_weighted_grad={corrected:.6f}')
    print('无真实图像编码/FlashAttention变长kernel/分布式执行/吞吐测量；随机attention只验证packing语义。')


if __name__=='__main__': main()
