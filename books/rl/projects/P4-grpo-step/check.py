"""独立统计/分段导数/前缀概率/真实HF SGD参数对齐。"""
import argparse
import copy
import importlib.util
from pathlib import Path
import sys
import numpy as np
import torch
from transformers import LlamaConfig,LlamaForCausalLM


def load(path):
    spec=importlib.util.spec_from_file_location('reader',path); r=importlib.util.module_from_spec(spec); spec.loader.exec_module(r); return r


def check_groups(r):
    values=torch.tensor([[0.,0.,1.,1.],[1.,1.,1.,1.]],dtype=torch.float64,requires_grad=True)
    a=r.group_advantages(values); x=values.detach().numpy()
    expected=(x-x.mean(1,keepdims=True))/(x.std(1,keepdims=True)+1e-8)
    torch.testing.assert_close(a,torch.tensor(expected))
    assert not a.requires_grad
    try: r.group_advantages(torch.zeros(2,1))
    except ValueError: pass
    else: raise AssertionError('G1 must fail')


def model_and_batch():
    torch.manual_seed(44)
    c=LlamaConfig(vocab_size=8,hidden_size=16,intermediate_size=32,num_hidden_layers=1,
                  num_attention_heads=2,num_key_value_heads=1,max_position_embeddings=16,pad_token_id=0)
    c._attn_implementation='eager'; m=LlamaForCausalLM(c).eval()
    ids=torch.tensor([[1,2,3,0],[1,2,4,6],[1,5,3,0],[1,5,4,6]])
    attention=torch.tensor([[1,1,1,0],[1,1,1,1],[1,1,1,0],[1,1,1,1]])
    mask=torch.tensor([[0,1,0],[0,1,1],[0,1,0],[0,1,1]],dtype=torch.bool)
    return m,{'input_ids':ids,'attention_mask':attention,'response_mask':mask}


def oracle_logp(m,b):
    out=m(input_ids=b['input_ids'],attention_mask=b['attention_mask'],use_cache=False).logits
    return out[:,:-1].log_softmax(-1).gather(-1,b['input_ids'][:,1:,None]).squeeze(-1)


def check_logps(r):
    m,b=model_and_batch(); got=r.token_logps(m,b['input_ids'],b['attention_mask'])
    assert got.shape==(4,3)
    # 每个有效目标独立短前缀前向，不与完整batch共享shift实现。
    for row in range(4):
        for col in torch.where(b['response_mask'][row])[0].tolist():
            logits=m(input_ids=b['input_ids'][row:row+1,:col+1],use_cache=False).logits[0,-1]
            expected=logits.log_softmax(0)[b['input_ids'][row,col+1]]
            torch.testing.assert_close(got[row,col],expected,rtol=1e-5,atol=1e-6)


def check_loss(r):
    ratio=torch.tensor([[.5,.9,1.5],[.5,1.1,1.5]],dtype=torch.float64)
    new=ratio.log().requires_grad_(); old=torch.zeros_like(new,requires_grad=True)
    ref=torch.full_like(new,-.2,requires_grad=True); a=torch.tensor([1.,-1.],dtype=torch.float64,requires_grad=True)
    mask=torch.tensor([[1,1,0],[1,1,1]],dtype=torch.bool)
    loss=r.grpo_loss(new,old,ref,a,mask,.2,.1)
    active=((a[:,None]>0)&(ratio<1.2))|((a[:,None]<0)&(ratio>.8))
    policy=torch.where(active,ratio*a[:,None],torch.where(a[:,None]>0,1.2*a[:,None],.8*a[:,None]))
    q=(ref.detach()-new.detach()).exp(); k3=q-q.log()-1
    expected=((-policy.detach()+.1*k3)*mask).sum(1)/mask.sum(1)
    torch.testing.assert_close(loss,expected.mean())
    grads=torch.autograd.grad(loss,(new,old,ref,a),allow_unused=True)
    gradient=(-ratio*a.detach()[:,None]*active+.1*(1-q))*mask/mask.sum(1)[:,None]/2
    torch.testing.assert_close(grads[0],gradient)
    assert all(g is None or g.abs().sum()==0 for g in grads[1:])
    try: r.grpo_loss(new,old,ref,a,torch.zeros_like(mask),.2,.1)
    except ValueError: pass
    else: raise AssertionError('empty sequence must fail')


def check_step(r):
    m,b=model_and_batch(); gold=copy.deepcopy(m); ref=copy.deepcopy(m).requires_grad_(False)
    with torch.no_grad(): ref.lm_head.weight[3].add_(.03)
    with torch.no_grad(): old=oracle_logp(m,b); reference=oracle_logp(ref,b)
    a=torch.tensor([1.,-1.,-1.,1.]); mask=b['response_mask']; counts=mask.sum(1)
    # 比率1附近，裁剪policy梯度等于负优势乘logp；独立局部线性目标。
    logp=oracle_logp(gold,b); q=(reference-logp).exp()
    local=(-logp*a[:,None]+.1*(q-(reference-logp)-1))*mask
    optimizer=torch.optim.SGD(gold.parameters(),lr=.02)
    optimizer.zero_grad(); (local.sum(1)/counts).mean().backward(); optimizer.step()
    initial={n:p.detach().clone() for n,p in m.named_parameters()}
    loss=r.step(m,b,old,reference,a,.02,.2,.1)
    expected_value=((-a[:,None]+.1*((reference-old).exp()-(reference-old)-1))*mask).sum(1)/counts
    assert abs(loss-expected_value.mean().item())<1e-6
    change=0.
    for (name,p),(other,w) in zip(m.named_parameters(),gold.named_parameters()):
        assert name==other; torch.testing.assert_close(p,w,rtol=1e-5,atol=1e-6)
        change=max(change,(p-initial[name]).abs().max().item())
    assert change>0 and all(p.grad is None for p in ref.parameters())
    print(f'    actual HF Llama one update:valid_response_tokens={mask.sum().item()}, max_parameter_change={change:.6f}, independent_SGD_parameters_match=True')


def score(r):
    torch.set_num_threads(1); total=0
    for name,fn in [('group statistics',check_groups),('HF shifted logp',check_logps),('clip/KL gradient/mask',check_loss),('actual HF SGD',check_step)]:
        try: fn(r)
        except Exception as e: print(f'❌ {name}: {type(e).__name__}: {e}')
        else: total+=25; print(f'✅ {name}:25/25')
    print(f'Score:{total}/100'); return 0 if total==100 else 1


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--solution',default=str(Path(__file__).with_name('grpo.py')))
    a=p.parse_args(); sys.exit(score(load(a.solution)))
