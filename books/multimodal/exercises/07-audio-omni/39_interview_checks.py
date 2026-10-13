"""CPU面试数量题：声明配置、实际tensor、梯度反例。"""
import torch
from torch.nn import functional as F


def main():
    torch.set_num_threads(1); torch.manual_seed(39)
    h,w,patch,merge=448,672,14,2
    visual=(h//patch)*(w//patch)//merge**2
    length=visual+100; layers,kv_heads,head_dim,batch=4,2,16,3
    kv=torch.empty(2,layers,batch,kv_heads,length,head_dim,dtype=torch.bfloat16)
    expected=2*layers*batch*kv_heads*length*head_dim*2
    assert kv.numel()*kv.element_size()==expected
    print(f'declared merged-grid budget {h}x{w}, patch={patch}, merge={merge}, visual_tokens={visual}, text=100, batch={batch}, actual BF16 KV_tensor_bytes={expected}')
    logits=torch.randn(2,6,9,dtype=torch.float64,requires_grad=True)
    labels=torch.full((2,6),-100); labels[0,-1]=3; labels[1,-3:]=torch.tensor([4,5,6])
    loss=F.cross_entropy(logits[:,:-1].reshape(-1,9),labels[:,1:].reshape(-1),ignore_index=-100)
    grad=torch.autograd.grad(loss,logits)[0]
    assert grad[0,:4].abs().sum()==0 and grad[:,-1].abs().sum()==0
    print(f'actual shifted answer loss={loss.item():.6f}, valid_targets=4; prompt logits and last unshifted position have zero direct loss gradients')
    first=torch.nn.Linear(3,4).double(); second=torch.nn.Linear(4,2).double(); second.requires_grad_(False)
    x=torch.randn(2,3,dtype=torch.float64); out=second(first(x)); out.square().sum().backward()
    assert first.weight.grad.norm()>0 and second.weight.grad is None
    print(f'actual frozen downstream layer: upstream_gradient_norm={first.weight.grad.norm().item():.6f}, downstream_parameter_gradient=None')
    print('固定下游权重不阻断上游链式梯度；包住下游no_grad会切断它。预算忽略allocator/权重/激活/排队，不是显存容量承诺。')


if __name__=='__main__': main()
