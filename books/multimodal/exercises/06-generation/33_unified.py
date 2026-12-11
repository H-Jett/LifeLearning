"""CPU共享backbone的两种mask/损失与梯度组合；不是Janus/Show-o复现。"""
import copy
import torch
from torch import nn
from torch.nn import functional as F


class Shared(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding=nn.Embedding(20,16); self.qkv=nn.Linear(16,48)
        self.text_head=nn.Linear(16,8); self.image_head=nn.Linear(16,16)
    def forward(self,ids,mask):
        x=self.embedding(ids); q,k,v=self.qkv(x).chunk(3,-1)
        attention=(q@k.T/4).masked_fill(~mask,float('-inf')).softmax(-1)
        h=x+attention@v
        return self.text_head(h),self.image_head(h)


def main():
    torch.set_num_threads(1); torch.manual_seed(33); model=Shared().double()
    # text prefix2 + image slots4 + text suffix2；mask是本书自定义教学契约。
    ids=torch.tensor([1,2,12,13,14,15,4,5]); n=len(ids)
    mask=torch.ones(n,n,dtype=torch.bool).tril()
    mask[2:6,:6]=True
    changed=ids.clone(); changed[3]=11
    a=model(ids,mask)[0]; b=model(changed,mask)[0]
    prefix=(a[:2]-b[:2]).abs().max().item()
    early_image=(a[2]-b[2]).abs().max().item()
    assert prefix==0 and early_image>1e-6
    causal=torch.ones(n,n,dtype=torch.bool).tril()
    causal_change=(model(ids,causal)[0][2]-model(changed,causal)[0][2]).abs().max().item()
    assert causal_change==0
    print(f'mask future-image perturbation position3: preceding_text_error={prefix}, earlier_image_position2_change={early_image:.6f}, fully_causal_position2_change={causal_change}')
    corrupted=ids.clone(); slots=torch.tensor([3,5]); corrupted[slots]=19
    text_logits,image_logits=model(corrupted,mask)
    text_loss=F.cross_entropy(text_logits[6:7],ids[7:8])  # causal next-token目标
    image_loss=F.cross_entropy(image_logits[slots],ids[slots])  # masked位置同位置重建
    parameters=[model.embedding.weight,model.qkv.weight]
    text_grad=torch.autograd.grad(text_loss,parameters,retain_graph=True)
    image_grad=torch.autograd.grad(image_loss,parameters,retain_graph=True)
    combined=torch.autograd.grad(text_loss+.4*image_loss,parameters)
    error=max((g-t-.4*i).abs().max().item() for g,t,i in zip(combined,text_grad,image_grad))
    assert error<1e-12
    tvec=torch.cat([g.flatten() for g in text_grad]); ivec=torch.cat([g.flatten() for g in image_grad])
    cosine=F.cosine_similarity(tvec,ivec,dim=0).item()
    print(f'actual random shared model: text_next_token_targets=1, masked_image_targets=2, text_loss={text_loss.item():.6f}, image_loss={image_loss.item():.6f}, weighted_gradient_error={error:.3e}, shared_gradient_cosine={cosine:.6f}')
    # 同一参数的确定性目标反例：两个任务单独可优化，不代表同时都下降。
    p=torch.tensor(0.,dtype=torch.float64,requires_grad=True)
    left=(p-1)**2; right=(p+1)**2
    g_left=torch.autograd.grad(left,p,retain_graph=True)[0]
    g_right=torch.autograd.grad(right,p,retain_graph=True)[0]
    mixed=torch.autograd.grad(left+right,p)[0]
    assert mixed==0 and g_left*g_right<0
    print(f'constructed conflict: grad_taskA={g_left.item()}, grad_taskB={g_right.item()}, equally_weighted_total_grad={mixed.item()}')
    print('图像槽是人工离散ID，没有视觉编码器/codebook解码器；未生成图片或训练Janus/Show-o，不推测闭源原生图像产品结构。')


if __name__=='__main__': main()
