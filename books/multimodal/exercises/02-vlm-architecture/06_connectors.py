"""随机小配置：真实HF Q-Former接口、projector与门控梯度；非语义/质量实验。"""
import torch
import torch.nn.functional as F
import transformers
from transformers import Blip2QFormerConfig,Blip2QFormerModel


def main():
    torch.manual_seed(6); torch.set_num_threads(1)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    print(f'device={device}, torch={torch.__version__}, transformers={transformers.__version__}')
    image=torch.randn(2,7,32,device=device)
    linear=torch.nn.Linear(32,48).to(device)
    mlp=torch.nn.Sequential(torch.nn.Linear(32,48),torch.nn.GELU(),torch.nn.Linear(48,48)).to(device)
    a=torch.randn_like(image); b=torch.randn_like(image)
    for name,module in [('linear',linear),('MLP',mlp)]:
        output=module(image)
        midpoint_error=(module((a+b)/2)-(module(a)+module(b))/2).abs().max().item()
        assert output.shape==(2,7,48)
        if name=='linear': assert midpoint_error<1e-5
        else: assert midpoint_error>1e-3
        print(f'{name}: output={list(output.shape)}, parameters={sum(p.numel() for p in module.parameters())}, affine_midpoint_error={midpoint_error:.6f}')
    cfg=Blip2QFormerConfig(hidden_size=32,num_hidden_layers=2,num_attention_heads=4,
                          intermediate_size=64,encoder_hidden_size=32,cross_attention_frequency=1,
                          hidden_dropout_prob=0.,attention_probs_dropout_prob=0.)
    model=Blip2QFormerModel(cfg).to(device).eval()
    query=torch.nn.Parameter(torch.randn(2,4,32,device=device))
    for count in (7,19):
        features=torch.randn(2,count,32,device=device,requires_grad=True)
        output=model(query_embeds=query,encoder_hidden_states=features).last_hidden_state
        permuted=model(query_embeds=query,encoder_hidden_states=features[:,torch.randperm(count,device=device)]).last_hidden_state
        error=(output-permuted).abs().max().item()
        torch.testing.assert_close(output,permuted,rtol=1e-5,atol=1e-5)
        grad,=torch.autograd.grad(output[:,:,0].sum(),features)
        assert output.shape==(2,4,32) and grad.norm()>0
        print(f'HF Q-Former: input_N={count}, query_Q=4, output={list(output.shape)}, feature_grad_norm={grad.norm().item():.6f}, permutation_error={error:.3e}')
    # 独立最小门控机制，不声称复现整个Flamingo或其media mask。
    text=torch.randn(2,5,32,device=device)
    for gate_value in (0.,.5):
        features=image.detach().clone().requires_grad_()
        gate=torch.tensor(gate_value,device=device,requires_grad=True)
        branch=F.scaled_dot_product_attention(text[:,None],features[:,None],features[:,None])[:,0]
        out=text+gate.tanh()*branch
        dg,dv=torch.autograd.grad(out.square().sum(),(gate,features))
        if gate_value==0.: assert torch.equal(out,text) and dv.norm()==0 and dg.abs()>0
        else: assert dv.norm()>0
        print(f'gated cross-attention: gate={gate_value}, text_length={out.shape[1]}, identity_diff={(out-text).abs().max().item():.6f}, gate_grad={dg.item():.6f}, visual_grad_norm={dv.norm().item():.6f}')
    frozen=torch.nn.Linear(48,3).to(device).requires_grad_(False)
    projected=linear(image)
    loss=frozen(projected).square().mean(); loss.backward()
    assert linear.weight.grad.norm()>0 and all(p.grad is None for p in frozen.parameters())
    detached=frozen(linear(image).detach())
    assert not detached.requires_grad
    print(f'frozen downstream: projector_grad_norm={linear.weight.grad.norm().item():.6f}, frozen_parameter_grad=None; detach blocks upstream graph')
    print('全部随机权重/特征；Q-Former用真实接口，其余为最小机制。未做预训练/完整Flamingo/质量/速度实验。')


if __name__=='__main__': main()
