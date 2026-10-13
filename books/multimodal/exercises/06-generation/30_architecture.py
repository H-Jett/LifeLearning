"""CPU随机模块：latent patch往返、UNet skip与adaLN-zero门控梯度。"""
import torch
from torch import nn
from torch.nn import functional as F


class AdaZero(nn.Module):
    def __init__(self,d=32):
        super().__init__()
        self.norm1=nn.LayerNorm(d,elementwise_affine=False,eps=1e-6)
        self.norm2=nn.LayerNorm(d,elementwise_affine=False,eps=1e-6)
        self.qkv=nn.Linear(d,3*d); self.projection=nn.Linear(d,d)
        self.mlp=nn.Sequential(nn.Linear(d,4*d),nn.GELU(approximate='tanh'),nn.Linear(4*d,d))
        self.modulation=nn.Sequential(nn.SiLU(),nn.Linear(d,6*d))
        nn.init.zeros_(self.modulation[-1].weight); nn.init.zeros_(self.modulation[-1].bias)
    def forward(self,x,condition):
        shift1,scale1,gate1,shift2,scale2,gate2=self.modulation(condition).chunk(6,-1)
        h=self.norm1(x)*(1+scale1[:,None])+shift1[:,None]
        q,k,v=self.qkv(h).chunk(3,-1)
        attention=(q@k.transpose(-1,-2)/x.shape[-1]**.5).softmax(-1)
        x=x+gate1[:,None]*self.projection(attention@v)
        h=self.norm2(x)*(1+scale2[:,None])+shift2[:,None]
        return x+gate2[:,None]*self.mlp(h)


def main():
    torch.set_num_threads(1); torch.manual_seed(30)
    latent=torch.arange(2*4*8*8,dtype=torch.float64).reshape(2,4,8,8).requires_grad_()
    patches=F.unfold(latent,kernel_size=2,stride=2).transpose(1,2)
    reconstructed=F.fold(patches.transpose(1,2),output_size=(8,8),kernel_size=2,stride=2)
    assert torch.equal(latent,reconstructed)
    reconstructed.sum().backward(); assert torch.equal(latent.grad,torch.ones_like(latent))
    print(f'latent={list(latent.shape)}, patch=2, patch_vectors={list(patches.shape)}, exact_unpatchify=True, input_gradient_all_one=True')
    for p in [1,2,4]:
        n=(8//p)**2
        print(f'ANALYTICAL latent grid8x8 patch={p}: tokens={n}, dense attention score entries per head={n*n}')
    # UNet最小shape例：下采样、上采样与同分辨率skip拼接；不是SD UNet。
    x=torch.randn(2,4,8,8)
    down=nn.Conv2d(4,8,3,stride=2,padding=1)(x)
    up=F.interpolate(down,size=x.shape[-2:],mode='nearest')
    joined=torch.cat([up,x],1); output=nn.Conv2d(12,4,3,padding=1)(joined)
    assert output.shape==x.shape
    print(f'toy UNet skip: down={list(down.shape)}, up={list(up.shape)}, concatenated={list(joined.shape)}, out={list(output.shape)}')
    block=AdaZero().double(); features=torch.randn(2,16,32,dtype=torch.float64)
    condition=torch.randn(2,32,dtype=torch.float64); target=torch.randn_like(features)
    y=block(features,condition); identity=(y-features).abs().max().item()
    loss=F.mse_loss(y,target); loss.backward()
    first_attention=block.qkv.weight.grad.norm().item()
    first_modulation=block.modulation[-1].weight.grad.norm().item()
    assert identity==0 and first_attention==0 and first_modulation>0
    print(f'adaLN-zero initial: identity_error={identity}, attention_weight_grad_norm={first_attention}, modulation_grad_norm={first_modulation:.6f}')
    torch.optim.SGD(block.parameters(),lr=.1).step(); block.zero_grad(set_to_none=True)
    F.mse_loss(block(features,condition),target).backward()
    later=block.qkv.weight.grad.norm().item(); assert later>0
    print(f'after one modulation update: attention_weight_grad_norm={later:.6f}')
    print('本block为单头、无完整位置/时间/类别embed与输出层的机制实现，不是完整DiT；UNet是shape示例。没有SD/SDXL/FLUX权重、VAE或生成质量/性能复现。')


if __name__=='__main__': main()
