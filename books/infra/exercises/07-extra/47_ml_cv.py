"""CPU float64手推梯度、卷积计数与patch形状；不测模型质量或GPU吞吐。"""
import torch
import torch.nn.functional as F


def main():
    torch.set_num_threads(1); torch.manual_seed(47)
    dtype=torch.float64
    x=torch.randn(5,3,dtype=dtype,requires_grad=True)
    w1=torch.randn(3,7,dtype=dtype,requires_grad=True)
    b1=torch.randn(7,dtype=dtype,requires_grad=True)
    w2=torch.randn(7,2,dtype=dtype,requires_grad=True)
    b2=torch.randn(2,dtype=dtype,requires_grad=True)
    target=torch.randn(5,2,dtype=dtype)
    z=x@w1+b1; h=torch.tanh(z); y=h@w2+b2
    loss=(y-target).square().mean(); loss.backward()
    with torch.no_grad():
        dy=2*(y-target)/y.numel(); dz=(dy@w2.T)*(1-h.square())
        manual=[dz@w1.T,x.T@dz,dz.sum(0),h.T@dy,dy.sum(0)]
        tensors=[x,w1,b1,w2,b2]
        errors=[(a-t.grad).abs().max().item() for a,t in zip(manual,tensors)]
        for a,t in zip(manual,tensors): torch.testing.assert_close(a,t.grad,rtol=1e-12,atol=1e-12)
        # 更新后的函数值也一致，避免只查某个梯度。
        manual_params=[t-0.01*a for t,a in zip(tensors[1:],manual[1:])]
        auto_params=[t-0.01*t.grad for t in tensors[1:]]
        for a,b in zip(manual_params,auto_params): torch.testing.assert_close(a,b)
    print(f'MLP loss={loss.item():.8f}; manual dx/dW1/db1/dW2/db2 max_error={max(errors):.3e}; SGD matches')
    image=torch.randn(2,8,16,16,dtype=dtype)
    for groups in (1,8):
        conv=torch.nn.Conv2d(8,8,3,padding=1,groups=groups,bias=False,dtype=dtype)
        out=conv(image)
        params=8*(8//groups)*3*3
        macs=out.numel()*(8//groups)*3*3
        assert conv.weight.numel()==params and out.shape==(2,8,16,16)
        # 直接unfold/einsum，独立核对groups的通道约束。
        patches=F.unfold(image,kernel_size=3,padding=1).reshape(2,groups,8//groups*9,256)
        weights=conv.weight.reshape(groups,8//groups,8//groups*9)
        explicit=torch.einsum('gok,bgkl->bgol',weights,patches).reshape_as(out)
        torch.testing.assert_close(explicit,out,rtol=1e-12,atol=1e-12)
        print(f'Conv groups={groups}: output={list(out.shape)}, parameters={params}, direct_MACs={macs}, convention_2xMAC_FLOPs={2*macs}')
    pixels=torch.randn(2,3,16,16,dtype=dtype)
    projection=torch.nn.Conv2d(3,12,4,stride=4,bias=False,dtype=dtype)
    tokens=projection(pixels).flatten(2).transpose(1,2)
    flattened=F.unfold(pixels,4,stride=4).transpose(1,2)
    independent=flattened@projection.weight.reshape(12,-1).T
    torch.testing.assert_close(tokens,independent,rtol=1e-12,atol=1e-12)
    assert tokens.shape==(2,16,12)
    print(f'ViT patch projection: image=[2,3,16,16], patch=4, tokens={list(tokens.shape)}; flatten+linear matches; no CLS token')
    residual_x=torch.randn(2,4,dtype=dtype,requires_grad=True)
    branch=torch.randn(4,4,dtype=dtype)
    output=residual_x+residual_x@branch
    output.sum().backward()
    expected=torch.ones_like(residual_x)+torch.ones_like(residual_x)@branch.T
    torch.testing.assert_close(residual_x.grad,expected,rtol=1e-12,atol=1e-12)
    print('Residual gradient: identity + branch Jacobian verified; not a complete ResNet or guaranteed stable deep network')
    print('全部为随机小张量CPU功能实验；未训练RNN/Transformer/ResNet/ViT/U-Net，未评估识别质量或运行时。')


if __name__=='__main__': main()
