"""数值边界、真实AMP/FP8单层计算及受控模态捷径。"""
import torch
from torch import nn
from torch.nn import functional as F


def shortcuts():
    # 两个标量代表视觉信号与文字捷径，不是真实图片/语言。
    image=torch.tensor([-1.,1.]*32)[:,None]
    target=(image[:,0]>0).float()
    x=torch.cat([image,8*image],1)
    test=torch.tensor([[-1.,-8.],[-1.,8.],[1.,-8.],[1.,8.]])
    truth=torch.tensor([0.,0.,1.,1.])
    for name,drop in [('correlated_cues',0.),('half_text_zero',.5),('text_zero',1.)]:
        model=nn.Linear(2,1,bias=False); nn.init.zeros_(model.weight)
        optimizer=torch.optim.Adam(model.parameters(),lr=.05)
        train=x.clone()
        if drop: train[:int(len(train)*drop),1]=0
        for _ in range(200):
            optimizer.zero_grad(); loss=F.binary_cross_entropy_with_logits(model(train)[:,0],target)
            loss.backward(); optimizer.step()
        accuracy=((model(test)[:,0]>0)==truth.bool()).float().mean().item()
        training=((model(train)[:,0]>0)==target.bool()).float().mean().item()
        weights=model.weight.detach()[0].tolist()
        print(f'toy shortcut {name}: train_accuracy={training:.2f}, balanced_counterfactual_accuracy={accuracy:.2f}, weights(image,text)={weights}, final_train_loss={loss.item():.6f}')


def amp():
    device='cuda'; torch.manual_seed(21)
    model=nn.Linear(8,4).to(device); x=torch.randn(16,8,device=device)
    with torch.autocast('cuda',dtype=torch.bfloat16): output=model(x); loss=output.float().square().mean()
    loss.backward()
    assert output.dtype==torch.bfloat16 and model.weight.grad.dtype==torch.float32
    print(f'actual BF16 autocast: output={output.dtype}, weight={model.weight.dtype}, gradient={model.weight.grad.dtype}, finite={bool(torch.isfinite(loss))}')
    optimizer=torch.optim.SGD(model.parameters(),lr=.1)
    scaler=torch.amp.GradScaler('cuda',init_scale=128.,growth_interval=100)
    for inject in [True,False]:
        optimizer.zero_grad(set_to_none=True)
        before=model.weight.detach().clone(); scale=scaler.get_scale()
        with torch.autocast('cuda',dtype=torch.float16): loss=model(x).float().square().mean()
        scaler.scale(loss).backward()
        if inject: model.weight.grad[0,0]=float('inf')
        scaler.unscale_(optimizer)
        if not inject: nn.utils.clip_grad_norm_(model.parameters(),1.)
        scaler.step(optimizer); scaler.update()
        change=(model.weight-before).abs().max().item()
        assert (change==0) if inject else (change>0)
        print(f'actual FP16 GradScaler: injected_inf={inject}, scale={scale}->{scaler.get_scale()}, weight_max_update={change:.6f}')


def fp8():
    try:
        import transformer_engine
        import transformer_engine.pytorch as te
        from transformer_engine.common.recipe import DelayedScaling,Format
    except ImportError:
        print('FP8 SKIP: Transformer Engine unavailable'); return
    torch.manual_seed(21)
    model=te.Linear(32,32,params_dtype=torch.float32).cuda()
    reference=nn.Linear(32,32).cuda()
    with torch.no_grad(): reference.weight.copy_(model.weight); reference.bias.copy_(model.bias)
    base=torch.randn(32,32,device='cuda')
    recipe=DelayedScaling(fp8_format=Format.HYBRID,amax_history_len=16,amax_compute_algo='max')
    print(f'actual Transformer Engine={transformer_engine.__version__}, FP8 DelayedScaling HYBRID, amax_history_len=16; fixed weights, no optimizer')
    # 两次正常幅值建立amax历史，再注入幅值突变。
    for i,factor in enumerate([1.,1.,1000.,1000.,1000.]):
        model.zero_grad(set_to_none=True); reference.zero_grad(set_to_none=True)
        x=(base*factor).detach().requires_grad_(); r=x.detach().clone().requires_grad_()
        with te.fp8_autocast(enabled=True,fp8_recipe=recipe): y=model(x)
        ref=reference(r); y.square().mean().backward(); ref.square().mean().backward()
        relative=(y-ref).norm()/ref.norm()
        gradient=(model.weight.grad-reference.weight.grad).norm()/reference.weight.grad.norm()
        assert torch.isfinite(relative) and torch.isfinite(gradient)
        print(f'  pass={i}, input_factor={factor:g}, output_relative_L2={relative.item():.6f}, weight_gradient_relative_L2={gradient.item():.6f}')


def main():
    torch.set_num_threads(1)
    print(f'torch={torch.__version__}, GPU={torch.cuda.get_device_name()}')
    for dtype in [torch.float16,torch.bfloat16]:
        values=torch.tensor([1.+.001,100000.],dtype=dtype)
        print(f'cast {dtype}: 1.001->{values[0].item()}, 100000->{values[1].item()}')
    scores=torch.tensor([1000.,1001.])
    naive=scores.exp()/scores.exp().sum(); stable=scores.softmax(0)
    assert not torch.isfinite(naive).all() and torch.isfinite(stable).all()
    print(f'naive_exp_softmax={naive.tolist()}, stable_softmax={stable.tolist()}')
    empty_sum=torch.tensor(0.); empty_count=torch.tensor(0.)
    assert torch.isnan(empty_sum/empty_count)
    print('zero_effective_targets: naive 0/0=nan; 必须先定义拒绝/跳过/图连接零损失与分布式一致策略')
    shortcuts(); amp(); fp8()
    print('数值与toy捷径是机制实验；未运行完整VLM收敛、生产质量评测或低精度性能压测。')


if __name__=='__main__': main()
