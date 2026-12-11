"""GPU AMP、真实 GradScaler：小 MLP 误差、微小梯度与非有限值跳步。"""
import importlib.util
import importlib.metadata
import os
import torch


def model_step(dtype):
    torch.manual_seed(35)
    model=torch.nn.Sequential(torch.nn.Linear(128,128),torch.nn.Tanh(),torch.nn.Linear(128,16)).cuda()
    x=torch.randn(256,128,device='cuda'); target=torch.randn(256,16,device='cuda')
    optimizer=torch.optim.SGD(model.parameters(),lr=0.01)
    scaler=torch.amp.GradScaler('cuda',enabled=dtype==torch.float16,init_scale=1024)
    with torch.autocast('cuda',dtype=dtype,enabled=dtype!=torch.float32):
        output=model(x)
        loss=torch.nn.functional.mse_loss(output,target)
    scaler.scale(loss).backward(); scaler.unscale_(optimizer)
    gradients=torch.cat([p.grad.flatten() for p in model.parameters()])
    assert torch.isfinite(gradients).all()
    scaler.step(optimizer); scaler.update()
    assert all(p.dtype==torch.float32 for p in model.parameters())
    print(f'AMP={dtype}, output={output.dtype}, loss={loss.dtype}, params=float32')
    return output.detach().float(),gradients,torch.cat([p.detach().flatten() for p in model.parameters()])


def fp8_step():
    import transformer_engine.pytorch as te
    from transformer_engine.common.recipe import DelayedScaling, Format
    torch.manual_seed(350)
    layer=te.Linear(128,128,params_dtype=torch.float32)
    reference=torch.nn.Linear(128,128).cuda()
    with torch.no_grad():
        reference.weight.copy_(layer.weight); reference.bias.copy_(layer.bias)
    x=torch.randn(256,128,device='cuda',requires_grad=True)
    xr=x.detach().clone().requires_grad_(True)
    recipe=DelayedScaling(fp8_format=Format.HYBRID,amax_history_len=16,reduce_amax=False)
    # 一次高精度校准；记录前向与反向 amax，不更新参数。
    with te.fp8_autocast(enabled=False,calibrating=True,fp8_recipe=recipe):
        layer(x).square().mean().backward()
    layer.zero_grad(set_to_none=True); x.grad=None
    # 再运行一次 FP8 前后向以建立实际 backward amax；仍不更新参数。
    with te.fp8_autocast(enabled=True,fp8_recipe=recipe):
        layer(x).square().mean().backward()
    first_fp8_gradient=layer.weight.grad.detach().clone()
    layer.zero_grad(set_to_none=True); x.grad=None
    expected=reference(xr); expected.square().mean().backward()
    first_error=((first_fp8_gradient-reference.weight.grad).norm()/reference.weight.grad.norm()).item()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA]) as profile:
        with te.fp8_autocast(enabled=True,fp8_recipe=recipe):
            actual=layer(x); loss=actual.square().mean()
        loss.backward(); torch.cuda.synchronize()
    pairs=[(actual,expected),(x.grad,xr.grad),(layer.weight.grad,reference.weight.grad)]
    errors=[((a-b).norm()/b.norm()).item() for a,b in pairs]
    assert all(torch.isfinite(a).all() for a,b in pairs)
    assert all(error<0.2 for error in errors)
    torch.optim.SGD(layer.parameters(),lr=0.01).step()
    torch.optim.SGD(reference.parameters(),lr=0.01).step()
    torch.testing.assert_close(layer.weight,reference.weight,rtol=0.02,atol=1e-4)
    kernels=sorted({event.name for event in profile.events() if 'CUDA' in str(event.device_type)
                    and ('gemm' in event.name.lower() or 'mma' in event.name.lower())})
    print(f'TE={importlib.metadata.version("transformer-engine")}, DelayedScaling HYBRID, history=16, high-precision calibration=1, FP8 warmup=1')
    print(f'first FP8 pass dweight relL2={first_error:.6f}; retained parameters unchanged during warmup')
    print(f'FP8 Linear: relL2 output={errors[0]:.6f}, dinput={errors[1]:.6f}, dweight={errors[2]:.6f}; SGD update within declared tolerance')
    for kernel in kernels[:3]: print(f'FP8 run GPU kernel: {kernel}')


def main():
    if not torch.cuda.is_available(): raise RuntimeError('requires CUDA')
    torch.backends.cuda.matmul.allow_tf32=False
    print(f'torch={torch.__version__}, GPU={torch.cuda.get_device_name(0)}')
    truth=model_step(torch.float32)
    for dtype in (torch.bfloat16,torch.float16):
        actual=model_step(dtype)
        errors=[((a-b).norm()/b.norm()).item() for a,b in zip(actual,truth)]
        assert all(error<0.05 for error in errors)
        print(f'{dtype}: relL2 output={errors[0]:.6f}, grad={errors[1]:.6f}, updated_params={errors[2]:.6f}')
    p=torch.nn.Parameter(torch.zeros((),device='cuda'))
    (p.half().float()*1e-8).backward()
    raw=p.grad.item(); assert raw==0
    optimizer=torch.optim.SGD([p],lr=1.0); optimizer.zero_grad(set_to_none=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=1024,growth_interval=100)
    scaler.scale(p.half().float()*1e-8).backward(); scaler.unscale_(optimizer)
    recovered=p.grad.item(); assert recovered>0
    scaler.step(optimizer); scaler.update()
    assert p.item()<0
    print(f'FP16 cast backward tiny derivative: unscaled_raw={raw:.3e}, scaled_then_unscaled={recovered:.3e}')
    optimizer.zero_grad(set_to_none=True)
    before=p.detach().clone(); scale_before=scaler.get_scale()
    scaler.scale(p.half().float()*float('inf')).backward()
    scaler.step(optimizer); scaler.update()
    torch.testing.assert_close(p,before,rtol=0,atol=0)
    assert scaler.get_scale()<scale_before
    print(f'non-finite gradients: optimizer update skipped; scale {scale_before:.0f} -> {scaler.get_scale():.0f}')
    print(f'transformer_engine module available={importlib.util.find_spec("transformer_engine") is not None}')
    if os.environ.get('INFRA_RUN_FP8','0')=='1': fp8_step()
    else: print('FP8 optional experiment not executed; set INFRA_RUN_FP8=1 with compatible Transformer Engine')
    print('一步小模型对照不证明收敛或加速；本章未测性能。')


if __name__=='__main__': main()
