# 第 35 章 混合精度与 FP8 训练：计算格式、梯度和缩放状态

> 目标：运行 AMP 与 GradScaler，验证下溢和跳步；实际执行 Transformer Engine FP8 前后向。

## 35.1 混合的是不同对象的精度

混合精度[^amp] 并非把整个模型统一 `.half()`。
权重存储、算子输入、累加、输出、loss、梯度与优化器状态可以有不同 dtype。
本章 AMP 参数一直为 FP32；Linear 输出按 BF16/FP16 执行，MSE loss 为 FP32。[1][2]
因此 AMP 的内存预算不能假设所有状态都变成 2 B。

BF16 与 FP16 都是 16 bit，但指数和有效精度分配不同：BF16 有更宽动态范围，FP16 有更细有效精度。
宽范围不等于高精度，也不保证所有梯度有限。低精度策略应按数据范围、误差与训练稳定性验证。[1][3]

## 35.2 Loss scaling 为什么有效，又不能修复什么

缩放 loss 为 S*L，使反向携带更大的梯度，优化器使用前再除 S。
如果梯度在 FP16 路径中尚可表达，缩放可能避免其下溢；若信息早在前向量化时丢失，
后续放大 loss 不能把信息恢复出来。
本章显式构造 `p.half().float()*1e-8`：FP32 leaf 的反向先经过 FP16 cast，
未缩放梯度为 0，S=1024 后 unscale 得 1.001e−8，并产生非零 SGD 更新。

```mermaid
flowchart LR
    L["loss"] --> S["乘 scale"] --> B["反向"] --> U["unscale / 非有限值检查"]
    U -->|"有限"| O["optimizer step"]
    U -->|"非有限"| K["跳过更新 / 调整 scale"]
```

`GradScaler` 在检测到非有限梯度时可跳过该优化器 step。[1][2]
本实验注入 Inf 后参数严格不变，scale 从 1024 降至 512。
loss、梯度与实际更新次数应分别记录；lr scheduler 的推进也要与选定的更新语义一致。

若要梯度裁剪，应先 `unscale_(optimizer)`，再裁剪真实梯度；
积累过程中不要混合不同 scale 的梯度，按完整积累周期安排 unscale、step、update。[2]

## 35.3 AMP 一步对照

RTX 5090，小 MLP `[256,128]→[256,128]→[256,16]`，同初值与 mean MSE，FP32 为真源。
表中的 relL2 是差值范数除真源范数：

| 计算模式 | 输出 relL2 | 梯度 relL2 | 参数存储 / loss |
|---|---:|---:|---|
| BF16 autocast | 0.003836 | 0.004228 | FP32 / FP32 |
| FP16 autocast + scaler | 0.000486 | 0.000520 | FP32 / FP32 |

有限梯度与一步更新检查通过。这个输入上 BF16 误差更大不表示 FP16 在所有任务上更稳；
它没有覆盖溢出分布、长期累积或收敛，也没有计时。
日志中 FP16 更新参数 relL2 打印为 0.000000 是六位小数舍入，不证明逐 bit 相同。

## 35.4 FP8 的 scale 不是同一个 loss scale

FP8 tensor 量化的 scale 控制张量动态范围；GradScaler 的 loss scale 控制反向梯度范围，二者责任不同。
Transformer Engine 提供 FP8 recipe，DelayedScaling 使用历史 amax 计算缩放因子。[4][5]
本章按安装版 2.5 的 `Format.HYBRID`：前向 E4M3，反向 FP8 张量采用 E5M2。
参数和外部输出仍可保留高精度，不表示所有优化器计算均为 FP8。

本机安装 TE `2.5.0+f05f12c9`，使用该版本的 `fp8_autocast`；
新版网页中的 `autocast` 写法不能直接当作本机接口。[4][5]
实例为 TE Linear128→128、输入256×128，参数 FP32，history16，单 GPU、`reduce_amax=False`。
先一次高精度校准，再一次不更新参数的 FP8 前后向建立实际反向 amax，之后才进行对照。

| 同一初始权重的 FP8 对照 | relL2 |
|---|---:|
| 首次 FP8 前后向的 weight gradient | 0.165370 |
| 建立状态后的输出 | 0.037165 |
| 建立状态后的 input gradient | 0.052593 |
| 建立状态后的 weight gradient | 0.046340 |

后一次输出/梯度相对误差低于代码的 0.2 上限，SGD 后权重在声明的逐元素容差内与 FP32 对照接近。
该容差是功能练习的验收设置，不是某个训练任务的质量标准。
第一次与后一次差别说明缩放状态是实验条件的一部分，不能省略初始化过程。

profiler 记录到带 `e4m3`、`e5m2` 的 cuBLAS GEMM kernel 名称，说明实际调用了 FP8 格式路径。
kernel 名称中的 `sm89` 是记录到的实现名称，不能据此改写本机的 GPU 架构。
本章未反汇编指令、未测 FP8 性能、未训练完整 Transformer，不能宣称收敛或端到端加速。
FP8 scale、amax history 及其他训练状态的保存与并行组同步也需要遵守所用实现约定。[4]

## 35.5 思考题

1. 为什么 autocast 后参数仍可能为 FP32？
2. loss scaling 可以修复前向已经量化成零的信息吗？
3. FP8 对照为什么要记录 scale recipe 和预热/校准条件？

> 📖 **参考答案**：[Q1](../../qa/35-mixed-precision-qa.md#q1) · [Q2](../../qa/35-mixed-precision-qa.md#q2) · [Q3](../../qa/35-mixed-precision-qa.md#q3)

[^amp]: [Mixed Precision / AMP](../../glossary.md#mixed-precision)。

## 35.6 一手资料

查阅日期：2026-10-12，PyTorch 2.8 与本机 TE 2.5 API 已实际核对。

1. [torch.amp](https://docs.pytorch.org/docs/2.8/amp.html)：算子精度、梯度缩放与接口。
2. [AMP examples](https://docs.pytorch.org/docs/2.8/notes/amp_examples.html)：unscale、裁剪、积累和跳步。
3. [Mixed Precision Training](https://arxiv.org/abs/1710.03740)：高精度更新与 loss scaling 的机制。
4. [TE v2.5 recipe 源码](https://github.com/NVIDIA/TransformerEngine/blob/v2.5/transformer_engine/common/recipe/__init__.py)：HYBRID 与 DelayedScaling 状态。
5. [TE DelayedScaling 官方导读](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/fp8_delayed_scaling/fp8_delayed_scaling.html)：历史 scale 机制；当日新版接口仅作概念对照。

## 35.7 附录：代码与真实输出

基础 AMP：`python scripts/run_exercises.py 35`。
包含本章 FP8 日志的重跑方式：`INFRA_RUN_FP8=1 python scripts/run_exercises.py 35`。
后者需兼容的 Transformer Engine 与 GPU；本例按 TE 2.5 写，默认不强制安装该依赖。

<!-- CODE:exercises/05-training/35_mixed_precision.py START -->
```python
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
```
<!-- CODE:exercises/05-training/35_mixed_precision.py END -->

<!-- OUTPUT:exercises/05-training/outputs/35_mixed_precision.txt START -->
```text
torch=2.8.0a0+5228986c39.nv25.05, GPU=NVIDIA GeForce RTX 5090
AMP=torch.float32, output=torch.float32, loss=torch.float32, params=float32
AMP=torch.bfloat16, output=torch.bfloat16, loss=torch.float32, params=float32
torch.bfloat16: relL2 output=0.003836, grad=0.004228, updated_params=0.000002
AMP=torch.float16, output=torch.float16, loss=torch.float32, params=float32
torch.float16: relL2 output=0.000486, grad=0.000520, updated_params=0.000000
FP16 cast backward tiny derivative: unscaled_raw=0.000e+00, scaled_then_unscaled=1.001e-08
non-finite gradients: optimizer update skipped; scale 1024 -> 512
transformer_engine module available=True
TE=2.5.0+f05f12c9, DelayedScaling HYBRID, history=16, high-precision calibration=1, FP8 warmup=1
first FP8 pass dweight relL2=0.165370; retained parameters unchanged during warmup
FP8 Linear: relL2 output=0.037165, dinput=0.052593, dweight=0.046340; SGD update within declared tolerance
FP8 run GPU kernel: sm89_xmma_gemm_e4m3e5m2f32_e4m3e5m2f32_f32_tn_n_tilesize32x64x64_stage5_warpsize2x2x1_tensor16x8x32_execute_kernel__5x_cublas
FP8 run GPU kernel: sm89_xmma_gemm_e4m3f32_e4m3f32_f32_tn_n_tilesize32x64x64_stage5_warpsize2x2x1_tensor16x8x32_execute_kernel__5x_cublas
一步小模型对照不证明收敛或加速；本章未测性能。
```
<!-- OUTPUT:exercises/05-training/outputs/35_mixed_precision.txt END -->
