# 第 44 章 自定义融合算子集成：前向快还不够

> 目标：实现可训练的residual+RMSNorm，核对前后向与有限差分，再测完整模型训练步。

## 44.1 从第16章的前向走到训练

第16章的算子只提供前向。训练需要对输入、residual和可学习weight求梯度，
还要明确dtype、布局、设备和高阶导数支持。
本章以PyTorch `F.rms_norm(x+residual, (N,), weight, eps=1e-6)` 为独立对照。[1][2]
两条路径都用同样的epsilon，避免把默认dtype相关epsilon误差当作kernel错误。

包装器要求同一CUDA设备上的连续FP32，输入为相同二维shape，weight为一维N。
允许1≤N≤4096，N不是2的幂时用mask；实验覆盖1/33/256，不声称每种允许shape都测过性能。
不提供AMP、非连续stride或高阶导数兼容承诺。

## 44.2 推导RMSNorm反向

每行N个元素，u=x+residual、r为行标量，g为上游梯度：

```text
r = 1 / sqrt(mean(u*u) + eps)
output = u * r * weight
c = mean(g * weight * u)
du = r * g * weight - u * r*r*r * c
dx = du
dresidual = du
dweight = sum_over_rows(g * u * r)
```

这是按RMSNorm公式作链式求导；它没有LayerNorm的减均值项，不能直接复制后者反向。[2][3]
对weight的梯度必须跨行求和，行内归约不能代替它。
本章用每行partial矩阵再 `torch.sum(dim=0)`，避免跨program竞争，但会写入M×N的临时梯度。
它是易核对的实现，不是最省显存或最快的weight梯度策略。

```mermaid
flowchart LR
    X["x + residual"] --> F["Triton行内RMS / weight"] --> Y["output"]
    F --> S["保存输入/weight/每行r"]
    G["上游g"] --> B["Triton dx/dres + 每行dw partial"]
    S --> B --> W["torch按行求和得到dw"]
```

## 44.3 与autograd的接口也要正确

自定义Function[^autograd] 前向保存反向所需tensor，backward按输入顺序返回梯度。[4]
输入与residual具有同一du，但它们仍是两条autograd路径。
反向用 `gradient.contiguous()` 处理上游非连续布局；这次拷贝也可能有成本。
kernel不写原始输入，saved tensor的生命周期由autograd管理。

使用 `once_differentiable` 明确限制为一阶反向，没有实现gradgrad或高阶优化。
接入eager模型不自动证明torch.compile、vmap、AMP、export或dispatcher契约全部兼容。
本章未测试这些组合，扩展时需按接口补相应实现与检查。

## 44.4 真机检查：公式对照加有限差分

RTX5090，torch2.8构建、Triton3.3.0：

| 层级 | 验证内容 |
|---|---|
| 单算子 | N=1/33/256，随机/全零，前向及dx/dresidual/dweight对照 |
| 独立数值检查 | 2×8输入，FP32有限差分gradcheck |
| 模型 | Linear→融合residual/RMS→GELU→Linear，输出/所有梯度/一步SGD |

全部通过。FP32有限差分使用eps1e−3、atol2e−3、rtol2e−2，
这是适应FP32舍入的检查，不是float64的严格gradcheck，也不验证高阶梯度。
单算子对照有独立更紧容差；两类检查共同降低“前向对了但反向公式错”的风险。
没有用某次训练loss下降代替梯度验证。

## 44.5 完整训练步：最终归档几乎同速

输入512×256，两个Linear256→256，可学习RMS weight，FP32、SGD。
基线用PyTorch residual+`F.rms_norm`，实验只替换该段为Triton Function。
双方eager、同初值/输入/目标、禁用TF32；首次对照和10步预热不计时。
5组各30个前向、反向和SGD step，组前后同步，wall中位数：

| 路径 | ms/完整训练step |
|---|---:|
| PyTorch基线 | 0.5807 |
| Triton融合 | 0.5797 |

比值1.002，**本次没有可据以宣称稳定提速的明显差距**。
这组数据不是单kernel速度；Python封装、投影/输出层、dw partial与归约、optimizer都在时间内。
算子融合减少某些前向操作，并不保证完整训练步可见收益。
本章没有进行统计显著性、全形状扫参、compile基线或长期训练质量评价。

## 44.6 下一步优化要解决已知成本

可先profile前后向各自耗时和临时buffer，再考虑更小的dw归约缓冲、不同program粒度、
避免不必要的上游拷贝或扩大实际模型中该段占比。
Triton官方LayerNorm教程提供反向与分阶段归约的参考，但其操作、锁与性能数据不同，
不能把教程的加速数字搬到本章RMSNorm模型。[3]

重新优化后，重复单算子、有限差分和整模型更新检查，再测完整step。
如果最终没有收益，也应保留对照结论，不为了“自定义kernel”而默认替换成熟实现。

## 44.7 思考题

1. 为什么LayerNorm反向不能直接用于RMSNorm？
2. 为什么weight梯度需要跨行归约，partial方案有什么成本？
3. 前后向检查都通过而完整step几乎同速，能否仍宣称端到端加速？

> 📖 **参考答案**：[Q1](../../qa/44-fused-training-qa.md#q1) · [Q2](../../qa/44-fused-training-qa.md#q2) · [Q3](../../qa/44-fused-training-qa.md#q3)

[^autograd]: [Custom autograd Function](../../glossary.md#custom-autograd)。

## 44.8 一手资料

查阅日期：2026-10-12，PyTorch接口2.8，Triton实际构建3.3.0。

1. [F.rms_norm](https://docs.pytorch.org/docs/2.8/generated/torch.nn.functional.rms_norm.html)：实际对照接口。
2. [RMSNorm定义](https://docs.pytorch.org/docs/2.8/generated/torch.nn.RMSNorm.html)：归一化与epsilon，反向由本章推导并验证。
3. [Triton LayerNorm tutorial](https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html)：反向/weight归约导读，本章不复制其操作或性能结论。
4. [Extending PyTorch](https://docs.pytorch.org/docs/2.8/notes/extending.html)：Function、保存tensor与梯度检查契约。
5. [RMSNorm论文](https://arxiv.org/abs/1910.07467)：与LayerNorm的归一化差别，交叉核对操作定义。

## 44.9 附录：代码与真实输出

本书目录运行 `python scripts/run_exercises.py 44`，需要CUDA与Triton。
FP32 gradcheck可能提示dtype警告，代码显式使用上述有限差分容差。

<!-- CODE:exercises/06-capstone/44_fused_training.py START -->
```python
"""FP32 Triton residual+RMSNorm前后向，接入小MLP训练并比较完整step。

仅连续二维CUDA FP32，一阶梯度；dw用每行partial再torch.sum，不是最优实现。
"""
import statistics
import time
import torch
from torch.autograd.function import once_differentiable
import triton
import triton.language as tl


@triton.jit
def forward_kernel(X,R,W,Y,INV,N:tl.constexpr,EPS:tl.constexpr,BLOCK:tl.constexpr):
    row=tl.program_id(0); columns=tl.arange(0,BLOCK)
    value=tl.load(X+row*N+columns,columns<N,0)+tl.load(R+row*N+columns,columns<N,0)
    weight=tl.load(W+columns,columns<N,0)
    inverse=tl.rsqrt(tl.sum(value*value,0)/N+EPS)
    tl.store(Y+row*N+columns,value*inverse*weight,columns<N)
    tl.store(INV+row,inverse)


@triton.jit
def backward_kernel(X,R,W,INV,G,DX,DWP,N:tl.constexpr,BLOCK:tl.constexpr):
    row=tl.program_id(0); columns=tl.arange(0,BLOCK)
    value=tl.load(X+row*N+columns,columns<N,0)+tl.load(R+row*N+columns,columns<N,0)
    weight=tl.load(W+columns,columns<N,0); gradient=tl.load(G+row*N+columns,columns<N,0)
    inverse=tl.load(INV+row)
    weighted=gradient*weight
    correction=tl.sum(weighted*value,0)/N
    dx=inverse*weighted-value*inverse*inverse*inverse*correction
    tl.store(DX+row*N+columns,dx,columns<N)
    tl.store(DWP+row*N+columns,gradient*value*inverse,columns<N)


class FusedRMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,residual,weight):
        if x.ndim!=2 or residual.shape!=x.shape or weight.shape!=(x.shape[1],):
            raise ValueError('requires matching 2D inputs and 1D weight')
        if any(not z.is_cuda or z.device!=x.device or z.dtype!=torch.float32 or not z.is_contiguous() for z in (x,residual,weight)):
            raise ValueError('requires contiguous CUDA float32')
        m,n=x.shape
        if not 1<=n<=4096 or m<1: raise ValueError('unsupported shape')
        output=torch.empty_like(x); inverse=torch.empty(m,device=x.device,dtype=torch.float32)
        forward_kernel[(m,)](x,residual,weight,output,inverse,n,1e-6,triton.next_power_of_2(n))
        ctx.save_for_backward(x,residual,weight,inverse)
        return output
    @staticmethod
    @once_differentiable
    def backward(ctx,gradient):
        x,residual,weight,inverse=ctx.saved_tensors
        m,n=x.shape; gradient=gradient.contiguous()
        dx=torch.empty_like(x); partial=torch.empty_like(x)
        backward_kernel[(m,)](x,residual,weight,inverse,gradient,dx,partial,n,triton.next_power_of_2(n))
        dw=partial.sum(dim=0)
        return dx,dx,dw


def reference(x,residual,weight):
    return torch.nn.functional.rms_norm(x+residual,(x.shape[1],),weight,eps=1e-6)


def validate():
    torch.manual_seed(440)
    for m,n in ((1,1),(3,33),(4,256)):
        x=torch.randn(m,n,device='cuda',requires_grad=True)
        r=torch.randn_like(x,requires_grad=True); w=torch.randn(n,device='cuda',requires_grad=True)
        for zero in (False,True):
            xx=(torch.zeros_like(x) if zero else x.detach()).requires_grad_(True)
            rr=(torch.zeros_like(r) if zero else r.detach()).requires_grad_(True)
            actual=FusedRMS.apply(xx,rr,w); expected=reference(xx,rr,w)
            g=torch.randn_like(actual)
            a=torch.autograd.grad(actual,(xx,rr,w),g)
            b=torch.autograd.grad(expected,(xx,rr,w),g)
            torch.testing.assert_close(actual,expected,rtol=1e-4,atol=3e-5)
            for left,right in zip(a,b): torch.testing.assert_close(left,right,rtol=1e-4,atol=3e-5)
    inputs=(torch.randn(2,8,device='cuda',requires_grad=True),torch.randn(2,8,device='cuda',requires_grad=True),
            torch.randn(8,device='cuda',requires_grad=True))
    assert torch.autograd.gradcheck(FusedRMS.apply,inputs,eps=1e-3,atol=2e-3,rtol=2e-2)
    print('forward and dx/dresidual/dweight: N=1/33/256, random/zero; FP32 finite-difference gradcheck passed')


class Model(torch.nn.Module):
    def __init__(self,fused):
        super().__init__(); self.fused=fused
        self.projection=torch.nn.Linear(256,256); self.weight=torch.nn.Parameter(torch.ones(256))
        self.output=torch.nn.Linear(256,256)
    def forward(self,x):
        h=self.projection(x)
        h=FusedRMS.apply(h,x,self.weight) if self.fused else reference(h,x,self.weight)
        return self.output(torch.nn.functional.gelu(h))


def benchmark(fused):
    torch.manual_seed(44)
    model=Model(fused).cuda(); x=torch.randn(512,256,device='cuda'); target=torch.randn_like(x)
    optimizer=torch.optim.SGD(model.parameters(),lr=1e-3,foreach=False)
    def step(verify=False):
        optimizer.zero_grad(set_to_none=True)
        output=model(x); loss=(output-target).square().mean(); loss.backward()
        if verify:
            checked=(output.detach().cpu(),torch.cat([p.grad.flatten() for p in model.parameters()]).detach().cpu())
        optimizer.step()
        if verify: return checked+(torch.cat([p.detach().flatten() for p in model.parameters()]).cpu(),)
    checked=step(True)
    for _ in range(10): step()
    times=[]
    for _ in range(5):
        torch.cuda.synchronize(); begin=time.perf_counter()
        for _ in range(30): step()
        torch.cuda.synchronize(); times.append((time.perf_counter()-begin)*1000/30)
    median=statistics.median(times)
    print(f'full model train step fused={fused}: median wall ms={median:.4f}')
    return checked,median


def main():
    torch.backends.cuda.matmul.allow_tf32=False
    print(f'torch={torch.__version__}, triton={triton.__version__}, GPU={torch.cuda.get_device_name(0)}')
    validate()
    truth,t0=benchmark(False); actual,t1=benchmark(True)
    for a,b in zip(actual,truth): torch.testing.assert_close(a,b,rtol=1e-3,atol=1e-5)
    print(f'model output/gradient/one SGD update match; baseline/fused ratio={t0/t1:.3f}')
    print('基线为PyTorch residual+F.rms_norm；双方均eager、FP32、一阶训练。无compile/AMP/多GPU或长期质量结论。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/06-capstone/44_fused_training.py END -->

<!-- OUTPUT:exercises/06-capstone/outputs/44_fused_training.txt START -->
```text
torch=2.8.0a0+5228986c39.nv25.05, triton=3.3.0, GPU=NVIDIA GeForce RTX 5090
forward and dx/dresidual/dweight: N=1/33/256, random/zero; FP32 finite-difference gradcheck passed
full model train step fused=False: median wall ms=0.5807
full model train step fused=True: median wall ms=0.5797
model output/gradient/one SGD update match; baseline/fused ratio=1.002
基线为PyTorch residual+F.rms_norm；双方均eager、FP32、一阶训练。无compile/AMP/多GPU或长期质量结论。
```
<!-- OUTPUT:exercises/06-capstone/outputs/44_fused_training.txt END -->
