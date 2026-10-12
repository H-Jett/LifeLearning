# 第 48 章 AI infra面试：先给规格，再给证据

> 目标：用全书实验回答工程问答，完成一个带边界与布局契约的GPU前向题。

## 48.1 回答问题的四步

先说前提，再给机制/推导，接着给可复现实验，最后说明范围。
“我知道FP8”“我跑过FP8前后向”“我验证过长程收敛”需要不同证据。
本章是作者编排的复习清单，不宣称任何公司的考题频率或面试保证。

```mermaid
flowchart LR
    A["规格：shape/布局/精度/边界"] --> B["数学与参考实现"] --> C["真机正确性"] --> D["计时/剖析/比较"] --> E["约束与结论"]
```

## 48.2 快问快答：把结论与前提放在一起

| 问题 | 回答起点 | 复现实验 |
|---|---|---|
| KV cache存什么、占多少？ | 每层保存K/V；层数、KV heads、head dim、token数、dtype一起计入 | [第2章](../01-inference/02-kv-cache.md) |
| 为什么continuous batching有用？ | 不同请求进度不同，可在完成后接纳新请求；看调度与延迟目标 | [第42章](../06-capstone/42-local-serving.md) |
| 算子融合一定更快吗？ | 省存取/launch，也可能增加寄存器或重计算；需完整步证据 | [第44章](../06-capstone/44-fused-training.md) |
| compile与Graph有什么区别？ | 编译改变执行实现；Graph重放捕获的执行，需稳定资源及正确更新 | [第20章](../03-framework/20-cuda-graph.md)、[第21章](../03-framework/21-compilation.md) |
| DDP平均梯度就是全局mean吗？ | 等样本/等目标分母时才可直接等权；不等分母需加权 | [第26章](../04-distributed/26-ddp.md) |
| TP可以随意切tensor吗？ | 切分与数学维度对应；Row/Column层的归约与bias有不同位置 | [第28章](../04-distributed/28-tensor-parallel.md) |
| all-reduce慢一定是网络慢吗？ | 同步晚到、数据量、拓扑与其他流工作都影响等待 | [第32章](../04-distributed/32-collectives.md)、[第41章](../05-training/41-cluster-observability.md) |
| optimizer checkpoint保存权重就够吗？ | 还包括optimizer/scheduler/RNG/数据进度与分布式状态契约 | [第37章](../05-training/37-checkpoint.md) |
| GPU利用率高就是MFU高吗？ | 利用率不等于模型有效FLOPs/约定峰值；先明确计数与计时 | [第38章](../05-training/38-efficiency.md) |
| FP8用了就能宣称训练成功吗？ | 要分清存储、真实低精度计算、校准、梯度误差及收敛 | [第35章](../05-training/35-mixed-precision.md) |
| atomic/zero-copy各保证什么？ | atomic操作与算法进度不同；sendfile减少指定复制边界 | [第46章](46-os-network.md) |
| 参数少一定算得少/更快吗？ | 共享权重仍可反复应用；MAC和运行时间需分开 | [第47章](47-ml-cv.md) |

这些是已有章节的复述，不引入新的性能数字。答题时补上该章实际设备、测试规模和未验证项。

## 48.3 手撕题路线

| 层级 | 本书练习 | 验收重点 |
|---|---|---|
| 逐元素/行归约 | [第14章](../02-gpu-kernels/14-row-kernels.md) | mask、中性元、dtype |
| 矩阵/scan | [第15章](../02-gpu-kernels/15-matrix-scan.md) | 边界tile、归约方向与scan顺序 |
| 在线attention | [第17章](../02-gpu-kernels/17-flash-attention.md) | m/l/u递推、mask与分块等价 |
| 融合前后向 | [第44章](../06-capstone/44-fused-training.md) | 输入/参数梯度与完整训练步 |
| 机器学习基础 | [第47章](47-ml-cv.md) | loss分母、链式法则、shape |

[LeetGPU题库](https://leetgpu.com/challenges)提供GPU练习入口，[Deep-ML](https://www.deep-ml.com/)提供ML练习入口。[1][2]
平台题目、评测机器与接口可变化；做题时阅读当前规格，不把本机结果当平台排名。
本章练习为自拟题，没有向平台提交，也没有复制平台题目正文。

## 48.4 自拟题：strided masked softmax

规格先于代码：

- 输入同设备CUDA float32二维X、同shape bool mask，X各值有限；mask true表示有效。
- M可为0，1≤N≤2048，支持非负二维stride的切片与转置；输出连续。
- 每行仅在有效位置归一化，屏蔽位置为0；**整行屏蔽约定输出全0**。
- 只实现前向，不支持NaN/Inf输入、不提供autograd反向，不给速度目标。

整行屏蔽是本章应用契约，不是PyTorch softmax对全−inf输入的默认语义。
包装器检查shape/dtype/device/N，有限值由调用者保证，避免偷偷加入同步扫描。
Triton官方softmax教程说明行内减最大值、power-of-two扩展与mask加载；
PyTorch文档给出softmax归一化定义。[3][4] 我们在此基础上另定义空有效集合。

## 48.5 两个容易漏的边界

第一，地址按 `row*stride0+col*stride1` 计算，不能默认row*N+col。
X与mask分别传stride；输出才使用连续布局。
第二，整行无有效元素时max会是−inf，若直接做score−max得到未定义数值结果。
本章先判断has_valid；空行使用安全max=0、分母=1，并让所有numerator=0。

本机RTX5090、Triton3.3.0，对照GPU torch float64参考：

| shape/布局 | 最大绝对误差 |
|---|---:|
| 3×1 / 连续 | 0 |
| 7×33 / 隔列切片 | 1.192e−7 |
| 5×257 / 转置 | 5.960e−8 |
| 4×2048 / 连续 | 1.192e−7 |
| 0×33 / 空batch | 0 |

各项还检查输出有限、有效行和为1、空有效行全0、输入和mask不变。
参考计算实际在GPU上以float64执行；“float64”不意味着CPU实验。
误差使用rtol2e−5/atol2e−6约束，Triton exp允许近似。[3]
没有运行race检测器/内存检查器；这些用例支持功能正确性，不是所有合法shape的形式证明。

## 48.6 性能追问如何继续

先保留正确实现，再根据目标shape决定每行warp数、行间映射和是否多阶段归约。
N上界扩大后不能只把BLOCK拉大：资源与occupancy约束也会变化。
公平计时应包含预热、同步边界和同功能基线，明确是否包括分配与数据搬运。
本章没有计时；如果面试官追问提速，提出可验证假设并指定profiler观测项，别直接报倍率。

## 48.7 思考题

1. 普通softmax参考为什么不足以验收整行屏蔽约定？
2. 连续shape全通过，为什么转置与隔列切片仍值得单独检查？
3. 如何区分“会解释”“功能跑通”“性能有效”“生产可用”的证据？

> 📖 **参考答案**：[Q1](../../qa/48-interview-qa.md#q1) · [Q2](../../qa/48-interview-qa.md#q2) · [Q3](../../qa/48-interview-qa.md#q3)

## 48.8 一手资料

查阅日期：2026-10-12。平台只作为练习入口；本章规格、用例与结论来自仓库代码和本机日志。

1. [LeetGPU官方题库](https://leetgpu.com/challenges)。
2. [Deep-ML官方首页](https://www.deep-ml.com/)。
3. [Triton官方fused softmax教程](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)：mask、归约、近似exp。
4. [PyTorch2.8 softmax](https://docs.pytorch.org/docs/2.8/generated/torch.nn.functional.softmax.html)：定义与dtype。

## 48.9 附录：代码与真实输出

本书目录运行 `python scripts/run_exercises.py 48`，需要CUDA GPU和Triton。

<!-- CODE:exercises/07-extra/48_interview_kernel.py START -->
```python
"""自拟面试练习：strided masked softmax；空有效行约定输出0，不含反向。"""
import torch
import triton
import triton.language as tl


@triton.jit
def kernel(X,M,Y,N:tl.constexpr,XS0:tl.constexpr,XS1:tl.constexpr,
           MS0:tl.constexpr,MS1:tl.constexpr,BLOCK:tl.constexpr):
    row=tl.program_id(0); col=tl.arange(0,BLOCK); inside=col<N
    valid=tl.load(M+row*MS0+col*MS1,inside,other=0).to(tl.int1)
    x=tl.load(X+row*XS0+col*XS1,inside,other=0)
    score=tl.where(valid,x,-float('inf'))
    has_valid=tl.sum(valid.to(tl.int32),0)>0
    maximum=tl.where(has_valid,tl.max(score,0),0.)
    numerator=tl.where(valid,tl.exp(score-maximum),0.)
    denominator=tl.sum(numerator,0)
    result=numerator/tl.where(has_valid,denominator,1.)
    tl.store(Y+row*N+col,result,inside)


def softmax(x,mask):
    if x.ndim!=2 or mask.shape!=x.shape or x.dtype!=torch.float32 or mask.dtype!=torch.bool:
        raise ValueError('require 2D float32 x and same-shape bool mask')
    if not x.is_cuda or mask.device!=x.device or not 1<=x.shape[1]<=2048:
        raise ValueError('require same CUDA device and 1<=N<=2048')
    if any(s<0 for s in (*x.stride(),*mask.stride())):
        raise ValueError('negative strides unsupported')
    # 调用者保证所有输入分数有限；不执行额外GPU同步检查。
    y=torch.empty(x.shape,device=x.device,dtype=x.dtype)
    if x.shape[0]:
        kernel[(x.shape[0],)](x,mask,y,x.shape[1],*x.stride(),*mask.stride(),
                              BLOCK=triton.next_power_of_2(x.shape[1]),num_warps=4)
    return y


def reference(x,mask):
    any_valid=mask.any(1,keepdim=True)
    scores=x.double().masked_fill(~mask,-torch.inf)
    safe=torch.where(any_valid,scores,torch.zeros_like(scores))
    return torch.softmax(safe,1).masked_fill(~mask,0).float()


def main():
    torch.manual_seed(48)
    print(f'GPU={torch.cuda.get_device_name()}; torch={torch.__version__}; triton={triton.__version__}')
    for rows,columns,layout in [(3,1,'contiguous'),(7,33,'slice'),(5,257,'transpose'),
                                (4,2048,'contiguous'),(0,33,'contiguous')]:
        if layout=='slice':
            x=torch.randn(rows,columns*2,device='cuda')[:,::2]
            mask=(torch.rand(rows,columns*2,device='cuda')>.3)[:,::2]
        elif layout=='transpose':
            x=torch.randn(columns,rows,device='cuda').T
            mask=(torch.rand(columns,rows,device='cuda')>.3).T
        else:
            x=torch.randn(rows,columns,device='cuda')
            mask=torch.rand(rows,columns,device='cuda')>.3
        x.mul_(20)
        if rows: mask[0]=False
        before=x.clone(); mask_before=mask.clone()
        y=softmax(x,mask); expected=reference(x,mask)
        torch.testing.assert_close(y,expected,rtol=2e-5,atol=2e-6)
        assert torch.isfinite(y).all() and torch.equal(x,before) and torch.equal(mask,mask_before)
        if rows:
            torch.testing.assert_close(y.sum(1),mask.any(1).float(),rtol=2e-5,atol=2e-6)
            assert not y[0].any()
        error=(y-expected).abs().max().item() if y.numel() else 0.
        print(f'shape={[rows,columns]}, layout={layout}, x_stride={x.stride()}, mask_stride={mask.stride()}, max_error={error:.3e}; finite/row_sum/all-masked/input-unchanged PASS')
    try: softmax(torch.randn(2,4),torch.ones(2,4,dtype=torch.bool))
    except ValueError: print('CPU contract rejection PASS')
    else: raise AssertionError('CPU accepted')
    print('本章自拟规格，不是平台原题提交；仅前向功能验证，无性能排名/反向/NaN或Inf输入支持。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/07-extra/48_interview_kernel.py END -->

<!-- OUTPUT:exercises/07-extra/outputs/48_interview_kernel.txt START -->
```text
GPU=NVIDIA GeForce RTX 5090; torch=2.8.0a0+5228986c39.nv25.05; triton=3.3.0
shape=[3, 1], layout=contiguous, x_stride=(1, 1), mask_stride=(1, 1), max_error=0.000e+00; finite/row_sum/all-masked/input-unchanged PASS
shape=[7, 33], layout=slice, x_stride=(66, 2), mask_stride=(66, 2), max_error=1.192e-07; finite/row_sum/all-masked/input-unchanged PASS
shape=[5, 257], layout=transpose, x_stride=(1, 5), mask_stride=(1, 5), max_error=5.960e-08; finite/row_sum/all-masked/input-unchanged PASS
shape=[4, 2048], layout=contiguous, x_stride=(2048, 1), mask_stride=(2048, 1), max_error=1.192e-07; finite/row_sum/all-masked/input-unchanged PASS
shape=[0, 33], layout=contiguous, x_stride=(33, 1), mask_stride=(33, 1), max_error=0.000e+00; finite/row_sum/all-masked/input-unchanged PASS
CPU contract rejection PASS
本章自拟规格，不是平台原题提交；仅前向功能验证，无性能排名/反向/NaN或Inf输入支持。
```
<!-- OUTPUT:exercises/07-extra/outputs/48_interview_kernel.txt END -->
