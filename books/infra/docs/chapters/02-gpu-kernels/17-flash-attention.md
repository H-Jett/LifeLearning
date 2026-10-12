# 第 17 章 FlashAttention 拆解：在线 Softmax 与 IO

> 目标：推导怎样分块计算完整注意力而不物化 N×N 分数，手写一个简版前向。
> 同时理解 FlashAttention 1/2/3 各自解决的层面；本章实验不是三个优化版本的性能复现。

## 17.1 大中间矩阵才是问题的一部分

普通注意力先计算 `S=QKᵀ/sqrt(D)`，再 `P=softmax(S)`，最后 `O=PV`。
一个头、N 个 token、float32 时，一份分数矩阵占 `4*N*N` 字节。
即使算术吞吐高，把 S/P 写出再读回也会产生大量 IO。[1][2]

FlashAttention[^flash-attention] 的稠密路线保留全部合法 query/key 交互，改变计算分块与存储方式。
“exact”指没有把稠密注意力替换为低秩/稀疏近似，不保证不同浮点执行顺序逐位相同。
稠密计算工作仍有 O(N²D) 项；减少大中间矩阵不等于把算术复杂度降为线性。[1]

## 17.2 为什么不能独立 softmax 每个 key 块

一个 query 对所有 key 的分母是全局的。把每个小块各自归一化后简单相加，会把每块都当作概率和为 1，
既丢失块间相对权重，也改变最终输出。分块必须同时携带全局归一化信息。[1][2]

对已处理 keys，维护三份状态：最大分数 m、相对 m 的指数和 l、未归一化输出向量 u。
对新块 scores s 与对应 V，定义：[1][2]

```text
m_new = max(m, max(s))
alpha = exp(m - m_new)
p = exp(s - m_new)
l_new = alpha*l + sum(p)
u_new = alpha*u + p @ V_block
```

最后 `O=u/l`。初始化 `m=-inf,l=0,u=0`，每个有效 query 至少要有一个合法 key。
alpha 将旧状态从旧最大值的尺度换到新最大值尺度，保证新旧块可以相加。
把这条缩放漏掉，就不是同一个 softmax。[1]

## 17.3 手写简版：一个 Q 块循环扫 K/V

本章 Triton 一个 program 处理 16 条 query，每次加载 32 条 K/V，
局部得分块是 16×32；累积 m/l/u，最后写 O。

```mermaid
flowchart LR
    Q["载入一个 Q 块"] --> S["当前 K/V 块：局部 QKᵀ"]
    S --> M["更新 m / l / u"] --> N["下一 K/V 块"] --> S
    M --> O["全部 keys 结束：O = u/l"]
```

它没有在 PyTorch allocator 里创建 N×N 张量；不同 Q 块仍需读取 K/V。
如何进一步分配数据复用、Tensor Core、流水线与 warp 工作，是优化实现的另一个层面。
本章用 FP32 IEEE `tl.dot`，只支持连续单头 self-attention `[N,D]`，D=32/64，且无 dropout。
没有 autograd、GQA、任意 mask、批次维度、变长 packing 或优化版前后向。

## 17.4 因果 mask 必须按全局位置

causal attention 允许 `key_position <= query_position`，比较的是整条序列里的位置。
只用局部块下标会让边界之外的未来 key 被错误放进来。
本章在局部 scores 上同时应用 key 尾部与全局因果条件，然后才参与归约。[2]

首 query 只能看第一个 V。修改后面的 V 而首 query 输出不变，是一个独立的因果性检查。
完全被 mask 的行涉及 `-inf-(-inf)` 与零分母，必须有明确接口规则；本章有效 query 都有合法 key，
未实现任意 mask 下的全屏蔽行语义。

## 17.5 三个论文版本，改进的层面不同

| 论文 | 本章要记住的改进层面 | 来源 |
|---|---|---|
| FlashAttention（2022） | IO-aware tiling、在线归一化、反向重算避免存储大概率矩阵 | [1] |
| FlashAttention-2（2023） | 减少非 matmul 工作，改进 block/warp 工作划分与并行度 | [3] |
| FlashAttention-3（2024） | 针对 Hopper 的异步执行与重叠，研究低精度路径与精度处理 | [4] |

这张表比较指定论文，并不是截至今天所有实现的版本清单。
不能因为 GPU 名里有 Blackwell，就直接使用论文里 Hopper 专用代码；
作者实现的设备、CUDA、dtype、head dimension 支持需按具体版本核对。[5]
本章在 RTX 5090 上运行的教学 kernel，没有使用或复现 FlashAttention-3 的 Hopper 优化。

## 17.6 反向为什么可以重算

标准实现可能保存概率矩阵供反向使用。FlashAttention 用前向保存的统计量，在反向按块重建需要的概率。
增加一些计算，换来不读写完整大矩阵，体现“FLOPs 更多但更快”的 IO 取舍。[1]
还要正确处理 dropout 的随机状态、mask 与梯度归约，不能给前向套一个函数就假设训练可用。
本章练习不实现反向，因此只用于机制检查。

## 17.7 真机：数学对齐与分配峰值

RTX 5090、torch `2.8.0a0+5228986c39.nv25.05`、Triton 3.3.0。
N=1/33/67/128、D=32/64，双向与因果模式全部与 float64 完整注意力对照通过；
未来 V 扰动的检查也通过。测试用容差，未要求任意浮点路径逐位一致。

另测 D=64 的双向前向，计一次调用相对当前已分配内存的 **PyTorch allocated 峰值增量**：

| N | 显式完整注意力（B） | 在线教学实现（B） | 一份 float32 分数矩阵（B） |
|---:|---:|---:|---:|
| 512 | 2,228,224 | 131,072 | 1,048,576 |
| 1024 | 8,650,752 | 262,144 | 4,194,304 |

本次在线增量恰等于最终输出大小 `N*D*4`；片上寄存器/shared memory 不由这项 PyTorch 指标计量。
表格不代表进程总显存、reserved cache、所有外部库 workspace，更不是全模型显存。
它验证了本实验没有物化大分数矩阵，**没有测量官方 FlashAttention 的速度**。
PyTorch SDPA 也可根据条件选择不同实现；不能把本章显式公式当成所有 `scaled_dot_product_attention` 调用的真实后端。[6]

## 17.8 思考题

1. 为什么对每个 key 块独立 softmax 后直接相加不对？alpha 在修正什么？
2. 不存 N×N 矩阵是否意味着计算复杂度变成 O(ND)？“exact”保证位级一致吗？
3. 未来 V 扰动测试能验证什么，不能替代什么？
4. 在线实现 allocated 峰值只有输出大小，能否据此说整个进程只用这么多显存？

> 📖 **参考答案**：[Q1](../../qa/17-flash-attention-qa.md#q1) · [Q2](../../qa/17-flash-attention-qa.md#q2) · [Q3](../../qa/17-flash-attention-qa.md#q3) · [Q4](../../qa/17-flash-attention-qa.md#q4)

## 17.9 一手资料

查阅日期：2026-10-12。递推公式同时核对原论文、官方 Triton 教程与本章 float64 真源。

1. [FlashAttention v2 论文](https://arxiv.org/html/2205.14135v2)：IO、tiling、在线归一化与反向重算。
2. [Triton 官方 Fused Attention](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)：分块递推与因果处理。
3. [FlashAttention-2 论文](https://arxiv.org/html/2307.08691v1)：工作划分与并行。
4. [FlashAttention-3 论文](https://arxiv.org/html/2407.08608v2)：Hopper 异步执行与低精度。
5. [作者实现](https://github.com/Dao-AILab/flash-attention)：各路线的支持条件与实现。
6. [PyTorch 2.8 SDPA](https://docs.pytorch.org/docs/2.8/generated/torch.nn.functional.scaled_dot_product_attention.html)：语义、dropout 与后端选择。

## 17.10 附录：源码与真实输出

在本书目录运行 `python scripts/run_exercises.py 17`。

<!-- CODE:exercises/02-gpu-kernels/17_online_attention.py START -->
```python
#!/usr/bin/env python
"""第 17 章：单头 FP32 的简版分块在线注意力前向。

仅连续 CUDA Q/K/V[N,D]，self-attention，支持 causal，D=32/64。
不支持 dropout、反向、GQA、任意 attention mask；不是优化版 FlashAttention。
"""
import math
import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def attention(Q,K,V,O,N:tl.constexpr,D:tl.constexpr,CAUSAL:tl.constexpr,
              BM:tl.constexpr,BN:tl.constexpr):
    rows=tl.program_id(0)*BM+tl.arange(0,BM)
    dims=tl.arange(0,D)
    keys=tl.arange(0,BN)
    q=tl.load(Q+rows[:,None]*D+dims[None,:],mask=rows[:,None]<N,other=0.0)
    m=tl.full((BM,),-float("inf"),tl.float32)
    l=tl.zeros((BM,),tl.float32)
    acc=tl.zeros((BM,D),tl.float32)
    for start in range(0,N,BN):
        cols=start+keys
        k=tl.load(K+cols[None,:]*D+dims[:,None],mask=cols[None,:]<N,other=0.0)
        v=tl.load(V+cols[:,None]*D+dims[None,:],mask=cols[:,None]<N,other=0.0)
        scores=tl.dot(q,k,input_precision="ieee")*(D**-0.5)
        valid=cols[None,:]<N
        if CAUSAL: valid=valid & (cols[None,:]<=rows[:,None])
        scores=tl.where(valid,scores,-float("inf"))
        new_m=tl.maximum(m,tl.max(scores,1))
        alpha=tl.exp(m-new_m)
        p=tl.exp(scores-new_m[:,None])
        l=l*alpha+tl.sum(p,1)
        acc=acc*alpha[:,None]+tl.dot(p,v,input_precision="ieee")
        m=new_m
    result=acc/l[:,None]
    tl.store(O+rows[:,None]*D+dims[None,:],result,mask=rows[:,None]<N)


def custom(q,k,v,causal):
    n,d=q.shape
    if d not in [32,64] or n<1 or any(t.shape!=q.shape or t.dtype!=torch.float32
        or not t.is_contiguous() or not t.is_cuda for t in [q,k,v]):
        raise ValueError("需要同形连续 CUDA FP32 [N,D]，N>0，D=32/64")
    out=torch.empty_like(q)
    attention[(triton.cdiv(n,16),)](q,k,v,out,n,d,causal,16,32,num_warps=4)
    return out


def reference(q,k,v,causal):
    logits=q@k.T/math.sqrt(q.shape[-1])
    if causal:
        logits=logits.masked_fill(torch.ones_like(logits,dtype=torch.bool).triu(1),-float("inf"))
    return logits.softmax(-1)@v


def memory(fn):
    fn(); torch.cuda.synchronize()
    base=torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    output=fn(); torch.cuda.synchronize()
    return output,torch.cuda.max_memory_allocated()-base


def main():
    if not torch.cuda.is_available(): raise RuntimeError("需要 CUDA")
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32=False
    print(f"GPU={torch.cuda.get_device_name(0)}, torch={torch.__version__}, triton={triton.__version__}")
    for n in [1,33,67,128]:
        for d in [32,64]:
            q,k,v=[torch.randn(n,d,device="cuda") for _ in range(3)]
            for causal in [False,True]:
                out=custom(q,k,v,causal)
                truth=reference(q.double(),k.double(),v.double(),causal).float()
                torch.testing.assert_close(out,truth,rtol=3e-4,atol=3e-5)
                assert torch.isfinite(out).all()
    print("N=1/33/67/128，D=32/64，双向/因果：全部与 float64 对照通过")
    # 因果性：改变未来 V，第一条 query 的输出不应变化。
    q,k,v=[torch.randn(67,32,device="cuda") for _ in range(3)]
    altered=v.clone(); altered[1:]+=100
    torch.testing.assert_close(custom(q,k,v,True)[0],custom(q,k,altered,True)[0],rtol=0,atol=0)
    print("未来 V 扰动不影响首 query：通过")
    print("\n单次前向新增 PyTorch allocated 峰值；不是总显存/保留缓存")
    for n in [512,1024]:
        q,k,v=[torch.randn(n,64,device="cuda") for _ in range(3)]
        baseline,base_bytes=memory(lambda:reference(q,k,v,False))
        fused,fused_bytes=memory(lambda:custom(q,k,v,False))
        torch.testing.assert_close(fused,baseline,rtol=3e-4,atol=3e-5)
        print(f"N={n}, dense_peak={base_bytes}B, online_peak={fused_bytes}B, "
              f"one_score_matrix={n*n*4}B")
    print("只验证前向与分块存储；没有实现或测量 FlashAttention-2/3 的完整优化。")


if __name__=="__main__": main()
```
<!-- CODE:exercises/02-gpu-kernels/17_online_attention.py END -->

<!-- OUTPUT:exercises/02-gpu-kernels/outputs/17_online_attention.txt START -->
```text
GPU=NVIDIA GeForce RTX 5090, torch=2.8.0a0+5228986c39.nv25.05, triton=3.3.0
N=1/33/67/128，D=32/64，双向/因果：全部与 float64 对照通过
未来 V 扰动不影响首 query：通过

单次前向新增 PyTorch allocated 峰值；不是总显存/保留缓存
N=512, dense_peak=2228224B, online_peak=131072B, one_score_matrix=1048576B
N=1024, dense_peak=8650752B, online_peak=262144B, one_score_matrix=4194304B
只验证前向与分块存储；没有实现或测量 FlashAttention-2/3 的完整优化。
```
<!-- OUTPUT:exercises/02-gpu-kernels/outputs/17_online_attention.txt END -->

[^flash-attention]: [FlashAttention](../../glossary.md#flash-attention)。
