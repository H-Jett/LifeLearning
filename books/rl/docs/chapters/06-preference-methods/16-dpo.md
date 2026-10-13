# 第16章 · DPO及其变体

## 16.1 消掉分区函数，保留偏好条件

第13章KL约束奖励解可反写$r(x,y)=\beta\log(\pi(y\mid x)/\pi_{ref}(y\mid x))+C(x)$。代入同prompt BT分数差，$C(x)$抵消，经典DPO[^dpo]得到：
$$L=-\log\sigma\!\left(\beta\left[\log\frac{\pi_\theta(y_w\mid x)}{\pi_{ref}(y_w\mid x)}-\log\frac{\pi_\theta(y_l\mid x)}{\pi_{ref}(y_l\mid x)}\right]\right).$$

损失直接训练策略，无需先拟合独立RM再在线PPO。[DPO论文v3](https://arxiv.org/abs/2305.18290v3)与[作者实现](https://github.com/eric-mitchell/direct-preference-optimization)核对重参数化和经典离线流程。假设的奖励/KL偏好模型与有限网络、固定数据不同，不能把推导称为任意任务与PPO完全等价。

## 16.2 概率账本决定是否还是同一目标

回答序列log概率为每个有效回答token（按协议包含EOS）条件log概率之和，prompt只作条件，不加进分数。chosen/rejected须同prompt，token边界、截断、EOS一致；长度均值代替求和改变目标，不能说只是数值稳定。

reference冻结，但参数与processor版本仍要登记。若reference等于初始actor，初始偏好logit为0、loss为log2；不是说所有候选初始概率相同。DPO优化相对差，chosen绝对概率不保证增加，因为也可能主要降低rejected。

## 16.3 实际tiny语言模型训练

CPU随机HF Llama vocab8、hidden32、1层、eager。两个prompt分别偏好[3,EOS6]与[4,EOS6]，rejected相反。没有实际自然语言tokenizer，ID含义为本章定义。Adam0.003、beta0.2、200步，回答两个token求和。

初始loss约0.693147；实际末loss、chosen/rejected log概率和relative margin见输出。reference无grad，两个prompt第一个回答argmax另报。验收relative margin>5、loss低于起点，不预设必须提高某一绝对概率。它证明固定偏好目标可训练，不证明人类偏好泛化或自然语言质量。

## 16.4 变体改变了哪些假设

| 方法与原始资料 | 输入与核心变化 | 不能省略的条件 |
|---|---|---|
| DPO | 成对偏好、logistic目标 | reference与序列概率 |
| [IPO](https://arxiv.org/abs/2310.12036) | 偏好与平方目标，限制相对margin的拟合方式 | 原文概率/归一约定，非简单换函数名 |
| [KTO](https://arxiv.org/abs/2402.01306) | 单条回答的可取/不可取反馈，效用与参考点 | 正负权重、参考项与具体实现 |

这里只核对原始方法定位，没有运行IPO/KTO或比较榜单。偏好噪声、长度混杂和数据覆盖不足仍会传入训练；更低loss不消除它们。离线训练不采新候选，部署策略变化后可能离开标注覆盖范围，需独立评测或补数据。

\`\`\`mermaid
flowchart LR
 X[同prompt chosen与rejected] --> P[actor回答logp]
 X --> R[冻结reference回答logp]
 P --> D[两回答相对log比值差]
 R --> D --> L[偏好分类loss]
\`\`\`

查阅2026-10-13。没有在线DPO、真实偏好数据、变长答案实验或通用性能比较；本例两个答案长度相同，无法检验sum/mean的长度差异。

[^dpo]: [DPO](../../glossary.md#dpo)。

## 16.5 思考题

1. DPO为什么要求同prompt？
2. 初始loss log2是否意味着候选等概率？
3. chosen概率一定增加吗？

> 📖 **参考答案**：[Q1](../../qa/16-dpo-qa.md#q1) · [Q2](../../qa/16-dpo-qa.md#q2) · [Q3](../../qa/16-dpo-qa.md#q3)

## 16.6 代码与实际输出

在本书目录运行 `python scripts/run_exercises.py 16`。

<!-- CODE:exercises/06-preference-methods/16_dpo.py START -->
```python
"""CPU真实tiny HF Llama DPO训练；answer-only序列概率与冻结reference。"""
import copy
import torch
from torch.nn import functional as F
from transformers import LlamaConfig,LlamaForCausalLM


def main():
    torch.set_num_threads(1); torch.manual_seed(16)
    config=LlamaConfig(vocab_size=8,hidden_size=32,intermediate_size=64,num_hidden_layers=1,
                      num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=32,pad_token_id=0)
    config._attn_implementation='eager'; model=LlamaForCausalLM(config).eval()
    ref=copy.deepcopy(model).requires_grad_(False).eval()
    # 两个prompt偏好相反：chosen与rejected都保留共同EOS6。
    ids=torch.tensor([[1,2,3,6],[1,5,4,6],[1,2,4,6],[1,5,3,6]])
    def logps(m):
        logits=m(input_ids=ids,use_cache=False).logits[:,1:3]
        return logits.log_softmax(-1).gather(-1,ids[:,2:4,None]).squeeze(-1).sum(1)
    with torch.no_grad(): reference=logps(ref); before=logps(model).clone()
    optimizer=torch.optim.Adam(model.parameters(),lr=.003); losses=[]
    for _ in range(200):
        values=logps(model); margin=(values[:2]-values[2:])-(reference[:2]-reference[2:])
        loss=-F.logsigmoid(.2*margin).mean()
        optimizer.zero_grad(); loss.backward(); optimizer.step(); losses.append(loss.detach().item())
    with torch.no_grad():
        after=logps(model); relative=(after[:2]-after[2:])-(reference[:2]-reference[2:])
        next_logits=model(input_ids=ids[:2,:2],use_cache=False).logits[:,-1]
    assert relative.min()>5 and losses[-1]<losses[0]
    assert all(p.grad is None for p in ref.parameters())
    print(f'actual CPU tiny HF DPO:2 opposite-context pairs,answer2 tokens including EOS6,beta.2,Adam.003,200 steps; loss {losses[0]:.6f}->{losses[-1]:.6f}')
    print(f'actual chosen_sequence_logp before={before[:2].tolist()}, after={after[:2].tolist()}, rejected_after={after[2:].tolist()}, relative_margins={relative.tolist()}, first_answer_argmax={next_logits.argmax(-1).tolist()}, reference_grad=None')
    print('没有把prompt概率加入序列logp；相同2-token答案的sum不能验证变长mean/sum差异。无真实偏好或通用语义质量结论。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/06-preference-methods/16_dpo.py END -->

<!-- OUTPUT:exercises/06-preference-methods/outputs/16_dpo.txt START -->
```text
actual CPU tiny HF DPO:2 opposite-context pairs,answer2 tokens including EOS6,beta.2,Adam.003,200 steps; loss 0.693147->0.001928
actual chosen_sequence_logp before=[-4.083117485046387, -4.2093377113342285], after=[-0.08585967868566513, -0.7682639360427856], rejected_after=[-31.41207504272461, -32.09484100341797], relative_margins=[31.251798629760742, 31.372278213500977], first_answer_argmax=[3, 4], reference_grad=None
没有把prompt概率加入序列logp；相同2-token答案的sum不能验证变长mean/sum差异。无真实偏好或通用语义质量结论。
```
<!-- OUTPUT:exercises/06-preference-methods/outputs/16_dpo.txt END -->
