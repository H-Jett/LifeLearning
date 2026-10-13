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
