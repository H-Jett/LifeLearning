"""CPU 小样本：真实 DistributedSampler 和保持文档隔离的 packing 前向/loss。"""
import torch
from torch.utils.data import DistributedSampler


def main():
    torch.set_num_threads(1)
    dataset=list(range(17))
    for drop in (False,True):
        samplers=[DistributedSampler(dataset,num_replicas=3,rank=rank,shuffle=True,seed=36,drop_last=drop) for rank in range(3)]
        first=[list(s) for s in samplers]
        assert first==[list(s) for s in samplers]
        for s in samplers: s.set_epoch(1)
        second=[list(s) for s in samplers]
        assert first!=second
        visits=[item for rank_ids in first for item in rank_ids]
        unique=len(set(visits)); duplicates=len(visits)-unique; missing=17-unique
        assert (len(visits),duplicates,missing)==((15,0,2) if drop else (18,1,0))
        print(f'DistributedSampler drop_last={drop}: visits={len(visits)}, unique={unique}, repeated={duplicates}, missing={missing}; epoch shuffle changes')
    torch.manual_seed(36)
    docs=[torch.randint(0,32,(n,)) for n in (3,5,2,6)]
    token_embedding=torch.randn(32,8,dtype=torch.float64)
    position_embedding=torch.randn(8,8,dtype=torch.float64)
    head=torch.randn(8,32,dtype=torch.float64)
    def logits(tokens,positions,allowed):
        hidden=token_embedding[tokens]+position_embedding[positions]
        scores=hidden@hidden.T/8**0.5
        attention=scores.masked_fill(~allowed,-torch.inf).softmax(-1)@hidden
        return attention@head
    references=[]; total_loss=0.0; targets=0
    for doc in docs:
        positions=torch.arange(len(doc))
        allowed=positions[:,None]>=positions[None,:]
        out=logits(doc,positions,allowed); references.append(out)
        total_loss+=torch.nn.functional.cross_entropy(out[:-1],doc[1:],reduction='sum')
        targets+=len(doc)-1
    packed_loss=0.0; differences=[]
    for ids in ([0,1],[2,3]):
        tokens=torch.cat([docs[i] for i in ids])
        positions=torch.cat([torch.arange(len(docs[i])) for i in ids])
        segments=torch.cat([torch.full((len(docs[i]),),i) for i in ids])
        order=torch.arange(len(tokens))
        causal=order[:,None]>=order[None,:]
        allowed=causal & (segments[:,None]==segments[None,:])
        actual=logits(tokens,positions,allowed)
        expected=torch.cat([references[i] for i in ids])
        torch.testing.assert_close(actual,expected,rtol=1e-12,atol=1e-12)
        valid=segments[:-1]==segments[1:]  # 文档末尾不预测下一文档首 token。
        packed_loss+=torch.nn.functional.cross_entropy(actual[:-1][valid],tokens[1:][valid],reduction='sum')
        wrong=logits(tokens,positions,causal)
        differences.append((wrong-expected).abs().max().item())
    torch.testing.assert_close(packed_loss/targets,total_loss/targets,rtol=1e-12,atol=1e-12)
    assert max(differences)>0.01
    print(f'isolated packing: padded_slots=24, packed_slots=16, input_tokens=16, effective_targets={targets}')
    print(f'global mean CE: independent={total_loss.item()/targets:.9f}, packed={packed_loss.item()/targets:.9f}')
    print(f'without document isolation: max logit difference={max(differences):.6f}; negative example detected')
    print('CPU float64、内存中四篇随机文档；无 TB IO、worker 吞吐或训练性能评测。')


if __name__=='__main__': main()
