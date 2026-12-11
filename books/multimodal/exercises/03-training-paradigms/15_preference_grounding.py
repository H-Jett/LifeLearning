"""CPU DPO公式与条件依赖反例；两观察ID不是图片，不复现RLHF/VLM质量。"""
import torch
import torch.nn.functional as F


def train(conditional):
    logits=torch.nn.Parameter(torch.zeros(2 if conditional else 1,2,dtype=torch.float64))
    reference=torch.full((2,2),-torch.log(torch.tensor(2.,dtype=torch.float64))).detach()
    chosen=torch.tensor([0,1]); rejected=1-chosen; rows=torch.arange(2)
    optimizer=torch.optim.Adam([logits],lr=.1)
    first=None
    for _ in range(120):
        probabilities=F.log_softmax(logits if conditional else logits.expand(2,-1),-1)
        ratio=probabilities-reference
        margin=.5*(ratio[rows,chosen]-ratio[rows,rejected])
        loss=F.softplus(-margin).mean()
        independent=F.binary_cross_entropy_with_logits(margin,torch.ones_like(margin))
        torch.testing.assert_close(loss,independent,rtol=1e-12,atol=1e-12)
        if first is None: first=loss.item()
        optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
    final=F.softmax(logits if conditional else logits.expand(2,-1),-1).detach()
    correct=final[rows,chosen]
    if conditional: assert (correct>.99).all()
    else: torch.testing.assert_close(correct,torch.full_like(correct,.5))
    assert not reference.requires_grad
    print(f'conditional={conditional}, steps=120, beta=.5, loss_first={first:.6f}, loss_last={loss.item():.6f}, chosen_probabilities={correct.tolist()}, reference_frozen=True')


def main():
    torch.manual_seed(15); torch.set_num_threads(1)
    print(f'CPU preference mechanics, torch={torch.__version__}; two synthetic observation IDs with opposite preferred symbols')
    train(True); train(False)
    ref=torch.tensor([.4,.3,.3],dtype=torch.float64)
    policy=torch.tensor([.35,.1,.55],dtype=torch.float64)
    margin=.5*((policy[0]/ref[0]).log()-(policy[1]/ref[1]).log())
    assert policy[0]<ref[0] and margin>0
    print(f'constructed relative preference: chosen_prob .4->.35, rejected .3->.1, beta-scaled_margin={margin.item():.6f}>0; positive margin does not guarantee chosen absolute probability rises')
    a=torch.log(torch.tensor([.8,.8,.8],dtype=torch.float64))
    b=torch.log(torch.tensor([.6],dtype=torch.float64))
    assert a.sum()<b.sum() and a.mean()>b.mean()
    print(f'sequence A token_probs=.8,.8,.8: sum_logp={a.sum().item():.6f}, mean_logp={a.mean().item():.6f}; B token_prob=.6: sum_logp={b.sum().item():.6f}; ranking flips with mean; no DPO reference correction in this illustration')
    truth=torch.tensor([1,0,1,0,0,0],dtype=torch.bool)
    predictions=torch.tensor([1,1,1,0,1,0],dtype=torch.bool)
    tp=(truth&predictions).sum().item(); fp=((~truth)&predictions).sum().item()
    recall=tp/truth.sum().item(); precision=tp/(tp+fp)
    accuracy=(truth==predictions).double().mean().item()
    all_no=(~truth).double().mean().item()
    print(f'toy object questions: accuracy={accuracy:.6f}, precision={precision:.6f}, recall={recall:.6f}; always_no accuracy={all_no:.6f}, recall=0')
    print('偏好优化仅拟合两个条件ID的符号，不证明grounding或消除幻觉；未跑奖励模型、PPO、mDPO或RLHF-V。')


if __name__=='__main__': main()
