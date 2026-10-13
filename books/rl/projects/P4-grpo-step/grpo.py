"""读者骨架：真实tiny HF Llama的一次GRPO更新。"""
import torch


def group_advantages(rewards):
    """rewards[P,G], G>=2；population std +1e-8；返回detach，同分组全0。"""
    raise NotImplementedError('TODO: group advantages')


def token_logps(model,input_ids,attention_mask):
    """返回[B,L-1]，第i列是输入i位置logit对input_ids[i+1]的log概率。"""
    raise NotImplementedError('TODO: shifted action probabilities')


def grpo_loss(new_logp,old_logp,ref_logp,advantages,mask,epsilon,beta):
    """logp/mask[B,T], advantages[B]；逐序列有效token均值后batch均值。
    old/ref/adv detach，KL项exp(ref-new)-(ref-new)-1；任一空序列ValueError。
    """
    raise NotImplementedError('TODO: clipped policy plus KL')


def step(model,batch,old_logp,ref_logp,advantages,lr,epsilon,beta):
    """batch含input_ids/attention_mask/response_mask，执行一次SGD，清grad。
    返回更新前loss float；model保持eval以与old概率口径一致。
    """
    raise NotImplementedError('TODO: one actual model update')
