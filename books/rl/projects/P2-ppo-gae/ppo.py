"""PPO+GAE读者骨架，全部输入为torch tensor，CPU验收。"""
import torch


def gae(rewards,values,next_values,terminated,ended,gamma,lam):
    """一维数组；返回advantages与advantages+values，两者停止梯度。
    terminated决定bootstrap，ended决定跨episode递推；末尾不读数组外数据。
    """
    raise NotImplementedError('TODO: gae')


def clip_loss(new_logp,old_logp,advantages,mask,epsilon):
    """同shape，mask为bool。按有效token取mean，old和advantages detach。
    无有效token抛ValueError，padding不应产生梯度。
    """
    raise NotImplementedError('TODO: clipped objective')


def ppo_step(theta,actions,old_logp,advantages,mask,lr,epsilon):
    """theta为单个Bernoulli logit Parameter；执行一次SGD，清旧grad。
    返回更新前loss float；old_logp/advantages不更新。
    """
    raise NotImplementedError('TODO: one SGD')
