"""读者骨架：两步延迟奖励REINFORCE。题目见docs/chapters/03-policy-gradient/P1-reinforce.md。"""
import torch


def returns(rewards,gamma):
    """rewards[B,T] -> 同shape reward-to-go；gamma在[0,1]。"""
    raise NotImplementedError('TODO: discounted returns')


def reinforce_loss(logp,weights):
    """按每条路径sum后按batch mean；weights停止梯度，可正可负。"""
    raise NotImplementedError('TODO: policy loss')


def update(theta,actions,rewards,lr):
    """theta[2]是两时间Bernoulli logits，actions/rewards[B,2]。
    gamma=1，按上述目标执行一次SGD，清理旧grad；返回更新前loss float。
    """
    raise NotImplementedError('TODO: one update')


def train(theta,steps,batch_size,lr,seed):
    """重设torch seed；每步重采样两动作，末尾奖励=两动作均1。
    调用update；原地更新theta，返回steps个真实loss float。
    """
    raise NotImplementedError('TODO: online training')
