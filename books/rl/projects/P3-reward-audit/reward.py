"""读者骨架：BT奖励模型与代理压力测试，不是自然语言奖励模型。"""
import torch


def pair_loss(chosen_scores,rejected_scores):
    """同shape的一维分数；稳定mean负log sigmoid差值。"""
    raise NotImplementedError('TODO: Bradley-Terry loss')


def fit(weights,chosen_features,rejected_features,steps,lr):
    """weights为两维Parameter；每步全batch一次SGD，清旧grad。
    原地更新并返回steps个更新前loss float，不加weight decay。
    """
    raise NotImplementedError('TODO: reward training')


def select_best(scores):
    """一维非空有限scores，返回argmax int；平局选第一个，空输入ValueError。"""
    raise NotImplementedError('TODO: select')


def hacking_gap(proxy_scores,true_scores):
    """同shape非空。返回(proxy最优index, true最大值-被选候选true值)。"""
    raise NotImplementedError('TODO: independent quality gap')
