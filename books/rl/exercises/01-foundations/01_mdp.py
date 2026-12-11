#!/usr/bin/env python
"""第 1 章：两条路径的小 MDP。只用标准库，CPU 真机可复现。

评估给定策略，不执行策略学习。精确枚举与采样统计相互对照。
step 使用 observation,reward,terminated,truncated,info 五项接口，
但这个教学环境不是继承 Gymnasium 的完整 Env。
"""

from collections import Counter
import math
import platform
import random
from statistics import mean, stdev


class TinyMDP:
    # (当前状态, 动作) -> (下一状态, reward)
    TRANSITIONS = {
        ("start", "cash"): ("terminal", 1.0),
        ("start", "invest"): ("work", -0.2),
        ("work", "finish"): ("terminal", 2.0),
    }

    def __init__(self, max_steps=None):
        if max_steps is not None and max_steps < 1:
            raise ValueError("max_steps 必须为正数或 None")
        self.max_steps = max_steps
        self.reset()

    def reset(self):
        self.state, self.steps, self.done = "start", 0, False
        return self.state, {}

    def step(self, action):
        if self.done:
            raise RuntimeError("episode 已结束，请先 reset")
        key = (self.state, action)
        if key not in self.TRANSITIONS:
            raise ValueError("当前状态下动作无效")
        self.state, reward = self.TRANSITIONS[key]
        self.steps += 1
        terminated = self.state == "terminal"
        truncated = (not terminated and self.max_steps is not None
                     and self.steps >= self.max_steps)
        self.done = terminated or truncated
        return self.state, reward, terminated, truncated, {}


def rollout(env, invest_probability, rng):
    if not 0 <= invest_probability <= 1:
        raise ValueError("策略概率须在 [0,1] 内")
    state, _ = env.reset()
    trajectory = []
    while True:
        action = ("invest" if rng.random() < invest_probability else "cash") \
                 if state == "start" else "finish"
        next_state, reward, terminated, truncated, _ = env.step(action)
        trajectory.append((state, action, reward, next_state, terminated, truncated))
        state = next_state
        if terminated or truncated:
            return trajectory


def discounted_return(trajectory, gamma):
    return sum(gamma ** t * transition[2] for t, transition in enumerate(trajectory))


def exact_return(invest_probability, gamma):
    # 两条完整路径的解析答案，不依赖 rollout 实现。
    return (1 - invest_probability) * 1.0 + invest_probability * (-0.2 + gamma * 2.0)


def validate():
    rng = random.Random(1)
    cash = rollout(TinyMDP(), 0, rng)
    invest = rollout(TinyMDP(), 1, rng)
    assert [t[2] for t in cash] == [1.0]
    assert [t[2] for t in invest] == [-0.2, 2.0]
    for gamma in [0.0, 0.4, 0.9, 1.0]:
        for p in [0.0, 0.5, 1.0]:
            enumerated = (1-p) * discounted_return(cash, gamma) + p * discounted_return(invest, gamma)
            assert math.isclose(enumerated, exact_return(p, gamma), abs_tol=1e-12)
    limited = rollout(TinyMDP(max_steps=1), 1, rng)
    assert limited[-1][3:] == ("work", False, True)
    terminal = rollout(TinyMDP(max_steps=1), 0, rng)
    assert terminal[-1][3:] == ("terminal", True, False)
    for env, action, error in [(TinyMDP(), "finish", ValueError),
                               (TinyMDP(max_steps=1), "invest", RuntimeError)]:
        if error is RuntimeError:
            env.step(action)
        try:
            env.step(action)
        except error:
            pass
        else:
            raise AssertionError("无效动作/结束后 step 必须报错")
    print("解析回报、gamma 边界、终止/截断、无效动作检查通过。")


def sampling():
    episodes, gamma = 10000, 0.9
    print(f"\n固定策略评估：episodes={episodes}, gamma={gamma}, seed=20261012")
    print("policy        exact_G   sampled_G      SE     work_visits mean_step_reward")
    for name, p in [("cash", 0.0), ("mixed", 0.5), ("invest", 1.0)]:
        rng, env = random.Random(20261012), TinyMDP()
        returns, rewards, visits = [], [], Counter()
        for _ in range(episodes):
            trajectory = rollout(env, p, rng)
            returns.append(discounted_return(trajectory, gamma))
            rewards.extend(t[2] for t in trajectory)
            visits.update(t[0] for t in trajectory)
        se = stdev(returns) / math.sqrt(episodes)
        print(f"{name:10} {exact_return(p,gamma):9.4f} {mean(returns):11.4f} "
              f"{se:9.4f} {visits['work']:15} {mean(rewards):16.4f}")


def main():
    print(f"Python={platform.python_version()}, device=CPU, dependency=standard-library")
    validate()
    for p in [0.0, 1.0]:
        trajectory = rollout(TinyMDP(), p, random.Random(0))
        print(f"\np(invest)={p:.1f}: {trajectory}")
    sampling()
    print("\n折扣改变目标：")
    for gamma in [0.4, 0.9, 1.0]:
        print(f"gamma={gamma:.1f}: cash_G={exact_return(0,gamma):.2f}, "
              f"invest_G={exact_return(1,gamma):.2f}")
    limited = rollout(TinyMDP(max_steps=1), 1, random.Random(0))
    print(f"\n外部 max_steps=1: {limited}")
    print(f"观测片段回报={discounted_return(limited,0.9):.2f}; "
          f"完整 invest 路径回报={exact_return(1,0.9):.2f}")
    print("本练习只评估固定策略，没有训练网络或执行 RL 更新。")


if __name__ == "__main__":
    main()
