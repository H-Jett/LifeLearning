"""CPU精确枚举：基线保留期望但不保证降低方差；同batch均值偏差。"""
import itertools
import numpy as np


def main():
    p=.8; actions=np.array([0.,1.]); prob=np.array([1-p,p]); score=actions-p
    expected=p*(1-p)
    for name,b in [('none',0.),('value',p),('optimal_scalar',1-p)]:
        g=score*(actions-b); mean=prob@g; var=prob@(g-mean)**2
        assert abs(mean-expected)<1e-12
        print(f'exact Bernoulli p=.8 {name}: baseline={b:.3f}, mean_gradient={mean:.6f}, single_sample_variance={var:.6f}')
    bad=score*(actions-actions); print(f'action-dependent baseline=reward: mean_gradient={prob@bad:.6f} vs true={expected:.6f}')
    mean_estimate=0.; loo_estimate=0.
    for a in itertools.product([0.,1.],repeat=2):
        values=np.array(a); probability=np.prod(np.where(values==1,p,1-p))
        mean_estimate+=probability*np.mean((values-p)*(values-values.mean()))
        loo_estimate+=probability*np.mean((values-p)*(values-values[::-1]))
    assert abs(mean_estimate-expected/2)<1e-12 and abs(loo_estimate-expected)<1e-12
    print(f'exact batch2: own-batch mean baseline gradient={mean_estimate:.6f}; leave-one-out baseline gradient={loo_estimate:.6f}')
    print('解析式枚举而非LLM训练。价值基线可增方差，本例最小方差基线0.2，而V=0.8。')


if __name__=='__main__': main()
