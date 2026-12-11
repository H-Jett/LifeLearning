"""CPU GAE逆递推与独立有限求和，区分bootstrap和episode延续mask。"""
import numpy as np


def gae(rewards,values,next_values,terminated,ended,gamma,lam):
    delta=rewards+gamma*(~terminated)*next_values-values
    advantage=np.zeros_like(delta); tail=0.
    for t in reversed(range(len(delta))):
        tail=delta[t]+gamma*lam*(not ended[t])*tail; advantage[t]=tail
    return delta,advantage


def main():
    r=np.array([1.,2.,3.,4.]); v=np.array([.5,.6,.7,.8]); nv=np.array([.6,5.,.8,0.])
    terminal=np.array([False,False,False,True]); ended=np.array([False,True,False,True])
    for lam in (0.,.95,1.):
        d,a=gae(r,v,nv,terminal,ended,.9,lam); ref=np.zeros(4)
        for t in range(4):
            for k in range(t,4):
                ref[t]+=(.9*lam)**(k-t)*d[k]
                if ended[k]: break
        assert np.max(abs(ref-a))<1e-12
        print(f'actual CPU lambda={lam}: delta={d}, advantage={a}, value_target={a+v}, finite_sum_error={abs(ref-a).max():.3e}')
    _,correct=gae(r,v,nv,terminal,ended,.9,.95)
    _,wrong_boot=gae(r,v,nv,ended,ended,.9,.95)
    _,wrong_cross=gae(r,v,nv,terminal,terminal,.9,.95)
    print(f'negative controls: zero_bootstrap_at_truncation_error={abs(wrong_boot-correct).max():.6f}, continue_trace_across_reset_error={abs(wrong_cross-correct).max():.6f}')
    # lambda1目标应等于完整片段回报加截断尾bootstrap：1+.9*2+.9^2*5=6.85。
    _,a=gae(r,v,nv,terminal,ended,.9,1.)
    assert abs(a[0]+v[0]-6.85)<1e-12 and abs(a[2]+v[2]-6.6)<1e-12
    print('第一段外部截断尾价值5，第二段自然终止；数据为明确fixture，无真实critic/控制性能或最佳lambda声明。')


if __name__=='__main__': main()
