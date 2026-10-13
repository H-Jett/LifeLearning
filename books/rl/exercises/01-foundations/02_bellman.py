"""CPU解析线性方程、迭代与独立MC路径；固定策略不是控制。"""
import numpy as np


def main():
    p=np.array([[.25,.75],[.4,.6]]); r=np.array([1.,-.2]); gamma=.9
    exact=np.linalg.solve(np.eye(2)-gamma*p,r); v=np.zeros(2)
    for _ in range(400): v=r+gamma*p@v
    residual=np.max(np.abs(v-(r+gamma*p@v)))
    assert np.max(np.abs(v-exact))<1e-12
    print(f'actual CPU fixed-policy continuing chain: V={exact}, iterative_residual={residual:.3e}')
    rng=np.random.default_rng(2); samples=20000; horizon=160
    for initial in (0,1):
        state=np.full(samples,initial); returns=np.zeros(samples); discount=1.
        for _ in range(horizon):
            returns+=discount*r[state]
            state=(rng.random(samples)>=p[state,0]).astype(int); discount*=gamma
        se=returns.std(ddof=1)/np.sqrt(samples)
        print(f'actual MC start={initial}, n={samples}, horizon={horizon}, mean={returns.mean():.6f}, SE={se:.6f}, exact={exact[initial]:.6f}, tail_bound={gamma**horizon/(1-gamma):.3e}')
        assert abs(returns.mean()-exact[initial])<5*se+gamma**horizon/(1-gamma)
    print(f'declared episodic example: V(work)=2, cash_Q=1, invest_Q=-.2+.9*2=1.6, equal-policy_V=1.3; truncated bootstrap=1.6 vs wrong_zero_tail=-.2')
    print('未学习策略；持续链gamma<1，独立MC以160步截取，明确尾部界。')


if __name__=='__main__': main()
