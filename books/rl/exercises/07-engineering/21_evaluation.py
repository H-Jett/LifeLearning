"""CPU受控评测fixture：分母、pass@k精确枚举和prompt配对bootstrap。"""
import itertools
import math
import numpy as np


def pass_at_k(n,c,k):
    if not 0<=c<=n or not 1<=k<=n: raise ValueError('invalid n/c/k')
    return 1. if n-c<k else 1-math.comb(n-c,k)/math.comb(n,k)


def main():
    n,c,k=10,3,2
    enumerated=np.mean([any(i<c for i in subset) for subset in itertools.combinations(range(n),k)])
    estimator=pass_at_k(n,c,k); assert abs(estimator-enumerated)<1e-12
    print(f'exact candidate subset enumeration n={n},correct={c},k={k}: pass@k={estimator:.6f}, enumeration={enumerated:.6f}')
    for count in (0,10): assert pass_at_k(10,count,2)==bool(count)
    before=[True,True,False,None,False,None]; after=[True,True,False,None,None,None]
    for name,values in [('before',before),('after',after)]:
        success=sum(x is True for x in values); valid=sum(x is not None for x in values)
        print(f'declared parsing fixture {name}: correct={success}, all_requests={len(values)}, parsed={valid}, fair_accuracy={success/len(values):.6f}, conditional_only_accuracy={success/valid:.6f}')
    baseline=np.array([[1,1,0,0],[1,0,0,0],[1,1,1,0],[0,0,0,0],[1,1,0,0],[1,0,0,0]],dtype=float)
    candidate=np.array([[1,1,1,0],[1,1,0,0],[1,1,1,0],[1,0,0,0],[1,0,0,0],[1,1,0,0]],dtype=float)
    delta=(candidate-baseline).mean(1); rng=np.random.default_rng(21)
    indices=rng.integers(6,size=(10000,6)); bootstrap=delta[indices].mean(1)
    lo,hi=np.quantile(bootstrap,[.025,.975])
    print(f'actual CPU calculation on declared6-prompt x4-response fixture: before={baseline.mean():.6f}, after={candidate.mean():.6f}, paired_delta={delta.mean():.6f}, prompt_cluster_bootstrap95=[{lo:.6f},{hi:.6f}], replicates=10000')
    quality=np.array([1,0,0,1]); proxy=np.array([.2,.9,.8,.1])
    print(f'declared best-of4: oracle_any_success={quality.max()}, proxy_selected_quality={quality[proxy.argmax()]}; pass@k oracle event is not selected-answer quality')
    print('不是真实模型benchmark；CI只有6个prompt且条件固定，不包含训练seed/judge系统误差，也未执行候选代码。')


if __name__=='__main__': main()
