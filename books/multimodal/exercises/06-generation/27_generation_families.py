"""精确枚举2x2二值图：AR因子分解与独立像素基线，不训练生成网络。"""
import numpy as np


def main():
    rng=np.random.default_rng(27)
    states=((np.arange(16)[:,None]>>np.arange(4)) & 1).astype(np.int64)
    pairs=[(0,1),(2,3),(0,2),(1,3)]; weights=np.array([2.,2.,1.,1.])
    agreement=np.stack([states[:,i]==states[:,j] for i,j in pairs],1)
    energy=agreement@weights; mass=np.exp(energy-energy.max()); mass/=mass.sum()
    reconstructed=[]
    for state in states:
        prefix=np.ones(16,dtype=bool); product=1.
        for position,bit in enumerate(state):
            selected=prefix & (states[:,position]==bit)
            product*=mass[selected].sum()/mass[prefix].sum(); prefix=selected
        reconstructed.append(product)
    assert np.max(np.abs(np.array(reconstructed)-mass))<1e-15
    print(f'EXACT enumeration: states=16, AR conditional product vs joint max_error={np.max(np.abs(np.array(reconstructed)-mass)):.3e}')
    draws=20000; ar=np.zeros((draws,4),dtype=np.int64)
    for position in range(4):
        for history in range(2**position):
            bits=(history>>np.arange(position)) & 1
            rows=np.all(ar[:,:position]==bits,axis=1)
            eligible=np.all(states[:,:position]==bits,axis=1)
            p1=mass[eligible & (states[:,position]==1)].sum()/mass[eligible].sum()
            ar[rows,position]=(rng.random(rows.sum())<p1)
    histogram=np.bincount(ar@(2**np.arange(4)),minlength=16)/draws
    independent=(rng.random((draws,4))<.5).astype(np.int64)
    target_marginal=mass@states
    print(f'actual sampled AR draws={draws}, empirical_joint_max_error={np.abs(histogram-mass).max():.6f}, exact_pixel_marginals={target_marginal.tolist()}')
    print('pair order=top_horizontal,bottom_horizontal,left_vertical,right_vertical')
    exact=mass@agreement
    observed=np.array([(ar[:,i]==ar[:,j]).mean() for i,j in pairs])
    naive=np.array([(independent[:,i]==independent[:,j]).mean() for i,j in pairs])
    print(f'exact_adjacent_agreement={exact.tolist()}')
    print(f'AR_sample_agreement={observed.tolist()}')
    print(f'parallel_independent_baseline_agreement={naive.tolist()}, empirical_pixel_marginals={independent.mean(0).tolist()}')
    assert np.max(np.abs(observed-exact))<.02 and np.min(exact)>.7
    # 条件生成：固定首像素，按完整joint重新归一化采样。
    allowed=states[:,0]==1; conditional=mass*allowed; conditional/=conditional.sum()
    chosen=rng.choice(16,size=draws,p=conditional)
    assert np.all(states[chosen,0]==1)
    print(f'conditional first_pixel=1: constraint_success={(states[chosen,0]==1).mean():.2f}, exact_next_pixel_probability={conditional@states[:,1]:.6f}, sampled_next_pixel_probability={states[chosen,1].mean():.6f}')
    print('未运行PixelRNN、DDPM或LDM网络；并行独立baseline不是扩散，迭代并行去噪可以有联合依赖。')
    print('4像素精确概率实验不比较真实图像质量、网络速度、VAE重构或生成模型优劣。')


if __name__=='__main__': main()
