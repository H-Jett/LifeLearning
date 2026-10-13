"""展示第28章真实保存的二维样本，不能使用人工绘制分布替代模型输出。"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

values=np.load('.exercise-artifacts/mm28_samples.npz')
fig,axes=plt.subplots(1,3,figsize=(10,3.4),layout='constrained')
for axis,key,title,color in zip(axes,['reference','untrained','trained'],
                                ['Data reference','Untrained DDPM','Trained DDPM'],['#0072B2','#E69F00','#009E73']):
    x=values[key]; axis.scatter(x[:,0],x[:,1],s=2,alpha=.25,color=color,rasterized=True)
    axis.set(xlim=(-3,3),ylim=(-3,3),title=title,xlabel='x1',ylabel='x2',aspect='equal')
    axis.grid(alpha=.15)
    inside=(np.abs(x)<=3).all(1).mean()
    axis.text(.03,.03,f'In shown window: {inside:.1%}',transform=axis.transAxes,fontsize=8)
path=Path('docs/chapters/06-generation/figures'); path.mkdir(parents=True,exist_ok=True)
fig.savefig(path/'ch28_ddpm_samples.png',dpi=150,facecolor='white')
print('saved docs/chapters/06-generation/figures/ch28_ddpm_samples.png')
