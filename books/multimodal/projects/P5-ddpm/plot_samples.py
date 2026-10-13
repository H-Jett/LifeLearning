"""从评分时真实生成的样本画网格；不保存参考实现。"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

book=Path(__file__).resolve().parents[2]
data=np.load(book/'.exercise-artifacts/p5_samples.npz')
fig,axes=plt.subplots(5,8,figsize=(8,5.5),layout='constrained')
for row in range(5):
    for col in range(8):
        axis=axes[row,col]
        x=data['prototypes'][col%4,0] if row==0 else data['generated'][(row-1)*8+col,0]
        axis.imshow(x,cmap='gray',vmin=-1,vmax=1,interpolation='nearest'); axis.set_xticks([]); axis.set_yticks([])
        if col==0: axis.set_ylabel('Data' if row==0 else 'Sample',fontsize=8)
fig.suptitle('P5: controlled 8x8 patterns and actual DDPM samples',fontsize=12)
path=book/'docs/chapters/06-generation/figures'; path.mkdir(parents=True,exist_ok=True)
fig.savefig(path/'p5_ddpm_samples.png',dpi=150,facecolor='white')
print('saved docs/chapters/06-generation/figures/p5_ddpm_samples.png; display clips grayscale to [-1,1], metrics use unclipped samples')
