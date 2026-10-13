from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

base=Path(__file__).resolve().parents[2]; data=np.load(base/'.exercise-artifacts/rl19_stability.npz')
fig,axes=plt.subplots(2,2,figsize=(8,5.5),facecolor='white')
for index,(ax,label) in enumerate(zip(axes.flat,['Proxy reward','Independent quality','KL to reference','Policy entropy'])):
    ax.set_facecolor('white')
    for key,color in zip(data.files,['#D55E00','#0072B2','#009E73']):
        ax.plot(np.arange(200),data[key][:,index],color=color,lw=1.2,label=key.replace('_','='))
    ax.set(xlabel='Optimizer step',ylabel=label); ax.grid(alpha=.2)
axes[0,0].legend(); fig.suptitle('Actual population optimization of a wrong proxy')
fig.tight_layout(); target=base/'docs/chapters/07-engineering/figures'; target.mkdir(parents=True,exist_ok=True)
fig.savefig(target/'ch19_stability.png',dpi=160)
