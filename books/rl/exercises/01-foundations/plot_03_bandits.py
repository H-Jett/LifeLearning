from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

base=Path(__file__).resolve().parents[2]; data=np.load(base/'.exercise-artifacts/rl03_bandits.npz')
fig,ax=plt.subplots(figsize=(6,3.4),facecolor='white'); ax.set_facecolor('white')
for name,color in zip(data.files,['#D55E00','#0072B2','#E69F00','#009E73']):
    ax.plot(np.arange(1,1001),data[name],label=name,color=color,lw=1.2)
ax.set(xlabel='Pull',ylabel='Mean cumulative pseudo-regret',title='100 independent seeds, stationary Bernoulli bandit')
ax.grid(alpha=.2); ax.legend(); fig.tight_layout()
target=base/'docs/chapters/01-foundations/figures'; target.mkdir(exist_ok=True)
fig.savefig(target/'ch03_bandits.png',dpi=160)
