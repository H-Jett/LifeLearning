"""从实际训练日志绘制loss；运行前先执行第37章。"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

base=Path(__file__).resolve().parents[2]
loss=np.load(base/'.exercise-artifacts/mm37_history.npz')['loss']
fig,ax=plt.subplots(figsize=(6,3.4),facecolor='white')
ax.set_facecolor('white'); ax.plot(np.arange(1,len(loss)+1),loss,color='#56B4E9',lw=.7,alpha=.5,label='Batch loss')
window=20; smooth=np.convolve(loss,np.ones(window)/window,mode='valid')
ax.plot(np.arange(window,len(loss)+1),smooth,color='#0072B2',lw=1.2,label='20-step mean')
ax.set(xlabel='Optimizer step',ylabel='Answer-only cross entropy',title='Actual tiny HF VLM training')
ax.grid(alpha=.2); ax.legend(); fig.tight_layout()
target=base/'docs/chapters/07-audio-omni/figures'; target.mkdir(exist_ok=True)
fig.savefig(target/'ch37_training.png',dpi=160); print('saved figures/ch37_training.png')
