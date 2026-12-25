"""Figure 5.8. Run after deeper_analysis.py."""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
root = Path(__file__).resolve().parent/'results'
data = pd.read_csv(root/'rating_errors.csv')
fig, ax = plt.subplots(figsize=(8.8,4.35), layout='constrained')
for d,offset,color in [('amazon',-.19,'#19456B'),('clothing',.19,'#00796B')]:
    part=data[data.dataset==d]
    bars=ax.bar(part.rating+offset,part.mae,.37,color=color,label=d.title())
    ax.bar_label(bars, labels=[f'{x:.2f}'.replace('.',',') for x in part.mae],padding=3,fontsize=13)
ax.set_xticks(range(1,6),[f'{x} sao' for x in range(1,6)],fontsize=14)
ax.set_ylim(0,2.2)
ax.set_ylabel('MAE (sao)', fontsize=14)
ax.spines[['right','top']].set_visible(False)
ax.grid(axis='y',color='#DAE1E6')
ax.set_axisbelow(True)
ax.legend(ncol=2,fontsize=13,frameon=False)
fig.savefig(root/'figures/rating_errors.png',dpi=190)
