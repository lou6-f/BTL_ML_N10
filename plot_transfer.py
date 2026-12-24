"""Rebuild report figure 5.7 from results/advanced.csv."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent / 'results'
frame = pd.read_csv(root / 'advanced.csv')
scores = frame.pivot(index=['source','target'], columns='representation', values='macro_f1').sort_index()
fig, ax = plt.subplots(figsize=(9,4.8), layout='constrained')
for name, offset, color in [('TF-IDF', -.18, '#12436b'), ('MiniLM', .18, '#00796b')]:
    bars = ax.barh([i + offset for i in range(len(scores))], scores[name], .33, label=name, color=color)
    ax.bar_label(bars, labels=[f'{x:.4f}'.replace('.', ',') for x in scores[name]], padding=4, fontsize=13)
ax.set_yticks(range(len(scores)), [f'{s.title()} → {t.title()}' for s,t in scores.index], fontsize=13)
ax.set_xlim(0,.715)
ax.invert_yaxis()
ax.legend(loc='lower center', bbox_to_anchor=(.5,1), ncol=2, frameon=False, fontsize=13)
ax.set_xlabel('Macro-F1', fontsize=13)
ax.spines[:].set_visible(False)
fig.savefig(root / 'figures/transfer.png', dpi=200)
