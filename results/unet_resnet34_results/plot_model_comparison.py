"""Generate overall U-Net experiment comparison charts from Step 2 CSVs."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
METRICS = ['iou', 'dice', 'precision', 'recall', 'f1']
LABELS = ['IoU', 'Dice', 'Precision', 'Recall', 'F1']

def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def number(row, key):
    try:
        value = float(row.get(key, ''))
        return value if np.isfinite(value) else None
    except (ValueError, TypeError):
        return None

def generate(rows, folder):
    folder.mkdir(parents=True, exist_ok=True)
    def save(fig, name):
        fig.tight_layout()
        fig.savefig(folder / name, dpi=220, bbox_inches='tight')
        plt.close(fig)
        print('Saved:', folder / name)
    def skip(name):
        (folder / name).unlink(missing_ok=True)
        print('Skipped:', name, '(required data unavailable)')
    def bar(key, title, name, ranked=False):
        data = [(r['experiment'], number(r,key)) for r in rows if number(r,key) is not None]
        if not data:
            skip(name); return
        if ranked: data.sort(key=lambda x:x[1], reverse=True)
        fig, ax = plt.subplots(figsize=(10, max(4, .55*len(data)+1.5)))
        bars = ax.barh([x[0] for x in data], [x[1] for x in data])
        ax.invert_yaxis(); ax.set_xlim(0,1.08); ax.set_xticks(np.arange(0,1.01,.2))
        ax.bar_label(bars, fmt='%.4f', padding=4)
        ax.set_xlabel('Score (0–1)'); ax.set_title(title); ax.grid(axis='x',alpha=.2)
        save(fig,name)
    bar('iou','Overall test IoU','overall_iou_comparison.png')
    bar('dice','Overall test Dice','overall_dice_comparison.png')
    bar('iou','Experiment ranking by test IoU','experiment_ranking.png',True)
    bar('best_validation_iou','Best recorded validation IoU','best_validation_iou.png')
    for keys, labels, title, name in [(['precision','recall'],['Precision','Recall'],'Test precision vs recall','precision_recall_comparison.png'),(METRICS,LABELS,'Overall test metrics','all_metrics_comparison.png')]:
        data = [r for r in rows if any(number(r,k) is not None for k in keys)]
        if not data: skip(name); continue
        fig, ax = plt.subplots(figsize=(max(10,len(data)*1.5),6))
        x=np.arange(len(data)); width=.8/len(keys)
        for i,(k,label) in enumerate(zip(keys,labels)):
            vals=[number(r,k) for r in data]
            ax.bar(x+(i-(len(keys)-1)/2)*width,[v if v is not None else np.nan for v in vals],width,label=label)
        ax.set_xticks(x,[r['experiment'] for r in data],rotation=35,ha='right')
        ax.set_ylim(0,1); ax.set_ylabel('Score'); ax.set_title(title); ax.legend(); ax.grid(axis='y',alpha=.2)
        save(fig,name)
    baseline=next((number(r,'iou') for r in rows if str(r['experiment_id'])=='1'),None)
    name='baseline_improvement.png'
    data=[(r['experiment'],number(r,'iou')-baseline) for r in rows if baseline is not None and str(r['experiment_id'])!='1' and number(r,'iou') is not None]
    if not data: skip(name)
    else:
        fig,ax=plt.subplots(figsize=(10,max(4,.55*len(data)+1.5)))
        bars=ax.barh([x[0] for x in data],[100*x[1] for x in data]); ax.invert_yaxis(); ax.axvline(0,linewidth=1)
        ax.bar_label(bars,fmt='%+.2f',padding=4); ax.margins(x=.2)
        ax.set_xlabel('IoU change (percentage points)'); ax.set_title('Test IoU change from baseline'); ax.grid(axis='x',alpha=.2)
        save(fig,name)

if __name__=='__main__':
    source=HERE/'csv'/'overall_comparison.csv'
    if not source.is_file(): raise SystemExit('Run generate_csv.py first.')
    generate(read_csv(source), HERE/'graphs'/'consolidated')
