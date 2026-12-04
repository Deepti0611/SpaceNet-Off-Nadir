"""Plot off-nadir robustness from the consolidated U-Net CSVs."""
import csv
from pathlib import Path
from collections import defaultdict
from statistics import mean, pstdev
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ANGLES = [7, 10, 29, 39, 47, 53]
GROUPS = {'Low (0–25°)': [7,10], 'Medium (>25–40°)': [29,39], 'High (>40°)': [47,53]}

def generate(source, output):
    with source.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    data = defaultdict(dict)
    names = {}
    for r in rows:
        if not r['iou'].strip():
            continue
        i = int(r['experiment_id']); a = float(r['angle_deg']); v = float(r['iou'])
        if not np.isfinite(v) or not 0 <= v <= 1:
            raise ValueError(f'Invalid IoU: {r}')
        if a in data[i]:
            raise ValueError(f'Duplicate angle {a} for experiment {i}')
        data[i][a] = v; names[i] = r['experiment']
    ids = sorted(data)
    if not ids:
        print('No angle results available.'); return
    angles = sorted(set(ANGLES).union(*(data[i] for i in ids)))
    labels = [names[i] for i in ids]
    matrix = np.array([[data[i].get(a, np.nan) for a in angles] for i in ids])
    dest = output / 'consolidated'; dest.mkdir(parents=True, exist_ok=True)
    def save(fig, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout(); fig.savefig(path, dpi=220, bbox_inches='tight'); plt.close(fig)
        print('Saved:', path)
    fig, ax = plt.subplots(figsize=(10,6))
    for i, row in zip(ids,matrix):
        ax.plot(angles,row,marker='o',label=names[i])
    ax.set(xlabel='Off-nadir angle (degrees)',ylabel='Test IoU',ylim=(0,1),xticks=angles,title='IoU vs off-nadir angle')
    ax.legend(bbox_to_anchor=(1.02,1),loc='upper left'); ax.grid(alpha=.25)
    save(fig,dest/'iou_vs_angle.png')
    fig, ax = plt.subplots(figsize=(10,max(4,len(ids)*.55)))
    im=ax.imshow(np.ma.masked_invalid(matrix),aspect='auto',vmin=0,vmax=1,cmap='viridis')
    ax.set(xticks=range(len(angles)),xticklabels=[f'{a:g}°' for a in angles],yticks=range(len(ids)),yticklabels=labels,title='Experiment-angle IoU heatmap')
    for y,row in enumerate(matrix):
        for x,v in enumerate(row):
            ax.text(x,y,f'{v:.3f}' if np.isfinite(v) else 'N/A',ha='center',va='center',color='white' if np.isfinite(v) and v<.55 else 'black')
    fig.colorbar(im,ax=ax,label='IoU'); save(fig,dest/'angle_iou_heatmap.png')
    folders=['unet_resnet34','unet_resnet34_linear_probe','unet_resnet34_partial','unet_resnet34_geometric','unet_resnet34_perspective','unet_resnet34_shadow','unet_resnet34_cbam_bce_dice','unet_resnet34_focal_dice','unet_resnet34_cbam_focal_dice']
    for i in ids:
        fig,ax=plt.subplots(figsize=(7,4)); a=sorted(data[i]); v=[data[i][x] for x in a]
        bars=ax.bar([f'{x:g}°' for x in a],v); ax.bar_label(bars,fmt='%.3f',padding=3)
        ax.set(title=names[i]+' — angle-wise IoU',ylabel='Test IoU',xlabel='Off-nadir angle',ylim=(0,1.08))
        save(fig,output/'individual'/folders[i-1]/'angle_iou.png')
    fig,ax=plt.subplots(figsize=(11,6)); x=np.arange(len(ids)); width=.25
    for j,(group,aa) in enumerate(GROUPS.items()):
        vals=[mean(data[i][a] for a in aa) if all(a in data[i] for a in aa) else np.nan for i in ids]
        ax.bar(x+(j-1)*width,vals,width,label=group)
    ax.set(xticks=x,xticklabels=labels,ylabel='Mean angle IoU (unweighted)',ylim=(0,1),title='IoU by viewing-angle category'); ax.tick_params(axis='x',rotation=35); ax.legend()
    save(fig,dest/'angle_category_comparison.png')
    # Use identical angle sets for fair mean and variability comparisons.
    complete=[i for i in ids if all(a in data[i] for a in ANGLES)]
    for filename,title,fn,signed in [
        ('mean_angle_iou','Mean IoU across six angles',lambda d:mean(d[a] for a in ANGLES),False),
        ('low_to_high_iou_drop','IoU drop from 7° to 53°',lambda d:d[7]-d[53],True),
        ('angle_iou_variability','IoU variability across six angles',lambda d:pstdev(d[a] for a in ANGLES),False)]:
        eligible=[i for i in ids if 7 in data[i] and 53 in data[i]] if signed else complete
        if not eligible:
            print('Skipped:',filename); continue
        vals=[fn(data[i]) for i in eligible]
        fig,ax=plt.subplots(figsize=(9,max(4,len(eligible)*.55)))
        bars=ax.barh([names[i] for i in eligible],vals); ax.bar_label(bars,fmt='%.3f',padding=4); ax.invert_yaxis(); ax.axvline(0,color='gray',linewidth=.8)
        ax.set(title=title,xlabel='IoU difference (negative = improvement)' if signed else 'IoU standard deviation' if 'variability' in filename else 'Mean IoU')
        ax.set_xlim(min(0,min(vals)*1.25-.02),max(.05,max(vals)*1.25+.02))
        save(fig,dest/(filename+'.png'))

if __name__ == '__main__':
    source=HERE/'csv'/'per_angle_comparison.csv'
    if not source.exists():
        raise SystemExit('Run generate_csv.py first.')
    generate(source,HERE/'graphs')
