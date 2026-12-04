"""Plot saved U-Net training histories; no model loading or retraining."""
import json
import math
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
PANELS = [('loss', 'Loss'), ('iou', 'IoU'), ('dice', 'Dice')]

def draw(ax, history, metric, label, best):
    plotted = False
    for prefix, name in [('train', 'Training'), ('validation', 'Validation')]:
        values = history.get(f'{prefix}_{metric}', [])
        if any(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
            y = [v if isinstance(v, (int, float)) and math.isfinite(v) else float('nan') for v in values]
            ax.plot(range(1, len(y)+1), y, marker='o', label=name)
            plotted = True
    ax.set(title=label, xlabel='Epoch', ylabel=label)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=.25)
    if metric != 'loss':
        ax.set_ylim(0, 1)
    if plotted:
        if best is not None:
            ax.axvline(best, linestyle='--', color='gray', label=f'Best val IoU epoch: {best}')
        ax.legend(fontsize=8)
    else:
        ax.text(.5,.5,'Not recorded',ha='center',va='center',transform=ax.transAxes)
    return plotted

def generate(records, output):
    for record in records:
        history = record.get('history', {})
        if not history:
            print('Skipping missing history:', record['experiment'])
            continue
        folder = output / record['folder']
        folder.mkdir(parents=True, exist_ok=True)
        title = 'U-Net ResNet34 — ' + record['experiment']
        best = record.get('best_validation_epoch')
        for metric, label in PANELS:
            fig, ax = plt.subplots(figsize=(7,4.5), layout='constrained')
            if draw(ax, history, metric, label, best):
                fig.suptitle(title)
                fig.savefig(folder / f'{metric}_curve.png', dpi=220)
            plt.close(fig)
        fig, axes = plt.subplots(1,3,figsize=(13,4.5),layout='constrained')
        for ax, (metric,label) in zip(axes,PANELS):
            draw(ax,history,metric,label,best)
        fig.suptitle(title)
        fig.savefig(folder / 'training_summary.png',dpi=220)
        plt.close(fig)
        print('Saved:', folder)

if __name__ == '__main__':
    source = HERE / 'collected_results.json'
    if not source.is_file():
        raise SystemExit('Run collect_results.py first.')
    generate(json.loads(source.read_text(encoding='utf-8-sig')), HERE / 'graphs' / 'individual')
