"""Generate Markdown segmentation reports from collected U-Net results."""
import json
from pathlib import Path
from statistics import mean, pstdev

HERE = Path(__file__).resolve().parent
METRICS = ('iou', 'dice', 'precision', 'recall', 'f1')
LABELS = ('IoU', 'Dice', 'Precision', 'Recall', 'F1')

def fmt(value):
    return 'N/A' if value is None else f'{value:.4f}'

def at(series, index):
    return series[index] if 0 <= index < len(series) else None

def generate(records, root=HERE):
    root = Path(root)
    output = root / 'reports'
    output.mkdir(parents=True, exist_ok=True)
    for r in records:
        h = r.get('history', {})
        overall = r.get('overall', {})
        best = r.get('best_validation_epoch')
        lines = [f"# Experiment {r['experiment_id']} — U-Net ResNet34: {r['experiment']}", '',
                 '## Overall test performance', '',
                 f"Test images: {r.get('test_samples') if r.get('test_samples') is not None else 'N/A'}", '',
                 '| Metric | Score |', '|---|---:|']
        lines += [f'| {label} | {fmt(overall.get(key))} |' for key, label in zip(METRICS, LABELS)]
        lines += ['', '## Angle-wise test performance', '', '| Angle (degrees) | Samples | IoU | Dice | Precision | Recall | F1 |', '|---:|---:|---:|---:|---:|---:|---:|']
        angles = sorted(r.get('per_angle', {}).items(), key=lambda x: float(x[0]))
        for angle, v in angles:
            samples = v.get('samples')
            lines.append(f"| {angle} | {samples if samples is not None else 'N/A'} | " + ' | '.join(fmt(v.get(k)) for k in METRICS) + ' |')
        if not angles:
            lines.append('| N/A | N/A | N/A | N/A | N/A | N/A | N/A |')
        lines += ['', '## Training summary', '', '| Metric | First epoch | Final epoch |', '|---|---:|---:|']
        for k in ('train_loss','validation_loss','train_iou','validation_iou','train_dice','validation_dice'):
            s = h.get(k, [])
            lines.append(f"| {k.replace('_',' ').title()} | {fmt(s[0] if s else None)} | {fmt(s[-1] if s else None)} |")
        lines += ['', f'Best validation IoU epoch: {best if best is not None else "N/A"}',
                  f"Best validation IoU: {fmt(r.get('best_validation_iou'))}",
                  f"Validation Dice at that epoch: {fmt(at(h.get('validation_dice', []), best-1) if best else None)}", '', '## Convergence and possible overfitting', '']
        tr, va = h.get('train_loss', []), h.get('validation_loss', [])
        paired = [(i,t,v) for i,(t,v) in enumerate(zip(tr,va)) if t is not None and v is not None]
        if len(paired) >= 2:
            i,t,v = min(paired,key=lambda x:x[2]); j,tf,vf = paired[-1]
            lines.append(f'- Minimum paired validation loss: {v:.4f} at epoch {i+1}; final paired validation loss: {vf:.4f}.')
            if j>i and tf<t and vf>v:
                lines.append('- Training loss falls while validation loss rises after its minimum: possible overfitting.')
            else:
                lines.append('- No opposing loss trend detected by this simple endpoint check; this does not rule out overfitting.')
        else:
            lines.append('- Insufficient paired loss history for assessment.')
        ti, vi = h.get('train_iou', []), h.get('validation_iou', [])
        if ti and vi and len(ti)==len(vi) and ti[-1] is not None and vi[-1] is not None:
            lines.append(f'- Final train minus validation IoU: {ti[-1]-vi[-1]:.4f}. Interpret only if aggregation methods are comparable.')
        else:
            lines.append('- Paired training and validation IoU unavailable.')
        lines += ['', '## Off-nadir robustness', '']
        valid = [(float(a),v['iou']) for a,v in angles if v.get('iou') is not None]
        if valid:
            hi=max(valid,key=lambda x:x[1]); lo=min(valid,key=lambda x:x[1]); scores=[v for _,v in valid]
            lines += [f'- Mean angle IoU (unweighted): {mean(scores):.4f}', f'- Population standard deviation: {pstdev(scores):.4f}', f'- Best angle: {hi[0]:g}° (IoU {hi[1]:.4f})', f'- Worst angle: {lo[0]:g}° (IoU {lo[1]:.4f})', f'- Best-to-worst IoU drop: {hi[1]-lo[1]:.4f}']
            if len(valid)>1:
                lines.append(f'- Signed lowest-to-highest angle IoU drop ({valid[0][0]:g}° to {valid[-1][0]:g}°): {valid[0][1]-valid[-1][1]:.4f}')
        else:
            lines.append('Angle-wise test results unavailable.')
        lines += ['', '## Graphs', '']
        for name in ('training_summary.png','loss_curve.png','iou_curve.png','dice_curve.png','angle_iou.png'):
            rel = Path('graphs') / 'individual' / r['folder'] / name
            if (root / rel).is_file():
                lines.append(f'![{name}](../{rel.as_posix()})')
        lines += ['', '## Interpretation limits', '', 'These are foreground pixel segmentation metrics, not an image classification report. Small test sets and potentially different metric aggregation conventions limit conclusions. Best validation epoch is not independent test performance.']
        path=output / (r['folder']+'_report.md')
        path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
        print('Saved:',path)

if __name__ == '__main__':
    source=HERE/'collected_results.json'
    if not source.is_file():
        raise SystemExit('Run collect_results.py first.')
    generate(json.loads(source.read_text(encoding='utf-8-sig')))
