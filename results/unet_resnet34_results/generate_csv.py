"""Generate U-Net comparison CSVs from collected_results.json (standard library only)."""
import csv
import json
from pathlib import Path
from statistics import mean, pstdev

HERE = Path(__file__).resolve().parent
METRICS = ['iou', 'dice', 'precision', 'recall', 'f1']
ID = ['experiment_id', 'experiment']
HISTORY = ['train_loss', 'validation_loss', 'train_iou', 'validation_iou', 'train_dice', 'validation_dice']

def write_csv(folder, name, fields, rows):
    path = folder / (name + '.csv')
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print('Saved:', path)

def generate(records, folder):
    folder.mkdir(parents=True, exist_ok=True)
    overall, angles, history, improvements, robustness = [], [], [], [], []
    baseline = next((r['overall'].get('iou') for r in records if r['experiment_id'] == 1), None)
    for r in records:
        ident = {k: r[k] for k in ID}
        metrics = {k: r['overall'].get(k) for k in METRICS}
        overall.append({**ident, 'test_samples': r.get('test_samples'), **metrics,
                        'best_validation_epoch': r.get('best_validation_epoch'),
                        'best_validation_iou': r.get('best_validation_iou')})
        score = metrics['iou']
        delta = score - baseline if score is not None and baseline is not None else None
        improvements.append({**ident, 'iou': score, 'baseline_iou': baseline,
                             'iou_change': delta, 'relative_improvement_pct': 100*delta/baseline if delta is not None and baseline != 0 else None})
        valid = []
        for angle, values in sorted(r.get('per_angle', {}).items(), key=lambda x: float(x[0])):
            a = float(angle)
            angles.append({**ident, 'angle_deg': a, 'samples': values.get('samples'), **{k: values.get(k) for k in METRICS}})
            if values.get('iou') is not None:
                valid.append((a, values['iou']))
        best = max(valid, key=lambda x:x[1]) if valid else (None,None)
        worst = min(valid, key=lambda x:x[1]) if valid else (None,None)
        scores = [v for _,v in valid]
        robustness.append({**ident, 'angle_count': len(valid), 'mean_angle_iou': mean(scores) if scores else None,
                           'std_angle_iou': pstdev(scores) if scores else None,
                           'best_angle_deg': best[0], 'best_angle_iou': best[1], 'worst_angle_deg': worst[0], 'worst_angle_iou': worst[1],
                           'best_to_worst_iou_drop': best[1]-worst[1] if scores else None,
                           'lowest_angle_deg': valid[0][0] if valid else None, 'highest_angle_deg': valid[-1][0] if valid else None,
                           'low_to_high_iou_drop': valid[0][1]-valid[-1][1] if len(valid)>1 else None})
        h = r.get('history', {})
        series = {k: h.get(k, []) for k in HISTORY}
        for i in range(max((len(v) for v in series.values()), default=0)):
            history.append({**ident, 'epoch': i+1, **{k: v[i] if i<len(v) else None for k,v in series.items()}})
    fields = ID + ['test_samples'] + METRICS + ['best_validation_epoch','best_validation_iou']
    write_csv(folder,'overall_comparison',fields,overall)
    write_csv(folder,'per_angle_comparison',ID+['angle_deg','samples']+METRICS,angles)
    write_csv(folder,'training_history',ID+['epoch']+HISTORY,history)
    ranked = sorted((r for r in overall if r['iou'] is not None),key=lambda r:r['iou'],reverse=True)
    write_csv(folder,'experiment_ranking',['rank']+fields,[{'rank':i+1,**r} for i,r in enumerate(ranked)])
    write_csv(folder,'baseline_improvement',ID+['iou','baseline_iou','iou_change','relative_improvement_pct'],improvements)
    write_csv(folder,'robustness_summary',ID+['angle_count','mean_angle_iou','std_angle_iou','best_angle_deg','best_angle_iou','worst_angle_deg','worst_angle_iou','best_to_worst_iou_drop','lowest_angle_deg','highest_angle_deg','low_to_high_iou_drop'],robustness)
    if baseline is None:
        print('NOTE: Baseline test IoU missing; improvement columns remain blank.')

if __name__ == '__main__':
    source = HERE / 'collected_results.json'
    if not source.is_file():
        raise SystemExit('Run collect_results.py first.')
    generate(json.loads(source.read_text(encoding='utf-8-sig')), HERE / 'csv')
