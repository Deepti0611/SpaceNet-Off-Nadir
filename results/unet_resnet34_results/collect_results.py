"""Collect U-Net experiment JSONs without loading models or checkpoints."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = [
    ('', 'Baseline'), ('_linear_probe', 'Linear probing'),
    ('_partial', 'Partial fine-tuning'), ('_geometric', 'Geometric augmentation'),
    ('_perspective', 'Perspective augmentation'), ('_shadow', 'Shadow augmentation'),
    ('_cbam_bce_dice', 'CBAM + BCE + Dice'), ('_focal_dice', 'Focal + Dice'),
    ('_cbam_focal_dice', 'CBAM + Focal + Dice'),
]
METRICS = ('iou', 'dice', 'precision', 'recall', 'f1')

def read_json(path):
    with path.open(encoding='utf-8-sig') as f:
        return json.load(f)

def normalize(data):
    data = {str(k).lower(): v for k, v in data.items()}
    return {k: data.get(k) for k in METRICS}

def collect_results(models_dir=None):
    models_dir = Path(models_dir) if models_dir is not None else ROOT / 'models'
    records = []
    for number, (suffix, label) in enumerate(EXPERIMENTS, 1):
        stem = 'unet_resnet34' + suffix
        folder = models_dir / stem
        candidates = [folder / (stem + ending) for ending in ('_results.json', '_test_results.json')]
        found = [p for p in candidates if p.is_file()]
        if len(found) > 1:
            print(f'WARNING: {stem}: multiple result files; using {found[0].name}')
        rp = found[0] if found else None
        hp = folder / (stem + '_history.json')
        result = read_json(rp) if rp else {}
        history = read_json(hp) if hp.is_file() else {}
        angles = {}
        for angle, values in result.get('per_angle', {}).items():
            angles[str(angle)] = {'samples': values.get('samples'), **normalize(values)}
        val = history.get('validation_iou', [])
        valid = [(i+1, v) for i, v in enumerate(val) if isinstance(v, (int, float))]
        best = max(valid, key=lambda x: x[1]) if valid else (None, None)
        record = dict(experiment_id=number, experiment=label, folder=stem,
                      test_samples=result.get('test_samples'), overall=normalize(result.get('overall', {})),
                      per_angle=angles, history=history, best_validation_epoch=best[0],
                      best_validation_iou=best[1], results_file=str(rp) if rp else None,
                      history_file=str(hp) if hp.is_file() else None)
        records.append(record)
        print(f'{number}. {label}: results={"OK" if rp else "MISSING"}, history={"OK" if hp.is_file() else "MISSING"}')
    return records

if __name__ == '__main__':
    records = collect_results()
    output = Path(__file__).resolve().parent / 'collected_results.json'
    output.write_text(json.dumps(records, indent=4, allow_nan=False), encoding='utf-8')
    print(f'Collected results saved to: {output}')
