"""Run pixel-level classification reports for the nine U-Net experiments."""
import os
import sys
import argparse
import importlib
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from ml_pipeline.pytorch_dataset import SpaceNetDataset

BASE = 'unet_resnet34'
SUFFIXES = ['', '_linear_probe', '_partial', '_geometric', '_perspective', '_shadow', '_cbam_bce_dice', '_focal_dice', '_cbam_focal_dice']
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def checkpoint(name):
    folder = ROOT / 'models' / name
    filename = name + '_best.pth'
    paths = [folder/'checkpoints'/filename, folder/filename, ROOT/'checkpoints'/filename, ROOT/filename]
    found = [p for p in paths if p.is_file()]
    if len(found) != 1:
        raise RuntimeError(f'Expected one checkpoint for {name}; found {found}. Checked {paths}')
    return found[0]


def save_report(folder, stem, counts, name):
    # Four weighted observations exactly represent the full pixel confusion matrix.
    tn, fp, fn, tp = map(int, counts)
    y_true, y_pred = [0, 0, 1, 1], [0, 1, 0, 1]
    kwargs = dict(labels=[0, 1], target_names=['Background', 'Building'], sample_weight=[tn, fp, fn, tp], zero_division=0)
    report = classification_report(y_true, y_pred, digits=4, **kwargs)
    (folder / (stem + '.txt')).write_text(name + '\n' + stem + '\n\n' + report, encoding='utf-8')
    return report


def evaluate(name, dataset):
    path = checkpoint(name)
    module = f'models.{name}.unet_resnet34_cbam_model' if '_cbam_' in name else f'models.{BASE}.unet_resnet34_model'
    model = importlib.import_module(module).get_model().to(DEVICE)
    model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True), strict=True)
    model.eval()
    overall = np.zeros(4, dtype=np.int64)
    angles = defaultdict(lambda: np.zeros(4, dtype=np.int64))
    with torch.inference_mode():
        for idx, (images, masks) in enumerate(DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)):
            images = F.interpolate(images[:, :3].to(DEVICE), size=(512,512), mode='bilinear', align_corners=False)
            targets = F.interpolate(masks.to(DEVICE), size=(512,512), mode='nearest') >= .5
            pred = torch.sigmoid(model(images)) >= .5
            if pred.shape != targets.shape:
                raise ValueError(f'Shape mismatch: {pred.shape} vs {targets.shape}')
            counts = torch.bincount((2*targets.long()+pred.long()).flatten(), minlength=4).cpu().numpy()
            overall += counts
            angle = float(dataset.metadata.iloc[idx]['angle'])
            angles[angle] += counts
    folder = HERE/'classification_reports'/name
    folder.mkdir(parents=True, exist_ok=True)
    print(save_report(folder, 'overall_classification_report', overall, name))
    for angle, counts in sorted(angles.items()):
        save_report(folder, f'angle_{angle:g}_classification_report', counts, name)
    print('Saved:', folder)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', choices=[BASE+s for s in SUFFIXES])
    args = parser.parse_args()
    dataset = SpaceNetDataset(str(ROOT/'dataset'/'metadata.csv'), 'test')
    if not len(dataset):
        raise RuntimeError('Empty test split')
    print('Device:', DEVICE, '| Test images:', len(dataset))
    failed = []
    for name in ([args.experiment] if args.experiment else [BASE+s for s in SUFFIXES]):
        print('\nEvaluating:', name)
        try:
            evaluate(name, dataset)
        except Exception as exc:
            failed.append(name)
            print(f'FAILED: {name}: {exc}', file=sys.stderr)
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    if failed:
        sys.exit('Failed experiments: ' + ', '.join(failed))
    print('All requested reports generated.')

if __name__ == '__main__':
    main()
