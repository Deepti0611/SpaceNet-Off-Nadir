"""Run the U-Net ResNet34 results analysis pipeline."""
from pathlib import Path
import subprocess
import sys
import time

SCRIPTS = (
    'collect_results.py',
    'generate_csv.py',
    'plot_training_curves.py',
    'plot_model_comparison.py',
    'plot_angle_comparison.py',
    'generate_model_reports.py',
)


def main():
    folder = Path(__file__).resolve().parent
    root = folder.parent.parent
    missing = [name for name in SCRIPTS if not (folder / name).is_file()]
    if missing:
        print('Missing scripts: ' + ', '.join(missing), file=sys.stderr)
        return 1
    start = time.perf_counter()
    for index, name in enumerate(SCRIPTS, 1):
        print(f'\n[{index}/{len(SCRIPTS)}] Running {name}', flush=True)
        step_start = time.perf_counter()
        result = subprocess.run([sys.executable, str(folder / name)], cwd=root)
        if result.returncode:
            print(f'FAILED: {name} (exit code {result.returncode}). '
                  f'Elapsed: {time.perf_counter()-start:.2f}s', file=sys.stderr)
            return 1
        print(f'Completed in {time.perf_counter()-step_start:.2f}s', flush=True)
    print(f'\nAnalysis complete in {time.perf_counter()-start:.2f}s')
    print(f'Output folder: {folder}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
