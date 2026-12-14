"""Run the complete simulation and reporting pipeline.

By default, existing MATLAB datasets and trained CNN checkpoints are reused,
while every evaluation/plotting step is run again. Use ``--regenerate-data``
and ``--retrain`` for a fresh end-to-end run.
"""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = ROOT / 'Python'
MATLAB_DIR = ROOT / 'MATLAB'
RESULTS_DIR = ROOT / 'results'
DATASET_DIR = MATLAB_DIR / 'dataset'
ROC_DATA_DIR = MATLAB_DIR / 'roc_conditions'
MODEL_PATHS = (PYTHON_DIR / 'model.mdl', PYTHON_DIR / 'model_small.mdl')


def run_step(title, command):
    print(f'\n== {title} ==', flush=True)
    print(' '.join(str(part) for part in command), flush=True)
    start = time.perf_counter()
    completed = subprocess.run(command, cwd=ROOT, check=False)
    elapsed = time.perf_counter() - start
    if completed.returncode:
        raise RuntimeError(f'{title} failed with exit code {completed.returncode}')
    print(f'Completed in {elapsed:.1f} s', flush=True)


def matlab_command(script_name):
    executable = shutil.which('matlab')
    if executable is None:
        raise RuntimeError('MATLAB is required but the "matlab" command was not found.')
    matlab_path = str(MATLAB_DIR).replace("'", "''")
    return [executable, '-batch', f"cd('{matlab_path}'); {script_name}"]


def dataset_exists():
    return (
        any((DATASET_DIR / 'signal0').glob('*.mat'))
        and any((DATASET_DIR / 'signal1').glob('*.mat'))
    )


def roc_dataset_exists():
    for condition in ('awgn', 'rayleigh', 'noise_uncertainty'):
        if not any((ROC_DATA_DIR / condition / 'signal0').glob('*.mat')):
            return False
        if not any((ROC_DATA_DIR / condition / 'signal1').glob('*.mat')):
            return False
    return True


def parse_args():
    parser = argparse.ArgumentParser(
        description='Run spectrum sensing experiments and generate report figures/tables.')
    parser.add_argument(
        '--regenerate-data',
        action='store_true',
        help='Regenerate both the main MATLAB dataset and ROC condition datasets.')
    parser.add_argument(
        '--regenerate-roc-data',
        action='store_true',
        help='Regenerate the AWGN/Rayleigh/noise-uncertainty ROC evaluation datasets only.')
    parser.add_argument(
        '--retrain',
        action='store_true',
        help='Train ConNet and SmallConNet again even if checkpoint files already exist.')
    parser.add_argument(
        '--quick',
        action='store_true',
        help='Skip the slow 5-fold feature-combination experiment.')
    return parser.parse_args()


def main():
    args = parse_args()
    RESULTS_DIR.mkdir(exist_ok=True)
    python = sys.executable

    if args.regenerate_data or not dataset_exists():
        run_step('Generate main MATLAB dataset', matlab_command('features'))
    else:
        print(f'Using existing main dataset: {DATASET_DIR}', flush=True)

    if args.retrain or not all(path.exists() for path in MODEL_PATHS):
        run_step('Train ConNet', [python, str(PYTHON_DIR / 'Train_CovNet.py')])
        run_step('Train SmallConNet', [python, str(PYTHON_DIR / 'Train_SmallConNet.py')])
    else:
        print(f'Using existing model checkpoints: {MODEL_PATHS[0].name}, {MODEL_PATHS[1].name}',
              flush=True)

    run_step('Run main experiments', [python, str(PYTHON_DIR / 'experiment.py')])
    run_step('Generate main plots and benchmark table', [python, str(PYTHON_DIR / 'plot_results.py')])
    run_step('Generate QPSK vs 8PSK plots', [python, str(PYTHON_DIR / 'plot_fig7.py')])

    if args.quick:
        print('\nSkipping feature-combination comparison (--quick).', flush=True)
    else:
        run_step('Generate feature-combination comparison plots',
                 [python, str(PYTHON_DIR / 'plot_feature_comparison.py')])

    if args.regenerate_data or args.regenerate_roc_data or not roc_dataset_exists():
        run_step('Generate ROC channel-condition datasets',
                 matlab_command('generate_roc_conditions'))
    else:
        print(f'Using existing ROC condition dataset: {ROC_DATA_DIR}', flush=True)

    run_step('Generate ROC channel-condition plots',
             [python, str(PYTHON_DIR / 'plot_roc_conditions.py')])

    print(f'\nAll requested experiments completed. Results are in: {RESULTS_DIR}', flush=True)


if __name__ == '__main__':
    try:
        main()
    except RuntimeError as error:
        print(f'\nERROR: {error}', file=sys.stderr)
        sys.exit(1)
