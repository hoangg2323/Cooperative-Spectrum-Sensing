"""One-command cooperative sensing pipeline; legacy experiments are untouched."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / 'Python'

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--quick', action='store_true',
                        help='Small six-SNR pilot; use default for report-size data')
    parser.add_argument('--smoke', action='store_true',
                        help='Tiny one-SNR pipeline check')
    parser.add_argument('--regenerate-data', action='store_true')
    parser.add_argument('--retrain', action='store_true')
    parser.add_argument('--seeds', nargs='+', type=int,
                        help='Run 3-5 distinct SmallConNet training seeds on one fixed split')
    args = parser.parse_args()
    profile = 'smoke' if args.smoke else 'quick' if args.quick else 'full'
    if args.seeds is not None:
        command = [sys.executable, str(PYTHON/'cooperative_multiseed.py'),
                   '--profile', profile, '--seeds', *map(str, args.seeds)]
        if args.regenerate_data:
            command.append('--regenerate-data')
        if args.retrain or args.regenerate_data:
            command.append('--retrain')
        subprocess.run(command, cwd=ROOT, check=True)
        print(f'Multi-seed cooperative results: {ROOT / "results" / "cooperative" / profile}')
        return
    experiment = [sys.executable, str(PYTHON/'cooperative_experiment.py'),
                  '--profile', profile]
    if args.regenerate_data:
        experiment.append('--regenerate-data')
    # New data invalidates the old checkpoint, as in the multi-seed path.
    if args.retrain or args.regenerate_data:
        experiment.append('--retrain')
    subprocess.run(experiment, cwd=ROOT, check=True)
    subprocess.run([sys.executable, str(PYTHON/'plot_cooperative.py'),
                    '--profile', profile], cwd=ROOT, check=True)
    print(f'Cooperative results: {ROOT / "results" / "cooperative" / profile}')

if __name__ == '__main__':
    main()
