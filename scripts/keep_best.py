"""Keep the lowest sampled validation loss checkpoint before TF rotates it out."""

import argparse
import math
from pathlib import Path
import re
import shutil
import time


EPOCH = re.compile(r'Saved epoch (\d+)/(\d+) \| step (\d+) \| train [^ ]+ \| validation ([^ ]+) \|')


def update(root):
    lines = (root / 'training.log').read_text(encoding='utf-8', errors='replace')
    records = EPOCH.findall(lines.split('Starting VOCA ')[-1])
    if not records:
        return False
    epoch, total, _, _ = records[-1]
    folder = root / 'training' / 'checkpoints'
    selected = root / 'training' / 'best_validation'
    score_file = selected / 'score.txt'
    previous = float(score_file.read_text().split()[0]) if score_file.exists() else math.inf
    best_epoch, _, step, loss = min(records, key=lambda row: float(row[3]))
    if float(loss) < previous:
        prefix = 'gstep_{}.model'.format(step)
        parts = [folder / (prefix + suffix) for suffix in ('.meta', '.index', '.data-00000-of-00001')]
        if not all(p.is_file() for p in parts):
            raise FileNotFoundError('Checkpoint {} already rotated out'.format(prefix))
        selected.mkdir(exist_ok=True)
        for part in parts:
            shutil.copyfile(part, selected / part.name)
        (selected / 'checkpoint').write_text('model_checkpoint_path: "{}"\n'.format(prefix))
        score_file.write_text('{} epoch={} step={}\n'.format(loss, best_epoch, step))
        print('Saved candidate:', prefix, 'sampled validation loss', loss, flush=True)
    return epoch == total or 'Stopped after checkpoint' in lines.split('Starting VOCA ')[-1]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--watch', action='store_true', help='Check every 5 seconds during a run')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    while not update(root) and args.watch:
        time.sleep(5)
