"""
Make a tiny copy of the DAD dataset for quick smoke tests (a few clips per split/class).

A full epoch has ~1,300 training clips; this lets you check that training, validation, checkpoints and the
annotation checks all run end to end in minutes instead of days, locally or on Colab, before the real run.

The copy uses the same layout RARE expects:
    <dst>/frames/{training,testing}/{positive,negative}/<video id>/000001.jpg ...
    <dst>/annotation/<video id>.txt        (only for the copied positive clips)
Clips are picked evenly spaced through each folder, so the sample is not just the first few.

Usage (from the repository root):
    python taa/_taa_tools/DAD_make_mini_subset.py --src ./taa/data/DAD --dst ./taa/data/DAD_mini --n_pos 4 --n_neg 4
Then point the config at it:  dataset: root_path: './taa/data/DAD_mini'
"""
import argparse
import os
import shutil
import sys

import numpy as np


def pick(names, n):
    if n >= len(names):
        return list(names)
    idx = np.unique(np.linspace(0, len(names) - 1, n).round().astype(int))
    return [names[i] for i in idx]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', default='./taa/data/DAD', help='full dataset root')
    ap.add_argument('--dst', default='./taa/data/DAD_mini', help='where to write the small copy')
    ap.add_argument('--n_pos', type=int, default=4, help='positive clips per split')
    ap.add_argument('--n_neg', type=int, default=4, help='negative clips per split')
    args = ap.parse_args()

    src, dst = os.path.abspath(args.src), os.path.abspath(args.dst)
    if src == dst or dst.startswith(src + os.sep):
        sys.exit('--dst must be a different folder outside --src.')
    if os.path.exists(dst) and os.listdir(dst):
        sys.exit(f'{dst} already exists and is not empty. Delete it or choose another --dst.')

    copied_pos = []
    for split in ('training', 'testing'):
        for cat, n in (('positive', args.n_pos), ('negative', args.n_neg)):
            d = os.path.join(src, 'frames', split, cat)
            if not os.path.isdir(d):
                sys.exit(f'Missing folder: {d}')
            vids = sorted(v for v in os.listdir(d) if os.path.isdir(os.path.join(d, v)))
            for v in pick(vids, n):
                shutil.copytree(os.path.join(d, v), os.path.join(dst, 'frames', split, cat, v))
                if cat == 'positive':
                    copied_pos.append(v)
            print(f'{split:<9}{cat:<10}{min(n, len(vids))} of {len(vids)} clips copied')

    os.makedirs(os.path.join(dst, 'annotation'), exist_ok=True)
    missing = []
    for v in copied_pos:
        a = os.path.join(src, 'annotation', f'{v}.txt')
        if os.path.exists(a):
            shutil.copy2(a, os.path.join(dst, 'annotation', f'{v}.txt'))
        else:
            missing.append(v)
    print(f'\nAnnotations copied for {len(copied_pos) - len(missing)} of {len(copied_pos)} positive clips.')
    if missing:
        print('No annotation file for:', missing, '(check the file names match the clip folder names)')
    print(f"\nDone: {dst}\nSet  dataset: root_path: '{args.dst}'  in taa/configs/taa_DAD_yolov10.yaml to use it.")


if __name__ == '__main__':
    main()
