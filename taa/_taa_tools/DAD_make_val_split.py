"""Make (or check) the validation split of the DAD training clips.

The official DAD training folder (1,284 clips: 455 positive, 829 negative) is divided into
    train: 1,091 clips (387 positive)      val: 193 clips (68 positive)
with a fixed seed, keeping the class balance. Clip ids repeat across classes (positive 000001 and negative
000001 are different clips that may come from the same recording), so every clip is keyed by
(split, class, id) and clips that share an id always go to the same side.

Usage (from the repository root):
    python taa/_taa_tools/DAD_make_val_split.py                      # write taa/configs/DAD_val_split_seed0.json
    python taa/_taa_tools/DAD_make_val_split.py --check              # compare the saved list with the data folder
    python taa/_taa_tools/DAD_make_val_split.py --root ./taa/data/DAD --seed 0 --val-fraction 0.15 --out <file>
    python taa/_taa_tools/DAD_make_val_split.py --no-folder          # build from the known DAD id ranges, no data needed

The list is a JSON file. main_taa.py and evaluate_taa.py read it through dataset.val_split_file.
"""
import argparse
import json
import os
import sys

import numpy as np

DEFAULT_OUT = 'taa/configs/DAD_val_split_seed0.json'
SOURCE_SPLIT = 'training'


def list_training_clips(root):
    """[(class, id), ...] of every clip folder in <root>/frames/training/{positive,negative}."""
    clips = []
    for cls in ('positive', 'negative'):
        folder = os.path.join(root, 'frames', SOURCE_SPLIT, cls)
        for vid in sorted(os.listdir(folder)):
            if os.path.isdir(os.path.join(folder, vid)):
                clips.append((cls, vid))
    return clips


def known_dad_training_clips():
    """The DAD training clips by their known id ranges: positive 000001-000455, negative 000001-000829."""
    return [('positive', f'{i:06d}') for i in range(1, 456)] + [('negative', f'{i:06d}') for i in range(1, 830)]


def make_split(clips, seed=0, val_fraction=0.15):
    """Deterministic stratified split. Returns (train, val) as sorted lists of (class, id).

    Ids are handled as groups, so a positive and a negative clip with the same id stay together:
      1. shuffle the ids that have a positive clip, take round(val_fraction * n_positive) of them for validation
         (each brings its same-id negative clip along, if there is one);
      2. shuffle the ids that have only a negative clip and add them until validation holds
         round(val_fraction * n_clips) clips.
    numpy's RandomState is used because its stream is guaranteed not to change between versions.
    """
    clips = sorted(set(clips))
    pos_ids = sorted(v for c, v in clips if c == 'positive')
    neg_ids = sorted(v for c, v in clips if c == 'negative')
    neg_set, pos_set = set(neg_ids), set(pos_ids)
    n_val_total = int(round(val_fraction * len(clips)))
    n_val_pos = int(round(val_fraction * len(pos_ids)))

    rng = np.random.RandomState(seed)
    val_ids = set(pos_ids[i] for i in rng.permutation(len(pos_ids))[:n_val_pos])
    n_val = sum(1 for c, v in clips if v in val_ids)
    neg_only = [v for v in neg_ids if v not in pos_set]
    for i in rng.permutation(len(neg_only)):
        if n_val >= n_val_total:
            break
        val_ids.add(neg_only[i])
        n_val += 1

    val = sorted((c, v) for c, v in clips if v in val_ids)
    train = sorted((c, v) for c, v in clips if v not in val_ids)
    return train, val


def describe(train, val):
    count = lambda part, cls: sum(1 for c, _ in part if c == cls)
    shared = sorted(set(v for _, v in train) & set(v for _, v in val))
    return {
        'train': len(train), 'train_positive': count(train, 'positive'), 'train_negative': count(train, 'negative'),
        'val': len(val), 'val_positive': count(val, 'positive'), 'val_negative': count(val, 'negative'),
        'ids_on_both_sides': len(shared),
    }


def build_payload(clips, seed, val_fraction):
    train, val = make_split(clips, seed, val_fraction)
    return {
        'dataset': 'DAD', 'source_split': SOURCE_SPLIT, 'seed': seed, 'val_fraction': val_fraction,
        'key': ['split', 'class', 'id'], 'counts': describe(train, val),
        'train': [[SOURCE_SPLIT, c, v] for c, v in train],
        'val': [[SOURCE_SPLIT, c, v] for c, v in val],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default='./taa/data/DAD')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--val-fraction', type=float, default=0.15)
    ap.add_argument('--out', default=DEFAULT_OUT)
    ap.add_argument('--check', action='store_true', help='do not write; compare the saved list with the data folder')
    ap.add_argument('--no-folder', action='store_true', help='use the known DAD id ranges instead of listing --root')
    args = ap.parse_args()

    clips = known_dad_training_clips() if args.no_folder else list_training_clips(args.root)
    payload = build_payload(clips, args.seed, args.val_fraction)
    print('clips found:', len(clips), '| split counts:', payload['counts'])

    if args.check:
        with open(args.out, 'r', encoding='utf-8') as f:
            saved = json.load(f)
        listed = set(tuple(k) for k in saved['train'] + saved['val'])
        folder = set((SOURCE_SPLIT, c, v) for c, v in clips)
        problems = []
        if listed != folder:
            problems.append(f'{len(folder - listed)} clips are in the folder but not in the list, '
                            f'{len(listed - folder)} are in the list but not in the folder')
        if set(tuple(k) for k in saved['train']) & set(tuple(k) for k in saved['val']):
            problems.append('a clip is on both sides')
        if set(k[2] for k in saved['train']) & set(k[2] for k in saved['val']):
            problems.append('an id is on both sides')
        if saved['train'] != payload['train'] or saved['val'] != payload['val']:
            problems.append('the saved list differs from the list this seed and fraction give for this folder')
        print('saved list counts:', saved['counts'])
        if problems:
            print('CHECK FAILED:', '; '.join(problems))
            sys.exit(1)
        print('CHECK OK: the saved list matches the data folder, and no id is on both sides.')
        return

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:   # one top-level key per line keeps the file short
        f.write('{\n' + ',\n'.join(f'{json.dumps(k)}: {json.dumps(v)}' for k, v in payload.items()) + '\n}\n')
    print('written:', args.out)


if __name__ == '__main__':
    main()
