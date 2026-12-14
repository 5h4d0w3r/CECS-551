"""
Which pixel space are the DAD annotation boxes in - each video's own frame size, or a fixed 1280x720?

Not every DAD clip has the same resolution (some are 960x720, 1280x540, ...). The attention loss needs annotation
boxes and frames in the same space, so for those clips it matters whether the boxes were drawn on the clip's own
pixels or on a fixed 1280x720 canvas. This script compares, for every positive video, the largest x / y coordinate
that appears in its annotation file with the size of its frames. No model is needed; it only reads image headers
and text files, so it runs in seconds.

Usage (from the repository root):
    python taa/_taa_tools/DAD_check_annotation_extent.py --root_path ./taa/data/DAD
"""
import argparse
import os
from collections import Counter, defaultdict

from PIL import Image


def box_extent(path):
    """(max x2, max y2, min x1, min y1, n_boxes) over all boxes in an annotation file."""
    mx = my = 0.0
    mnx = mny = float('inf')
    n = 0
    with open(path, 'r') as f:
        for line in f:
            p = line.strip().split()
            if len(p) < 8:
                continue
            x1, y1, x2, y2 = [float(v) for v in p[3:7]]
            mx, my = max(mx, x2), max(my, y2)
            mnx, mny = min(mnx, x1), min(mny, y1)
            n += 1
    return mx, my, mnx, mny, n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root_path', default='./taa/data/DAD')
    ap.add_argument('--ref', type=int, nargs=2, default=[1280, 720], metavar=('W', 'H'), help='the fixed canvas to test')
    ap.add_argument('--tol', type=float, default=2.0, help='pixels of slack when testing "fits"')
    args = ap.parse_args()
    RW, RH = args.ref

    rows = []  # (split, video, (W, H), max_x, max_y)
    for split in ('training', 'testing'):
        pos_dir = os.path.join(args.root_path, 'frames', split, 'positive')
        if not os.path.isdir(pos_dir):
            continue
        for v in sorted(os.listdir(pos_dir)):
            a = os.path.join(args.root_path, 'annotation', f'{v}.txt')
            j = os.path.join(pos_dir, v, '000001.jpg')
            if not (os.path.exists(a) and os.path.exists(j)):
                continue
            mx, my, _, _, n = box_extent(a)
            if n:
                rows.append((split, v, Image.open(j).size, mx, my))
    if not rows:
        raise SystemExit('No positive videos with both frames and an annotation file were found.')

    print(f'{len(rows)} positive videos checked.\n')

    def verdict(size, mx, my):
        W, H = size
        own = mx <= W + args.tol and my <= H + args.tol
        ref = mx <= RW + args.tol and my <= RH + args.tol
        return own, ref

    by_size = defaultdict(list)
    for r in rows:
        by_size[r[2]].append(r)

    print(f'{"frame size":<14}{"videos":>7}  {"boxes fit own size":>19}  {"exceed own size but fit " + str(RW) + "x" + str(RH):>34}'
          f'  {"exceed both":>12}')
    for size, rs in sorted(by_size.items(), key=lambda kv: -len(kv[1])):
        c = Counter()
        for _, _, s, mx, my in rs:
            own, ref = verdict(s, mx, my)
            c['own' if own else ('ref' if ref else 'neither')] += 1
        print(f'{str(size):<14}{len(rs):>7}  {c["own"]:>19}  {c["ref"]:>34}  {c["neither"]:>12}')

    odd = [r for r in rows if r[2] != (RW, RH)]
    print(f'\n{len(odd)} videos are not {RW}x{RH}.')
    if odd:
        exceed = [r for r in odd if not verdict(r[2], r[3], r[4])[0]]
        print(f'Of those, {len(exceed)} have annotation boxes that reach OUTSIDE their own frame size')
        print('  => those boxes cannot be in the clip\'s own pixels.')
        for r in exceed[:8]:
            print(f'     {r[0]}/{r[1]}: frame {r[2]}, largest box corner ({r[3]:.0f}, {r[4]:.0f})')
        print('\nReading the table:')
        print(f'  * Odd-size clips mostly "exceed own size but fit {RW}x{RH}"  -> boxes live on a fixed {RW}x{RH} canvas;')
        print(f'    use annotation_src_size: [{RW}, {RH}] for everything.')
        print('  * Odd-size clips all "fit own size" (and several use most of their width) -> boxes are in each clip\'s')
        print('    own pixels; a fixed [1280, 720] would be wrong for those clips, so use  annotation_src_size: auto  (each clip is')
        print('    scaled by its own frame size).')
        print('  * A mix, or boxes that fit neither -> send me this output before changing anything.')


if __name__ == '__main__':
    main()
