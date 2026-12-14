"""
Convert the original CCD (Car Crash Dataset) videos into the frame folders RARE expects.

The official CCD release (Bao et al., ACM MM 2020) has these parts (see the dataset's GitHub page):
    videos/Crash-1500/000001.mp4 ... 001500.mp4     1,500 crash videos      -> "positive"
    videos/Normal/000001.mp4 ... 003000.mp4         3,000 normal videos     -> "negative"
    videos/Crash-1500.txt                           per-video labels (accident frame, weather, ...)
    vgg16_features/train.txt, test.txt              the official train / test split (one line per video)
Each video is 5 seconds, 50 frames at 10 fps. RARE reads JPEG frames:

    <dst>/frames/{training,testing}/{positive,negative}/<video id>/000001.jpg ... 000050.jpg
    <dst>/Crash-1500.txt                            (copied from the download; the loader reads the accident time from it)

<video id> is the video file name without its extension (000001.mp4 -> 000001). The train/test split is read from
train.txt and test.txt, so it is the official one. The large vgg16_features/*.npz files are NOT needed.

Usage (from the repository root; needs `pip install opencv-python`):
    python taa/_taa_tools/CCD_videos_to_frames.py --src /content/CCD_raw --dst /content/CCD
    # try a handful first:  add --limit 5
--src is a folder that contains videos/ and vgg16_features/ (it is searched, so extra parent folders are fine).
Re-running skips videos that are already converted, so it is safe to stop and restart.
"""
import argparse
import os
import shutil
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

VIDEO_EXTS = ('.mp4', '.avi', '.mov', '.mkv', '.m4v', '.mpg', '.mpeg')


def find_file(src, name):
    """First file called `name` (case-insensitive) under src, or None."""
    hits = []
    for dirpath, _, files in os.walk(src):
        for f in files:
            if f.lower() == name.lower():
                hits.append(os.path.join(dirpath, f))
    return sorted(hits, key=len)[0] if hits else None


def read_split(txt_path):
    """[(category, video_id)] from a train.txt / test.txt line such as 'positive/000001.npz 1'."""
    items = []
    with open(txt_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            rel = parts[0].replace('\\', '/')
            folder = rel.split('/')[0].lower() if '/' in rel else ''
            stem = os.path.splitext(os.path.basename(rel))[0]
            if folder.startswith('pos'):
                cat = 'positive'
            elif folder.startswith('neg'):
                cat = 'negative'
            elif len(parts) > 1 and parts[1] in ('0', '1'):  # no folder in the path: fall back to the label
                cat = 'positive' if parts[1] == '1' else 'negative'
            else:
                raise SystemExit(f'Cannot tell positive/negative from this line of {txt_path}:\n  {line.strip()}')
            items.append((cat, stem))
    return items


def convert_one(args):
    """Extract one video. Returns (video_path, status, n_frames, size)."""
    import cv2
    video_path, out_dir, n_frames, quality = args
    if os.path.isdir(out_dir) and len([f for f in os.listdir(out_dir) if f.endswith('.jpg')]) == n_frames:
        return video_path, 'skipped (already done)', n_frames, None
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return video_path, 'ERROR: cannot open video', 0, None
    os.makedirs(out_dir, exist_ok=True)
    count, size = 0, None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        count += 1
        if count > n_frames:
            break
        size = (frame.shape[1], frame.shape[0])
        cv2.imwrite(os.path.join(out_dir, f'{count:06d}.jpg'), frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    written = min(count, n_frames)
    if written < n_frames:
        return video_path, f'WARNING: only {written} frames (RARE needs {n_frames})', written, size
    if total and total > n_frames + 0.5:
        return video_path, f'ok (kept first {n_frames} of {int(total)} frames)', written, size
    return video_path, 'ok', written, size


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', required=True, help='folder containing videos/ and vgg16_features/ (searched recursively)')
    ap.add_argument('--dst', default='./taa/data/CCD', help='dataset root; frames go to <dst>/frames/...')
    ap.add_argument('--n_frames', type=int, default=50)
    ap.add_argument('--quality', type=int, default=95, help='JPEG quality')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument('--limit', type=int, default=0, help='convert only the first N videos of each split/class')
    args = ap.parse_args()

    try:
        import cv2  # noqa: F401
    except ImportError:
        sys.exit('OpenCV is missing. Install it with:  pip install opencv-python')

    train_txt, test_txt = find_file(args.src, 'train.txt'), find_file(args.src, 'test.txt')
    if not train_txt or not test_txt:
        sys.exit(f'Could not find train.txt and test.txt under {args.src}. They are in the CCD download, in the '
                 f'vgg16_features folder; they define the official train/test split.')
    labels_txt = find_file(args.src, 'Crash-1500.txt')
    if not labels_txt:
        sys.exit(f'Could not find Crash-1500.txt under {args.src}. It is in the CCD download (videos/Crash-1500.txt); '
                 f'RARE needs it for the accident times of the positive videos.')

    # Map every video id to its file: Crash-1500/ holds the positives, Normal/ the negatives.
    files = {'positive': {}, 'negative': {}}
    for dirpath, _, fs in os.walk(args.src):
        parts = [p.lower() for p in os.path.relpath(dirpath, args.src).split(os.sep)]
        for f in fs:
            if not f.lower().endswith(VIDEO_EXTS):
                continue
            vid = os.path.splitext(f)[0]
            if any('crash' in p for p in parts):
                files['positive'][vid] = os.path.join(dirpath, f)
            elif any('normal' in p or p.startswith('neg') for p in parts):
                files['negative'][vid] = os.path.join(dirpath, f)
    print(f'Found {len(files["positive"])} crash (positive) and {len(files["negative"])} normal (negative) videos '
          f'under {args.src}')
    if not files['positive'] or not files['negative']:
        sys.exit('Expected videos/Crash-1500/*.mp4 and videos/Normal/*.mp4. Check the folder names (the full dataset has '
                 '1,500 crash and 3,000 normal videos).')

    groups, missing = defaultdict(list), []
    for split, txt in (('training', train_txt), ('testing', test_txt)):
        for cat, vid in read_split(txt):
            path = files[cat].get(vid)
            if path:
                groups[(split, cat)].append((vid, path))
            else:
                missing.append((split, cat, vid))
    print('\nOfficial split (from train.txt / test.txt):')
    for key in sorted(groups):
        print(f'  {key[0]:<9}{key[1]:<10}{len(groups[key]):>5} videos')
    if missing:
        print(f'\nWARNING: {len(missing)} videos listed in train.txt/test.txt have no video file, e.g. {missing[:5]}')

    jobs = []
    for (split, cat), vs in sorted(groups.items()):
        for vid, path in (vs[:args.limit] if args.limit else vs):
            jobs.append((path, os.path.join(args.dst, 'frames', split, cat, vid), args.n_frames, args.quality))

    print(f'\nConverting {len(jobs)} videos with {args.workers} worker(s) ...')
    results, done = [], 0
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for fut in as_completed([ex.submit(convert_one, j) for j in jobs]):
                results.append(fut.result())
                done += 1
                if done % 100 == 0 or done == len(jobs):
                    print(f'  {done}/{len(jobs)}', flush=True)
    else:
        for j in jobs:
            results.append(convert_one(j))
            done += 1
            if done % 100 == 0 or done == len(jobs):
                print(f'  {done}/{len(jobs)}', flush=True)

    bad = [r for r in results if r[1].startswith(('ERROR', 'WARNING'))]
    sizes = Counter(r[3] for r in results if r[3])
    print(f'\nDone. {len(results) - len(bad)} ok, {len(bad)} with problems.')
    print(f'Frame sizes (width, height): {dict(sizes)}')
    for r in bad[:20]:
        print('  ', os.path.basename(r[0]), '->', r[1])

    # RARE reads the accident time of each positive video from <dst>/Crash-1500.txt
    os.makedirs(args.dst, exist_ok=True)
    shutil.copy2(labels_txt, os.path.join(args.dst, 'Crash-1500.txt'))
    with open(labels_txt, 'r') as f:
        ids = {line.split(',')[0].strip() for line in f if line.strip()}
    pos_ids = {os.path.basename(j[1]) for j in jobs if os.sep + 'positive' + os.sep in j[1].replace('/', os.sep)}
    print(f'\nCrash-1500.txt copied to {os.path.join(args.dst, "Crash-1500.txt")}; '
          f'{len(pos_ids & ids)}/{len(pos_ids)} converted positive videos have an entry in it.')
    if pos_ids - ids:
        print(f'  No entry for (first 10): {sorted(pos_ids - ids)[:10]} - send me the first 3 lines of Crash-1500.txt.')
    print(f'\nNext: set  dataset: root_path: {args.dst}  in taa/configs/taa_CCD_yolov10.yaml and train with')
    print('      python main_taa.py taa/configs/taa_CCD_yolov10.yaml')


if __name__ == '__main__':
    main()
