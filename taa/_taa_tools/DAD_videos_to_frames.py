"""
Convert the original DAD videos into the frame folders RARE expects.

The official DAD release is video clips (100 frames each, 20 fps, 1280x720). RARE reads JPEG frames:

    <dst>/frames/{training,testing}/{positive,negative}/<video_id>/000001.jpg ... 000100.jpg
    <dst>/annotation/<video_id>.txt          (copy/extract the annotation files here yourself)

<video_id> is the video file name without its extension (000001.mp4 -> folder 000001), so it matches the annotation
file names. Frames are written at the video's native resolution (do NOT downscale: annotation boxes are in the
original 1280x720 pixel space; RARE resizes to 640x640 itself).

The split (training/testing) and class (positive/negative) are read from the folder names above each video, e.g.
  videos/training/positive/000001.mp4     videos/testing/negative/000500.mp4
Any path that contains "train"/"test" and "pos"/"neg" (case-insensitive) works. Videos whose path doesn't say which
split or class they belong to are skipped and listed, so nothing is silently misfiled.

Usage (from the repository root; needs `pip install opencv-python`):
    python taa/_taa_tools/DAD_videos_to_frames.py --src D:/DAD/videos --dst ./taa/data/DAD \
        --annotation_dir ./taa/data/DAD/annotation
    # try a handful first:  add --limit 5
Re-running skips videos that are already converted, so it is safe to stop and restart.

Expected totals for the full dataset: training 455 positive + 829 negative, testing 165 positive + 301 negative.
"""
import argparse
import os
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

VIDEO_EXTS = ('.mp4', '.avi', '.mov', '.mkv', '.m4v', '.mpg', '.mpeg')
EXPECTED = {('training', 'positive'): 455, ('training', 'negative'): 829,
            ('testing', 'positive'): 165, ('testing', 'negative'): 301}


def classify(path, src):
    """(split, category) from the folder names between src and the file; None where unknown."""
    parts = [p.lower() for p in os.path.relpath(os.path.dirname(path), src).split(os.sep)]
    split = category = None
    for p in parts:
        if re.search(r'train', p):
            split = 'training'
        elif re.search(r'test', p):
            split = 'testing'
        if re.search(r'pos', p):
            category = 'positive'
        elif re.search(r'neg', p):
            category = 'negative'
    return split, category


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
    ap.add_argument('--src', required=True, help='folder containing the DAD videos (searched recursively)')
    ap.add_argument('--dst', default='./taa/data/DAD', help='dataset root; frames go to <dst>/frames/...')
    ap.add_argument('--annotation_dir', default=None,
                    help='optional: folder with <video_id>.txt files, used to check that names match')
    ap.add_argument('--n_frames', type=int, default=100)
    ap.add_argument('--quality', type=int, default=95, help='JPEG quality')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument('--limit', type=int, default=0, help='convert only the first N videos of each split/class')
    args = ap.parse_args()

    try:
        import cv2  # noqa: F401
    except ImportError:
        sys.exit('OpenCV is missing. Install it with:  pip install opencv-python')

    videos = []
    for dirpath, _, files in os.walk(args.src):
        for f in files:
            if f.lower().endswith(VIDEO_EXTS):
                videos.append(os.path.join(dirpath, f))
    videos.sort()
    if not videos:
        sys.exit(f'No video files ({", ".join(VIDEO_EXTS)}) found under {args.src}')

    groups, unknown = defaultdict(list), []
    for v in videos:
        split, cat = classify(v, args.src)
        (groups[(split, cat)] if split and cat else unknown).append(v)

    print(f'Found {len(videos)} videos under {args.src}')
    for key in sorted(groups):
        print(f'  {key[0]:<9}{key[1]:<10}{len(groups[key]):>5}   (full dataset: {EXPECTED.get(key, "?")})')
    if unknown:
        print(f'\n{len(unknown)} videos skipped because their folder names do not say training/testing and '
              f'positive/negative, e.g.:')
        for u in unknown[:5]:
            print('   ', u)
        print('Put them in folders like training/positive/ or rename the folders, then re-run.')
    if not groups:
        sys.exit(1)

    # Same file name in two places would silently overwrite or mix up annotations: warn about it.
    for cat in ('positive', 'negative'):
        stems = Counter(os.path.splitext(os.path.basename(v))[0]
                        for k, vs in groups.items() if k[1] == cat for v in vs)
        dup = [s for s, c in stems.items() if c > 1]
        if dup and cat == 'positive':
            print(f'\nWARNING: {len(dup)} positive video names appear in more than one split (e.g. {dup[:3]}). '
                  f'RARE looks up annotation/<video_id>.txt by that name only, so those would share one annotation '
                  f'file. Tell me and we will handle the numbering.')

    jobs = []
    for (split, cat), vs in sorted(groups.items()):
        for v in (vs[:args.limit] if args.limit else vs):
            vid = os.path.splitext(os.path.basename(v))[0]
            out = os.path.join(args.dst, 'frames', split, cat, vid)
            jobs.append((v, out, args.n_frames, args.quality))

    print(f'\nConverting {len(jobs)} videos with {args.workers} worker(s) ...')
    results, done = [], 0
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for fut in as_completed([ex.submit(convert_one, j) for j in jobs]):
                results.append(fut.result())
                done += 1
                if done % 50 == 0 or done == len(jobs):
                    print(f'  {done}/{len(jobs)}', flush=True)
    else:
        for j in jobs:
            results.append(convert_one(j))
            done += 1
            if done % 50 == 0 or done == len(jobs):
                print(f'  {done}/{len(jobs)}', flush=True)

    bad = [r for r in results if r[1].startswith(('ERROR', 'WARNING'))]
    sizes = Counter(r[3] for r in results if r[3])
    print(f'\nDone. {len(results) - len(bad)} ok, {len(bad)} with problems.')
    print(f'Frame sizes (width, height): {dict(sizes)}')
    for r in bad[:20]:
        print('  ', os.path.basename(r[0]), '->', r[1])

    if args.annotation_dir:
        pos_ids = {j[1].replace('\\', '/').split('/')[-1] for j in jobs if f'/{"positive"}/' in j[1].replace('\\', '/')}
        have = {os.path.splitext(f)[0] for f in os.listdir(args.annotation_dir) if f.endswith('.txt')}
        missing = sorted(pos_ids - have)
        print(f'\nAnnotations: {len(pos_ids & have)}/{len(pos_ids)} converted positive videos have an annotation file '
              f'in {args.annotation_dir}.')
        if missing:
            print(f'  No annotation for (first 10): {missing[:10]} - check the file names match the video names.')
    print('\nNext: python taa/_taa_tools/DAD_frame_check.py  (confirms every folder has exactly 100 frames)')


if __name__ == '__main__':
    main()
