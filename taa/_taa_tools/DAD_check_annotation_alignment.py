"""
Check whether the DAD annotation boxes line up with the detector's boxes.

RARE resizes every frame to img_size (640x640) before the detector sees it, so the detector's boxes live in
640x640 space. The original DAD annotations are in the original video pixel space (1280x720). The attention loss
matches the two with IoU > iou_thresh, so they must be in the same space.

This script runs the real detector on frames from positive training videos and reports, for the accident-related
ground-truth boxes (is_related == 1), how many are matched by a detection at IoU > --iou when the boxes are
  (a) used as written in the annotation file ("raw"), and
  (b) rescaled from --src_size to --img_size ("scaled").
Whichever matches clearly more of them is the right setting for `dataset.annotation_src_size` in the YAML config
(null for raw, [1280, 720] for scaled). It also saves a few overlay images so you can see it with your own eyes:
  green = detector boxes, red = raw annotation boxes, blue = rescaled annotation boxes.

Usage (from the repository root):
    python taa/_taa_tools/DAD_check_annotation_alignment.py --root_path ./taa/data/DAD \
        --yolo jameslahm/yolov10x --n_videos 20
    # or with your own weights:  --yolo path/to/weights.pt   (use --classes all for the 11-class fine-tuned model)
"""
import argparse
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from ultralytics import YOLOv10  # noqa: E402
from ultralytics.utils.metrics import box_iou  # noqa: E402
from taa.dataset.transforms import VideoTransformVal  # noqa: E402


def load_annotations(path):
    """frame_idx -> list of (x1, y1, x2, y2, is_related), same parsing as taa/dataset/DAD.py."""
    out = {}
    with open(path, 'r') as f:
        for line in f:
            p = line.strip().split()
            if len(p) < 8:
                continue
            out.setdefault(int(p[0]), []).append([float(v) for v in p[3:7]] + [int(p[7])])
    return out


def best_ious(pred, gt):
    """For each GT box, the best IoU with any predicted box (0 if there are no predictions)."""
    if len(pred) == 0:
        return torch.zeros(len(gt))
    return box_iou(pred, gt).max(dim=0).values


def draw_overlay(img_rgb, pred, gt_raw, gt_scaled, path):
    import cv2
    img = cv2.cvtColor(np.ascontiguousarray(img_rgb), cv2.COLOR_RGB2BGR)

    def rects(boxes, color, thick):
        for b in boxes.tolist():
            x1, y1, x2, y2 = [int(round(v)) for v in b]
            cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)

    rects(pred, (0, 200, 0), 1)         # detector: green
    rects(gt_raw, (0, 0, 255), 2)       # raw annotations: red
    rects(gt_scaled, (255, 128, 0), 2)  # rescaled annotations: blue
    cv2.putText(img, 'green=detector red=raw GT blue=scaled GT', (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(path, img)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root_path', default='./taa/data/DAD')
    ap.add_argument('--split', default='training')
    ap.add_argument('--yolo', default='jameslahm/yolov10x',
                    help="Hugging Face id (downloads weights) or path to a .pt file")
    ap.add_argument('--n_videos', type=int, default=20, help='positive videos to sample (evenly spaced)')
    ap.add_argument('--frame_step', type=int, default=5, help='check every N-th frame that has related GT boxes')
    ap.add_argument('--src_size', type=int, nargs=2, default=[1280, 720], metavar=('W', 'H'),
                    help='pixel size (width height) the annotation boxes are in')
    ap.add_argument('--img_size', type=int, nargs=2, default=[640, 640], metavar=('H', 'W'),
                    help='size frames are resized to (height width), as in the YAML config')
    ap.add_argument('--conf', type=float, default=0.10, help='detector confidence threshold (RARE: 0.10)')
    ap.add_argument('--iou', type=float, default=0.5, help='match threshold (RARE: 0.5)')
    ap.add_argument('--classes', default='0,1,2,3,5,7',
                    help="COCO class ids to keep, comma separated, or 'all' (RARE default for pretrained COCO weights)")
    ap.add_argument('--out_dir', default='./annotation_alignment_check')
    ap.add_argument('--n_overlays', type=int, default=6)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    H, W = args.img_size
    sx, sy = W / args.src_size[0], H / args.src_size[1]
    scale = torch.tensor([sx, sy, sx, sy])
    keep_classes = None if args.classes == 'all' else {int(c) for c in args.classes.split(',')}

    pos_dir = os.path.join(args.root_path, 'frames', args.split, 'positive')
    anno_dir = os.path.join(args.root_path, 'annotation')
    vids = [v for v in sorted(os.listdir(pos_dir)) if os.path.exists(os.path.join(anno_dir, f'{v}.txt'))]
    n_pos = len(os.listdir(pos_dir))
    print(f'{n_pos} positive videos in {args.split}; {len(vids)} have an annotation file '
          f'(a video with no matching file name is silently skipped by the training loader).')
    if not vids:
        sys.exit('No positive video has a matching annotation/<video_id>.txt - check folder and file names.')
    idx = np.unique(np.linspace(0, len(vids) - 1, min(args.n_videos, len(vids))).round().astype(int))
    vids = [vids[i] for i in idx]

    print(f'Loading detector {args.yolo} on {args.device} ...')
    if os.path.exists(args.yolo):
        det = YOLOv10(args.yolo)
    else:
        det = YOLOv10.from_pretrained(args.yolo)
    transform = VideoTransformVal(size=(H, W))
    os.makedirs(args.out_dir, exist_ok=True)

    n_gt = 0
    hit = {'raw': 0, 'scaled': 0}
    iou_sum = {'raw': 0.0, 'scaled': 0.0}
    frame_sizes = {}
    overlays = 0

    for v in vids:
        annos = load_annotations(os.path.join(anno_dir, f'{v}.txt'))
        frames = [f for f in sorted(annos) if 1 <= f <= 100 and any(a[4] == 1 for a in annos[f])]
        for f in frames[::max(1, args.frame_step)]:
            jpg = os.path.join(pos_dir, v, f'{f:06d}.jpg')
            if not os.path.exists(jpg):
                continue
            pil = Image.open(jpg).convert('RGB')
            frame_sizes[pil.size] = frame_sizes.get(pil.size, 0) + 1
            x = transform([pil])  # (1, 3, H, W) in [0, 1], same preprocessing as training/validation
            with torch.no_grad():
                res = det.predict(source=x.to(args.device), imgsz=max(H, W), conf=args.conf, verbose=False)[0]
            pred = res.boxes.xyxy.cpu()
            if keep_classes is not None:
                pred = pred[[int(c) in keep_classes for c in res.boxes.cls.cpu()]]

            gt_raw = torch.tensor([a[:4] for a in annos[f] if a[4] == 1], dtype=torch.float32)
            gt_scaled = gt_raw * scale
            for name, gt in (('raw', gt_raw), ('scaled', gt_scaled)):
                b = best_ious(pred, gt)
                hit[name] += int((b > args.iou).sum())
                iou_sum[name] += float(b.sum())
            n_gt += len(gt_raw)

            if overlays < args.n_overlays:
                img = (x[0].permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
                draw_overlay(img, pred, gt_raw, gt_scaled, os.path.join(args.out_dir, f'{v}_{f:06d}.png'))
                overlays += 1

    print()
    print(f'Frames checked in {len(vids)} videos; accident-related GT boxes evaluated: {n_gt}')
    print(f'JPG frame sizes seen (width, height): {frame_sizes}')
    if n_gt == 0:
        sys.exit('No accident-related boxes were evaluated.')
    print(f'\n{"annotation boxes":<28}{"matched @IoU>" + str(args.iou):<18}{"mean best IoU":<15}')
    for name, label in (('raw', 'as written (null)'), ('scaled', f'scaled from {args.src_size[0]}x{args.src_size[1]}')):
        print(f'{label:<28}{hit[name]:>6} ({100.0 * hit[name] / n_gt:5.1f}%)    {iou_sum[name] / n_gt:.3f}')

    r, s = hit['raw'], hit['scaled']
    print()
    if s > r * 1.2 and s - r > 0.03 * n_gt:
        print(f'=> Scaled boxes match clearly more. Set  annotation_src_size: [{args.src_size[0]}, {args.src_size[1]}]  '
              f'under `dataset:` in your YAML config.')
    elif r > s * 1.2 and r - s > 0.03 * n_gt:
        print('=> Raw boxes match clearly more. Keep  annotation_src_size: null  (your annotations are already in '
              'the resized-frame space).')
    else:
        print('=> No clear difference. Look at the overlay images, try more videos (--n_videos), or compare with a '
              'detector that fits your data better before changing anything.')
    print('(Matches depend on how well the detector finds the objects, so compare the two rows to each other, '
          'not to 100%.)')
    print(f'Overlays saved in {os.path.abspath(args.out_dir)}')


if __name__ == '__main__':
    main()
