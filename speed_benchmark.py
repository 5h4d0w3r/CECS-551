"""Inference-only speed study for RARE.

Loads a config and a checkpoint, then for every (resolution, precision) setting it runs the model at batch size 1,
warms up, and times 200 frames with torch.cuda.synchronize() around the timed part. It prints the GPU name, the
frames per second and the milliseconds per frame, and writes the same table to a csv file.

Usage (from the repository root):
    python speed_benchmark.py <config.yaml> <checkpoint.pth>
    python speed_benchmark.py <config.yaml> <checkpoint.pth> --sizes 640 480 320 --precisions fp32 fp16
    python speed_benchmark.py <config.yaml> <checkpoint.pth> --ap            # also AP at every setting (slow)

Defaults: FP32 at 640, FP16 at 640, then FP32 and FP16 at 480 and 320.

What is timed: model.forward on whole clips, one clip at a time (batch size 1). Per frame that is the detector, the
feature reuse, the object and scene branches, the attention and the risk head. Reading and resizing the images is
NOT timed: the frames are on the GPU before the clock starts.

Resolution: any multiple of 32 works with no model change (the detector is fully convolutional).

Half precision, two ways:
    --fp16-mode half      the weights and the input are float16 (model.half(), detector called with half=True)
    --fp16-mode autocast  float32 weights, the forward pass runs under torch.autocast(float16)
    --fp16-mode auto      (default) try 'half' first; if it raises an error, report it and use 'autocast'
FP16 needs a GPU. On CPU only the FP32 rows are meaningful.

AP (--ap): a full pass over the chosen split at batch size 1 for every setting. NOTE: this is "batch-size-1 AP".
The released model has a self-attention layer that mixes the objects of all clips in a batch, so a clip's score
depends on its batch partner. The four training arms are scored at batch size 2, so batch-size-1 AP is a different
quantity and must not be put in the same column as their AP.
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
import torch

from taa.configs.config import Config
from taa.model.taa_yolov10 import YOLOv10TAADetectionModel
from taa.util.metrics import TAAMetrics


def build_model(config, checkpoint_path, device):
    """Build the model of this config and load the checkpoint (full, or trainable-part-only)."""
    from evaluate_taa import load_checkpoint_weights
    m = config['model']
    model = YOLOv10TAADetectionModel(
        yolo_id=m['detector'], yolo_ft=m['yolo_ft'], conf_thresh=m['conf_thresh'],
        obj_self_attn=m.get('obj_self_attn', False), obj_self_attn_heads=m.get('obj_self_attn_heads', 4),
        obj_feats_mode=m.get('obj_feats_mode', 'backbone'), mask_padded_objects=m.get('mask_padded_objects', False),
    ).to(device)
    model.detector.fuse()
    model.eval()
    if checkpoint_path and checkpoint_path.lower() != 'none':
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        load_checkpoint_weights(model, ckpt['model_state_dict'], ckpt.get('trainable_only', False))
    else:
        print("WARNING: no checkpoint loaded, the trainable part has random weights (speed only).")
    return model


def make_dataset(config, size, split, clip_list_file):
    """The clips to run on, resized to size x size, with no augmentation."""
    from taa.dataset.DAD import DADDataset, load_clip_list
    folder, clip_list = 'testing', None
    if split in ('val', 'train'):
        clip_list_file = clip_list_file or config['dataset'].get('val_split_file')
        if not clip_list_file:
            raise ValueError("split 'val' / 'train' needs --clip-list or dataset.val_split_file")
        folder, clip_list = 'training', load_clip_list(clip_list_file, split)
    return DADDataset(root_path=config['dataset']['root_path'], split=folder, img_size=(size, size),
                      clip_list=clip_list, is_train=False)


class Runner:
    """Runs the model on one clip tensor (1, T, 3, H, W) in the requested precision."""

    def __init__(self, model, precision, fp16_mode, device):
        self.model, self.device = model, device
        self.mode = 'fp32'
        if precision == 'fp16':
            self.mode = fp16_mode
            if fp16_mode == 'half':
                self.model.half()

    def prepare(self, frames):
        frames = frames.to(self.device, non_blocking=True)
        return frames.half() if self.mode == 'half' else frames.float()

    @torch.no_grad()
    def __call__(self, frames):
        if self.mode == 'autocast':
            with torch.autocast(device_type=self.device.type, dtype=torch.float16 if self.device.type == 'cuda' else torch.bfloat16):
                return self.model(frames)
        return self.model(frames)


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize()


def time_setting(runner, clips, n_frames, warmup_frames, device):
    """Warm up, then time `n_frames` frames. `clips` is a list of prepared (1, T, 3, H, W) tensors."""
    runner(clips[0][:, :warmup_frames])           # warm-up: builds the predictor, cuDNN picks its algorithms
    sync(device)
    done, elapsed, i = 0, 0.0, 0
    while done < n_frames:
        x = clips[i % len(clips)]
        x = x[:, :min(x.shape[1], n_frames - done)]
        sync(device)
        t0 = time.perf_counter()
        runner(x)
        sync(device)
        elapsed += time.perf_counter() - t0
        done += x.shape[1]
        i += 1
    return done, elapsed


@torch.no_grad()
def score_ap(runner, dataset, config, max_clips=None):
    """Batch-size-1 pass over the dataset; returns the metric dict of TAAMetrics."""
    preds, targets = [], []
    n = len(dataset) if max_clips is None else min(len(dataset), max_clips)
    for idx in range(n):
        item = dataset[idx]
        out = runner(runner.prepare(item['frames'].unsqueeze(0)))
        probs = torch.softmax(torch.stack(out['risk_score'], dim=1).float(), dim=2)[:, :, 1]   # (1, T)
        preds.append(probs.cpu())
        targets.append(torch.tensor([bool(item['is_positive'])]))
        if (idx + 1) % 50 == 0:
            print(f"    scored {idx + 1}/{n} clips")
    preds, targets = torch.cat(preds), torch.cat(targets)
    T = preds.shape[1]
    return TAAMetrics(dataset=config['dataset']['name']).calculate_metrics(
        predictions=preds.reshape(-1), targets=targets.unsqueeze(1).repeat(1, T).reshape(-1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('config')
    ap.add_argument('checkpoint', help="checkpoint file, or 'none' to time the model with random trainable weights")
    ap.add_argument('--sizes', type=int, nargs='+', default=[640, 480, 320], help='square input sizes, multiples of 32')
    ap.add_argument('--precisions', nargs='+', default=['fp32', 'fp16'], choices=['fp32', 'fp16'])
    ap.add_argument('--fp16-mode', default='auto', choices=['auto', 'half', 'autocast'])
    ap.add_argument('--frames', type=int, default=200, help='frames to time per setting')
    ap.add_argument('--warmup-frames', type=int, default=20)
    ap.add_argument('--split', default='test', choices=['test', 'val', 'train'], help='where the clips come from')
    ap.add_argument('--clip-list', default=None)
    ap.add_argument('--synthetic', action='store_true', help='time on random frames instead of dataset clips')
    ap.add_argument('--ap', action='store_true', help='also compute batch-size-1 AP at every setting (full pass, slow)')
    ap.add_argument('--ap-max-clips', type=int, default=None, help='limit the AP pass to the first N clips (for a quick try)')
    ap.add_argument('--device', default=None, help="'cuda' or 'cpu' (default: cuda if available)")
    ap.add_argument('--out', default=None, help='csv file (default: speed_benchmark.csv next to the checkpoint run folder)')
    args = ap.parse_args()

    for s in args.sizes:
        if s % 32 != 0 or s < 128:
            sys.exit(f"size {s}: sizes must be multiples of 32 and at least 128 (the detector needs 300 candidate boxes)")
    config = Config.load_config(args.config)
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    gpu_name = torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU (no GPU)'
    print(f"Device: {gpu_name} | torch {torch.__version__} | batch size 1 | {args.frames} timed frames per setting")
    if device.type != 'cuda' and 'fp16' in args.precisions:
        print("NOTE: no GPU. The FP16 rows only check that the code path runs; their timings mean nothing.")

    out_path = args.out
    if out_path is None:
        base = os.path.dirname(os.path.abspath(args.checkpoint)) if args.checkpoint.lower() != 'none' else '.'
        run_dir = os.path.dirname(base) if os.path.basename(base) == 'checkpoints' else base
        out_path = os.path.join(run_dir, 'speed_benchmark.csv')

    rows = []
    for size in args.sizes:
        dataset = None if args.synthetic else make_dataset(config, size, args.split, args.clip_list)
        n_clips = max(1, int(np.ceil(args.frames / 100)))
        if dataset is None:
            g = torch.Generator().manual_seed(0)
            cpu_clips = [torch.rand(1, 100, 3, size, size, generator=g) for _ in range(n_clips)]
        else:
            cpu_clips = [dataset[i]['frames'].unsqueeze(0) for i in range(min(n_clips, len(dataset)))]
        for precision in args.precisions:
            modes = ['fp32'] if precision == 'fp32' else (['half', 'autocast'] if args.fp16_mode == 'auto' else [args.fp16_mode])
            for mode in modes:
                label = f"{precision.upper()} {size}x{size}" + (f" ({mode})" if precision == 'fp16' else '')
                print(f"\n=== {label} ===")
                try:
                    # a fresh model for every setting: the detector's precision is fixed the first time it is called
                    model = build_model(config, args.checkpoint, device)
                    runner = Runner(model, precision, mode, device)
                    clips = [runner.prepare(c) for c in cpu_clips]
                    frames, elapsed = time_setting(runner, clips, args.frames, args.warmup_frames, device)
                except Exception as e:  # e.g. an operation without float16 support
                    print(f"  FAILED in mode '{mode}': {type(e).__name__}: {e}")
                    if mode == 'half' and len(modes) > 1:
                        print("  falling back to autocast")
                        continue
                    rows.append({'setting': label, 'gpu': gpu_name, 'size': size, 'precision': precision, 'fp16_mode': mode,
                                 'frames': 0, 'fps': float('nan'), 'ms_per_frame': float('nan'), 'error': str(e)[:200]})
                    break
                row = {'setting': label, 'gpu': gpu_name, 'size': size, 'precision': precision,
                       'fp16_mode': mode if precision == 'fp16' else '', 'frames': frames,
                       'fps': frames / elapsed, 'ms_per_frame': 1000.0 * elapsed / frames, 'error': ''}
                print(f"  {gpu_name}: {row['fps']:.2f} FPS, {row['ms_per_frame']:.2f} ms/frame ({frames} frames, batch size 1)")
                if args.ap and dataset is not None:
                    print("  batch-size-1 AP pass (NOT comparable with the batch-size-2 AP of the training arms) ...")
                    met = score_ap(runner, dataset, config, args.ap_max_clips)
                    row.update({'bs1_ap': float(met['ap']), 'bs1_mtta': float(met['mtta']),
                                'bs1_tta_r80': float(met['tta_r80']), 'bs1_p_r80': float(met['p_r80']),
                                'bs1_clips': len(dataset) if args.ap_max_clips is None else min(len(dataset), args.ap_max_clips)})
                    print(f"  batch-size-1 AP {row['bs1_ap']:.4f}, mTTA {row['bs1_mtta']:.3f} s on {row['bs1_clips']} clips")
                rows.append(row)
                del model, runner, clips
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
                break   # this precision is done (no fallback needed)

    print("\n" + "=" * 78)
    print(f"GPU: {gpu_name}   batch size 1   timed frames per setting: {args.frames}")
    print(f"{'setting':<28}{'FPS':>10}{'ms/frame':>12}" + (f"{'batch-size-1 AP':>18}" if args.ap else ''))
    for r in rows:
        line = f"{r['setting']:<28}{r['fps']:>10.2f}{r['ms_per_frame']:>12.2f}"
        if args.ap:
            line += f"{r.get('bs1_ap', float('nan')):>18.4f}"
        print(line + (f"   ERROR: {r['error']}" if r['error'] else ''))
    if args.ap:
        print("AP here is batch-size-1 AP. Do not compare it with the batch-size-2 AP of the training arms: the model's")
        print("object self-attention mixes the clips of a batch, so scores change with the batch size.")
    fields = ['setting', 'gpu', 'size', 'precision', 'fp16_mode', 'frames', 'fps', 'ms_per_frame',
              'bs1_ap', 'bs1_mtta', 'bs1_tta_r80', 'bs1_p_r80', 'bs1_clips', 'error']
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in fields})
    print(f"Table written to {out_path}")


if __name__ == '__main__':
    main()
