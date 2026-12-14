import sys
import os
import torch
import torch.nn as nn
from tqdm import tqdm
from typing import Dict, Any
import json
from taa.util.metrics import TAAMetrics, save_clip_scores
from taa.model.taa_yolov10 import YOLOv10TAADetectionModel, TAATemporal, AdaLEA
from taa.configs.config import Config


@torch.no_grad()
def validate(
    model: nn.Module,
    val_loader: Any,
    criterion: nn.Module,
    metrics_calculator: TAAMetrics,
    device: torch.device,
    scores_path: str = None
) -> Dict[str, float]:
    """검증 수행 (전체 프레임 입력). scores_path: optional csv for the per-clip scores (split, class, id, frames)."""
    model.eval()
    total_losses = {'ce_loss': 0., 'temporal_loss': 0., 'attn_loss': 0., 'total_loss': 0.}

    all_preds = []
    all_targets = []
    all_ids = []
    split_name = getattr(getattr(val_loader, 'dataset', None), 'split', 'unknown')

    val_loader = tqdm(val_loader, desc='Evaluation')

    for batch in val_loader:
        # 데이터 준비
        frames = batch['frames'].to(device)  # (B, T, C, H, W)
        is_positive = batch['is_positive'].to(device)  # (B,)

        # Forward pass
        with torch.no_grad():
            predictions = model(frames)
            
        # Loss 계산
        for key in batch:
            if isinstance(batch[key], torch.Tensor):
                batch[key] = batch[key].to(device)
                
        losses = criterion(predictions, batch)

        # Loss 기록
        for k, v in losses.items():
            total_losses[k] += v.item()

        # anomaly probability 계산
        risk_scores = predictions['risk_score']  # List[T] of (B, 2)
        
        # Stack and reshape predictions
        anomaly_probs = torch.stack(risk_scores, dim=1)  # (B, T, 2)
        anomaly_probs = torch.softmax(anomaly_probs, dim=2)  # Apply softmax
        anomaly_probs = anomaly_probs[:, :, 1]  # (B, T) - Keep positive class probability
        
        # Store predictions and targets
        all_preds.append(anomaly_probs)  # (B, T)
        all_targets.append(is_positive)  # (B,)
        all_ids.extend(batch.get('video_ids', [None] * len(is_positive)))

    # Concatenate all batches
    all_preds = torch.cat(all_preds, dim=0)  # (N, T)
    all_targets = torch.cat(all_targets, dim=0)  # (N,)

    # Per-clip scores, keyed by (split, class, id)
    if scores_path is not None:
        pos = all_targets.bool().cpu().tolist()
        keys = [(split_name, 'positive' if p else 'negative', vid) for vid, p in zip(all_ids, pos)]
        save_clip_scores(scores_path, keys, pos, all_preds.float().cpu().numpy())
        print(f"Per-clip scores of {len(keys)} clips saved to {scores_path}")

    # Reshape predictions for evaluation
    B, T = all_preds.shape
    all_preds = all_preds.reshape(-1)  # (N*T,)
    all_targets = all_targets.unsqueeze(1).repeat(1, T).reshape(-1)  # (N*T,)

    # 메트릭 계산
    metrics = metrics_calculator.calculate_metrics(
        predictions=all_preds,
        targets=all_targets
    )

    # Loss 평균 계산
    for k in total_losses:
        total_losses[k] /= len(val_loader)
        
    return total_losses, metrics


def load_checkpoint_weights(model, state_dict, trainable_only: bool = False):
    """Load a full checkpoint, or one that holds only the trainable part (everything except the frozen detector)."""
    if trainable_only or not any(k.startswith('detector.') for k in state_dict):
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        not_detector = [k for k in missing if not k.startswith('detector.') and not k.startswith('flow_model.')]
        if not_detector or unexpected:
            raise RuntimeError(f"checkpoint does not match the model built from this config: missing {not_detector[:5]}, "
                               f"unexpected {list(unexpected)[:5]}. Use the config the checkpoint was trained with.")
    else:
        model.load_state_dict(state_dict, strict=True)


def evaluate(config: Dict[str, Any], checkpoint_path: str, split: str = 'test', clip_list_file: str = None,
             scores_path: str = None, batch_size: int = None):
    """Score one checkpoint.

    split: 'test' = the official test folder (default, the original behaviour);
           'val' / 'train' = that side of the validation split, read from the training folder with the clip list
           (clip_list_file, or dataset.val_split_file of the config). No augmentation is applied in any case.
    scores_path: where the per-clip scores go. None = <run folder>/scores/<split>_<checkpoint name>.csv
    Returns (losses, metrics).
    """
    """단일 GPU에서의 평가 프로세스"""
    # 디바이스 설정
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 모델 생성
    if config['model']['opticalflow'] == 'neuflow':
        from taa.model.taa_yolov10_neuflow import YOLOv10TAANeuFlowDetectionModel
        model = YOLOv10TAANeuFlowDetectionModel(
            yolo_id=config['model']['detector'],
            yolo_ft=config['model']['yolo_ft'],
            conf_thresh=config['model']['conf_thresh']
        ).to(device)
    else:
        model = YOLOv10TAADetectionModel(
            yolo_id=config['model']['detector'],
            yolo_ft=config['model']['yolo_ft'],
            conf_thresh=config['model']['conf_thresh'],
            obj_self_attn=config['model'].get('obj_self_attn', False),            # Track B
            obj_self_attn_heads=config['model'].get('obj_self_attn_heads', 4),
            obj_feats_mode=config['model'].get('obj_feats_mode', 'backbone'),       # 'all' = backbone + neck (paper)
            mask_padded_objects=config['model'].get('mask_padded_objects', False)
        ).to(device)
    
    # 체크포인트 로드
    if os.path.isfile(checkpoint_path):
        print(f"=> loading checkpoint '{checkpoint_path}'")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        
        # YOLOv10 모델의 가중치는 제외하고 나머지 state_dict만 로드
        state_dict = checkpoint['model_state_dict']
        # filtered_state_dict = {k: v for k, v in state_dict.items() if not k.startswith('detector.')}
        model.detector.fuse()
        model = model.train()
        model = model.eval()
        # full checkpoints are loaded strictly; trainable-only ones (epoch_XXX.pth) keep the pretrained detector
        load_checkpoint_weights(model, state_dict, checkpoint.get('trainable_only', False))
        if 'epoch' in checkpoint:
            print(f"=> checkpoint epoch {checkpoint['epoch']}")
        print(f"=> loaded checkpoint '{checkpoint_path}'")
        
        if 'best_val_ap' in checkpoint:
            print(f"=> This checkpoint AP {checkpoint['best_val_ap']:.4f}")
        if 'best_val_mtta' in checkpoint:
            print(f"=> This checkpoint MTTA {checkpoint['best_val_mtta']:.4f}")
    else:
        print(f"=> no checkpoint found at '{checkpoint_path}'")
        return

    # Loss 함수 설정
    if config['loss']['name'] == 'AdaLEA':
        criterion = AdaLEA(
            lambda_temporal=config['loss']['lambda_temporal'],
            lambda_attn=config['loss']['lambda_attn'],
            fps=config['dataset']['fps'],
            iou_thresh=config['loss']['iou_thresh'],
            gamma=config['loss']['gamma'],
            focal_gamma=config['loss'].get('focal_gamma', 0.0)                    # Track A
        ).to(device)
    else:
        criterion = TAATemporal(
            lambda_temporal=config['loss']['lambda_temporal'],
            lambda_attn=config['loss']['lambda_attn'],
            fps=config['dataset']['fps'],
            iou_thresh=config['loss']['iou_thresh']
        ).to(device)

    # 데이터 로더 생성
    if config['dataset']['name'] == 'DAD' or config['dataset']['name'] == 'DAD_test':
        if config['dataset']['hdf5']:
            from taa.dataset.DAD_hdf5 import create_dad_loader_hdf5 as create_data_loader
        else:
            from taa.dataset.DAD import create_dad_loader as create_data_loader
    elif config['dataset']['name'] == 'ROL':
        from taa.dataset.ROL import create_rol_loader as create_data_loader
    elif config['dataset']['name'] == 'CCD':
        from taa.dataset.CCD import create_ccd_loader as create_data_loader
    else:
        raise ValueError(f"Invalid dataset: {config['dataset']['name']}")

    # Optional: rescale annotation boxes (e.g. [1280, 720] -> img_size). Only passed when set in the YAML (DAD loaders).
    loader_extra = {}
    if config['dataset'].get('annotation_src_size'):
        _src = config['dataset']['annotation_src_size']
        loader_extra['annotation_src_size'] = _src if isinstance(_src, str) else tuple(_src)
    # Optional: keep the box annotations of every accident clip in a batch (DAD image loader only).
    if config['dataset'].get('keep_all_annotations', False):
        loader_extra['keep_all_annotations'] = True

    # Which clips to score
    folder = 'testing'
    if split in ('val', 'train'):
        from taa.dataset.DAD import load_clip_list
        clip_list_file = clip_list_file or config['dataset'].get('val_split_file', None)
        if not clip_list_file:
            raise ValueError("split 'val' / 'train' needs a clip list: pass --clip-list or set dataset.val_split_file")
        loader_extra.update(clip_list=load_clip_list(clip_list_file, split), is_train=False)
        folder = 'training'
    elif split != 'test':
        raise ValueError(f"split must be 'test', 'val' or 'train', got {split!r}")

    val_loader = create_data_loader(
        root_path=config['dataset']['root_path'],
        split=folder,
        batch_size=int(batch_size or config['train']['batch_size']),
        num_workers=config['train']['num_workers'],
        img_size=config['dataset']['img_size'],
        **loader_extra
    )
    print(f"Scoring split '{split}': {len(val_loader.dataset)} clips from the {folder} folder, "
          f"batch size {val_loader.batch_size}")

    if scores_path is None:
        ckpt_dir = os.path.dirname(os.path.abspath(checkpoint_path))
        run_dir = os.path.dirname(ckpt_dir) if os.path.basename(ckpt_dir) == 'checkpoints' else ckpt_dir
        ckpt_name = os.path.splitext(os.path.basename(checkpoint_path))[0]
        scores_path = os.path.join(run_dir, 'scores', f'{split}_{ckpt_name}.csv')

    # 메트릭 계산기 초기화
    metrics_calculator = TAAMetrics(dataset=config['dataset']['name'])

    # 평가 수행
    val_losses, val_metrics = validate(
        model, val_loader, criterion, metrics_calculator, device, scores_path=scores_path
    )

    # 결과 출력
    print("\nEvaluation Results:")
    print("Losses:", {k: f"{v:.4f}" for k, v in val_losses.items()})
    print("Metrics:", {k: f"{v:.4f}" for k, v in val_metrics.items()})
    with open(os.path.splitext(scores_path)[0] + '_metrics.json', 'w') as f:
        json.dump({'checkpoint': checkpoint_path, 'checkpoint_epoch': checkpoint.get('epoch', None), 'split': split,
                   'n_clips': len(val_loader.dataset), 'batch_size': val_loader.batch_size,
                   'metrics': {k: float(v) for k, v in val_metrics.items()},
                   'losses': {k: float(v) for k, v in val_losses.items()}}, f, indent=2)
    return val_losses, val_metrics


def main():
    # Usage: python evaluate_taa.py [config.yaml] [checkpoint.pth] [--split test|val|train] [--clip-list FILE]
    #                               [--scores-out FILE] [--batch-size N]
    # Use the config the checkpoint was trained with (a Track B checkpoint needs obj_self_attn: true).
    # Protocol: pick the epoch on validation (best_model.pth / best_epoch.json of the run), then score the test
    # split ONCE with that checkpoint:   python evaluate_taa.py <config> <run>/checkpoints/best_model.pth --split test
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('config', nargs='?', default='taa/configs/taa_DAD_yolov10.yaml')
    ap.add_argument('checkpoint', nargs='?', default='taa/_experiments/X_DAD_Best/checkpoints/best_model.pth')
    ap.add_argument('--split', default='test', choices=['test', 'val', 'train'])
    ap.add_argument('--clip-list', default=None, help='clip list file (default: dataset.val_split_file of the config)')
    ap.add_argument('--scores-out', default=None, help='per-clip score csv (default: <run folder>/scores/<split>_<checkpoint>.csv)')
    ap.add_argument('--batch-size', type=int, default=None, help='default: train.batch_size of the config')
    args = ap.parse_args()
    config = Config.load_config(args.config)

    # 평가 실행
    evaluate(config, args.checkpoint, split=args.split, clip_list_file=args.clip_list,
             scores_path=args.scores_out, batch_size=args.batch_size)


if __name__ == '__main__':
    main()
