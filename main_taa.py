import os
import json
import sys
import time
from datetime import date
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from taa.dataset.DAD import create_dad_loader
from taa.dataset.DAD_hdf5 import create_dad_loader_hdf5
import numpy as np
from tqdm import tqdm
from typing import Dict, Any
from taa.util.logger import ExpLogger
from taa.util.metrics import TAAMetrics, save_clip_scores
from taa.util.visualization import visualize_patch_attention
from taa.model.taa_yolov10 import YOLOv10TAADetectionModel, TAATemporal, AdaLEA
from taa.configs.config import Config
import cv2

def train_epoch(
    model: nn.Module,
    train_loader: Any,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    epoch: int,
    logger: ExpLogger,
) -> Dict[str, float]:
    """한 epoch 학습 (전체 프레임 입력)"""
    model.train()
    total_losses = {'ce_loss': 0., 'temporal_loss': 0., 'attn_loss': 0., 'total_loss': 0.}

    train_loader = tqdm(train_loader, desc=f'Epoch {epoch}')

    for batch_idx, batch in enumerate(train_loader):
        # 데이터 준비
        frames = batch['frames'].to(device)  # (B, T, C, H, W)
        
        # Forward pass (전체 프레임)
        predictions = model(frames)
        
        # Loss 계산 전에 predictions의 모든 텐서를 device로 이동
        for key in batch:
            if isinstance(batch[key], torch.Tensor):
                batch[key] = batch[key].to(device)
                
        losses = criterion(predictions, batch)

        # Backward pass
        optimizer.zero_grad()
        losses['total_loss'].backward()
        optimizer.step()

        # Loss 기록
        for k, v in losses.items():
            total_losses[k] += v.item()

        current_avg_losses = {k: v / (batch_idx + 1) for k, v in total_losses.items()}
        train_loader.set_postfix({
            **{f"batch_{k}": f"{v.item():.4f}" for k, v in losses.items()},
            **{f"avg_{k}": f"{v:.4f}" for k, v in current_avg_losses.items()}
        })

        # 로그 기록
        lr = optimizer.param_groups[0]['lr']
        logger.log_train_step(epoch, batch_idx, {k: v.item() for k, v in losses.items()}, lr)

    # Epoch 평균 loss 계산
    for k in total_losses:
        total_losses[k] /= len(train_loader)
    
    # 에포크 종료 시 요약 통계 저장
    logger.log_epoch_end(epoch)

    return total_losses

@torch.no_grad()
def validate(
    model: nn.Module,
    val_loader: Any,
    criterion: nn.Module,
    metrics_calculator: TAAMetrics,
    device: torch.device,
    epoch: int,
    scores_path: str = None,
) -> Dict[str, float]:
    """검증 수행 (전체 프레임 입력). scores_path: optional csv for the per-clip scores (split, class, id, frames)."""
    model.eval()
    total_losses = {'ce_loss': 0., 'temporal_loss': 0., 'attn_loss': 0., 'total_loss': 0.}

    all_preds = []
    all_targets = []
    all_ids = []
    split_name = getattr(getattr(val_loader, 'dataset', None), 'split', 'unknown')

    val_loader = tqdm(val_loader, desc='Validation')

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

    # Per-clip scores, keyed by (split, class, id), one file per run and epoch
    if scores_path is not None:
        pos = all_targets.bool().cpu().tolist()
        keys = [(split_name, 'positive' if p else 'negative', vid) for vid, p in zip(all_ids, pos)]
        save_clip_scores(scores_path, keys, pos, all_preds.float().cpu().numpy())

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

def train(config: Dict[str, Any]):
    # 로거 초기화. train.run_name (optional) fixes the run folder name, so a resumed run goes on in the same folder.
    # train.exp_root (optional) moves the run folders, e.g. onto Google Drive.
    run_name = config['train'].get('run_name', None)
    logger = ExpLogger(run_name=run_name, exp_root=config['train'].get('exp_root', None))
    logger.save_exp_info(config)
    print(f"Run folder: {logger.log_dir}")

    # 디바이스 설정
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Optional seed: same initial weights and same order of training clips for every run with this seed.
    # (GPU arithmetic is still not bit-for-bit repeatable.)
    import random
    seed = config['train'].get('seed', None)
    if seed is not None:
        random.seed(int(seed)); np.random.seed(int(seed))
        torch.manual_seed(int(seed)); torch.cuda.manual_seed_all(int(seed))
        print(f"Seed set to {int(seed)}")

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

    # Loss 함수와 optimizer 설정
    if config['loss'].get('name', 'TAATemporal') == 'AdaLEA':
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
    
    # select paramters not in detector, flow_model and only requires_grad
    train_paramerters = [p for n, p in model.named_parameters() if 'detector' not in n and 'flow_model' not in n and p.requires_grad]
    
    # Optimizer 설정
    if config['train']['optimizer'] == 'Adam':
        optimizer = optim.Adam(
            train_paramerters,
            lr=float(config['train']['learning_rate'])
        )
    elif config['train']['optimizer'] == 'AdamW':
        optimizer = optim.AdamW(
            train_paramerters,
            lr=float(config['train']['learning_rate'])
        )
    elif config['train']['optimizer'] == 'SGD':
        optimizer = optim.SGD(
            train_paramerters,
            lr=float(config['train']['learning_rate'])
        )
    else:
        raise ValueError(f"Invalid optimizer: {config['train']['optimizer']}")
    
    # Scheduler 설정
    if config['train']['scheduler'] == 'ReduceLROnPlateau':
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=2, threshold=0.2
        )
    elif config['train']['scheduler'] == 'StepLR':
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, step_size=10, gamma=0.1
        )
    elif config['train']['scheduler'] == 'CosineAnnealingLR':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=100, eta_min=1e-5
        )
    else:
        raise ValueError(f"Invalid scheduler: {config['train']['scheduler']}")

    # Resume from checkpoint if specified
    start_epoch = 0
    best_val_ap = 0
    epochs_without_improvement = 0
    # Early stopping (optional): stop when validation AP has not improved by more than min_delta for `patience`
    # epochs in a row. patience null / 0 / missing = off (train for all num_epochs, the original behaviour).
    es_patience = int(config['train'].get('early_stop_patience') or 0)
    es_min_delta = float(config['train'].get('early_stop_min_delta') or 0.0)
    # train.resume: false = start fresh; true = resume from train.resume_path;
    # 'auto' = resume from this run folder's own latest.pth if it exists (needs train.run_name), else start fresh.
    resume = config['train'].get('resume', False)
    best_epoch = None
    if isinstance(resume, str) and resume.lower() == 'auto':
        config['train']['resume_path'] = logger.get_checkpoint_path('latest')
        resume = os.path.isfile(config['train']['resume_path'])
        if not resume:
            print("=> resume 'auto': no latest.pth in the run folder, starting from epoch 0")
    if resume:
        if os.path.isfile(config['train']['resume_path']):
            print(f"=> loading checkpoint '{config['train']['resume_path']}'")
            # weights_only=False: PyTorch>=2.6 defaults to True, which can reject non-tensor objects (e.g. numpy scalars) in our own checkpoints
            checkpoint = torch.load(config['train']['resume_path'], weights_only=False)
            best_epoch = checkpoint.get('best_epoch', None)
            # The saved detector has its Conv+BatchNorm layers fused, but a freshly built one does not. Fuse it first
            # (evaluate_taa.py does the same) or load_state_dict fails with missing "bn" / unexpected "conv.bias" keys.
            model.detector.fuse()
            start_epoch = checkpoint['epoch'] + 1
            best_val_ap = checkpoint.get('best_val_ap', 0)
            epochs_without_improvement = checkpoint.get('epochs_without_improvement', 0)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            if 'scheduler_state_dict' in checkpoint and scheduler is not None:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            print(f"=> loaded checkpoint '{config['train']['resume_path']}' (epoch {checkpoint['epoch']})")
            if run_name:
                logger.resume_logs(start_epoch)  # keep the earlier epochs' rows, so the csv logs stay in one piece
        else:
            print(f"=> no checkpoint found at '{config['train']['resume_path']}'")

    # Re-seed after the model is built, so the order of training clips is the same for every arm even when the
    # arms build different layers (different layers use up different amounts of random numbers).
    if seed is not None:
        torch.manual_seed(int(seed) + 1)
    # A separate seeded random stream for the training loader: it draws the clips (sampler) and seeds the workers,
    # whose flips and colour jitter then follow from it (seed_worker). It is re-seeded from (seed, epoch) at the start
    # of every epoch, so all arms see the same clips with the same augmentation, also after a resume.
    train_gen = torch.Generator() if seed is not None else None
    def _seed_epoch(epoch: int):
        if train_gen is not None:
            s = int(seed) * 100003 + int(epoch)
            train_gen.manual_seed(s)
            random.seed(s); np.random.seed(s % 2 ** 32)   # used directly when num_workers is 0

    # 데이터 로더 생성
    if config['dataset']['name'] == 'DAD' or config['dataset']['name'] == 'DAD_test':
        if config['dataset']['hdf5']:
            from taa.dataset.DAD_hdf5 import create_dad_loader_hdf5 as create_data_loader
            from taa.dataset.DAD_hdf5 import DADDatasetHDF5 as Dataset
        else:
            from taa.dataset.DAD import create_dad_loader as create_data_loader
            from taa.dataset.DAD import Dataset
    elif config['dataset']['name'] == 'ROL':
        from taa.dataset.ROL import create_rol_loader as create_data_loader
        from taa.dataset.ROL import ROLDataset as Dataset
    elif config['dataset']['name'] == 'CCD':
        from taa.dataset.CCD import create_ccd_loader as create_data_loader
        from taa.dataset.CCD import CCDDataset as Dataset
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

    # Validation split (DAD image loader only). dataset.val_split_file = clip list written by
    # taa/_taa_tools/DAD_make_val_split.py: train on its 'train' clips and validate on its 'val' clips, both read from
    # the training folder. The test folder is then never touched during training. null = the original behaviour
    # (train on the whole training folder, validate on the test folder).
    train_extra, val_extra, val_split = dict(loader_extra), dict(loader_extra), 'testing'
    split_file = config['dataset'].get('val_split_file', None)
    if split_file:
        from taa.dataset.DAD import load_clip_list
        train_extra.update(clip_list=load_clip_list(split_file, 'train'), is_train=True)
        val_extra.update(clip_list=load_clip_list(split_file, 'val'), is_train=False)
        val_split = 'training'
    if train_gen is not None:
        from taa.dataset.DAD import seed_worker
        train_extra.update(generator=train_gen, worker_init_fn=seed_worker)

    train_loader = create_data_loader(
        root_path=config['dataset']['root_path'],
        split='training',
        batch_size=config['train']['batch_size'],
        num_workers=config['train']['num_workers'],
        img_size=config['dataset']['img_size'],
        **train_extra
    )

    val_loader = create_data_loader(
        root_path=config['dataset']['root_path'],
        split=val_split,
        batch_size=config['train']['batch_size'],
        num_workers=config['train']['num_workers'],
        img_size=config['dataset']['img_size'],
        **val_extra
    )
    if split_file:
        ds_t, ds_v = train_loader.dataset, val_loader.dataset
        print(f"Validation split from {split_file}: train {len(ds_t)} clips ({ds_t.n_pos_videos} positive), "
              f"val {len(ds_v)} clips ({ds_v.n_pos_videos} positive). The test folder is not used during training.")
    save_epoch_ckpt = bool(config['train'].get('save_epoch_checkpoints', False))

    # 메트릭 계산기 초기화
    metrics_calculator = TAAMetrics(dataset=config['dataset']['name'])

    # 학습 루프
    for epoch in range(start_epoch, int(config['train']['num_epochs'])):
        _seed_epoch(epoch)
        # 학습
        train_losses = train_epoch(
            model, train_loader, criterion, optimizer,
            device, epoch, logger
        )

        # 검증
        val_losses, val_metrics = validate(
            model, val_loader, criterion, metrics_calculator,
            device, epoch, scores_path=logger.get_scores_path(f'val_epoch_{epoch:03d}')
        )

        # 로그 기록
        logger.log_eval(epoch, val_losses, val_metrics)

        # 학습률 조정
        scheduler.step(val_losses['total_loss'])

        # Track the best validation AP (and, for early stopping, how long ago it last improved)
        improved = val_metrics['ap'] > best_val_ap
        if val_metrics['ap'] > best_val_ap + es_min_delta:
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if improved:
            best_val_ap = val_metrics['ap']
            best_epoch = epoch

        # Save checkpoint
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_val_ap': best_val_ap,
            'best_epoch': best_epoch,
            'epochs_without_improvement': epochs_without_improvement,
        }

        # Save latest checkpoint
        torch.save(checkpoint, logger.get_checkpoint_path('latest'))

        # Optional: one small checkpoint per epoch with the trainable part only (everything except the frozen
        # detector), so any epoch can be scored later. evaluate_taa.py loads these as well as the full ones.
        if save_epoch_ckpt:
            head_state = {k: v for k, v in checkpoint['model_state_dict'].items()
                          if not k.startswith('detector.') and not k.startswith('flow_model.')}
            torch.save({
                'epoch': epoch,
                'trainable_only': True,
                'model_state_dict': head_state,
                'val_metrics': {k: float(v) for k, v in val_metrics.items()},
                'val_losses': {k: float(v) for k, v in val_losses.items()},
                'best_val_ap': best_val_ap,
                'best_epoch': best_epoch,
            }, logger.get_checkpoint_path(f'epoch_{epoch:03d}'))

        # Save best model checkpoint
        if improved:
            torch.save(checkpoint, logger.get_checkpoint_path('best_model'))
            print(f"Best model saved! AP: {best_val_ap:.4f}")
            with open(os.path.join(logger.log_dir, 'best_epoch.json'), 'w') as f:
                json.dump({'best_epoch': epoch, 'val_ap': float(best_val_ap),
                           'val_metrics': {k: float(v) for k, v in val_metrics.items()}}, f, indent=2)

        # 현재 epoch 결과 출력
        print(f"\nEpoch {epoch}")
        print("Train:", {k: f"{v:.4f}" for k, v in train_losses.items()})
        if getattr(model, 'use_obj_self_attn', False):
            spread = model.obj_self_attn.pop_attention_spread()
            if spread is not None:  # Track B: 1.0 = flat attention over a frame's objects, 0.0 = one object only
                print(f"Track B object self-attention spread (train): {spread:.4f}")
        print("Val losses:", {k: f"{v:.4f}" for k, v in val_losses.items()})
        print("Val metrics:", {k: f"{v:.4f}" for k, v in val_metrics.items()})
        if es_patience > 0:
            print(f"Early stopping: {epochs_without_improvement}/{es_patience} epochs without AP improvement (best AP {best_val_ap:.4f})")
        print("-" * 50)

        if es_patience > 0 and epochs_without_improvement >= es_patience:
            print(f"Early stopping at epoch {epoch}: validation AP has not improved for {es_patience} epochs. "
                  f"Best AP {best_val_ap:.4f} is in best_model.pth.")
            break

def main():
    # 설정 파일 로드. Optional first argument: another config, e.g.  python main_taa.py taa/configs/taa_CCD_yolov10.yaml
    # Optional overrides after it:  --run-name NAME   --seed N   --exp-root FOLDER
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('config', nargs='?', default='taa/configs/taa_DAD_yolov10.yaml')
    ap.add_argument('--run-name', default=None, help='fixed run folder name (overrides train.run_name)')
    ap.add_argument('--seed', type=int, default=None, help='overrides train.seed')
    ap.add_argument('--exp-root', default=None, help='parent folder of the run folders (overrides train.exp_root)')
    args = ap.parse_args()
    config_path = args.config
    print(f"Using config: {config_path}")
    config = Config.load_config(config_path)
    if args.run_name is not None:
        config['train']['run_name'] = args.run_name
    if args.seed is not None:
        config['train']['seed'] = args.seed
    if args.exp_root is not None:
        config['train']['exp_root'] = args.exp_root
    train(config)

if __name__ == '__main__':
    main() 
