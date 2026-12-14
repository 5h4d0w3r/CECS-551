# RARE: Phase 3 protocol, Track A, Track B

Everything here is a switch in the config file. With the switches at their released values the code computes
exactly what the untouched copy computes (checked: same trained weights and same metrics after one epoch).

## 1. Run list

| Arm | Config file | Run folder | What differs from the baseline |
|---|---|---|---|
| 1. Baseline | `taa/configs/taa_DAD_yolov10.yaml` | `baseline_s0` | nothing |
| 2. Track A | `taa/configs/taa_DAD_yolov10_focal.yaml` | `focal_s0` | `loss.focal_gamma: 2.0` |
| 3. Track B | `taa/configs/taa_DAD_yolov10_selfattn.yaml` | `selfattn_s0` | `model.obj_self_attn: true`, `loss.lambda_attn: 0` |
| 4. Both | `taa/configs/taa_DAD_yolov10_both.yaml` | `both_s0` | all three |
| Optional | `taa/configs/taa_DAD_yolov10_fixed_light.yaml` | `fixed_light_s0` | `dataset.keep_all_annotations: true`, `model.mask_padded_objects: true` |

All five configs share the protocol settings: 20 epochs, no early stopping, seed 0, the 1,091 / 193 validation
split, `annotation_src_size: 'auto'`, one small checkpoint per epoch, a fixed run folder and `resume: 'auto'`.
Decisions D1, D3, D4 and D5 are left as the released code has them in every arm.

### Before the first run

    python taa/_taa_tools/DAD_make_val_split.py --check

This compares the shipped clip list `taa/configs/DAD_val_split_seed0.json` with your data folder. It must print
`CHECK OK`. The list was built from the DAD id ranges (training positives 000001 to 000455, training negatives
000001 to 000829), so it has not seen your folder yet.

### Train

    python main_taa.py taa/configs/taa_DAD_yolov10.yaml --exp-root /content/drive/MyDrive/RARE_runs

`--exp-root` puts the run folders on Google Drive, so a Colab disconnect does not lose the run. Without it they go
to `./taa/_experiments`, which is on Colab's local disk unless you work inside the Drive folder.

After a disconnect, start the same command again. With `resume: 'auto'` it continues from the run folder's
`latest.pth`, and `eval_log.csv`, `train_log.csv` and `epoch_summary.csv` keep going in the same files.
To start a run over, delete its folder or give it another name.

A second seed: `python main_taa.py <config> --seed 1 --run-name baseline_s1 --exp-root <folder>`

### Score the test set once

The epoch is chosen on validation AP during training (`best_model.pth`, and `best_epoch.json` names the epoch).
Then:

    python evaluate_taa.py taa/configs/taa_DAD_yolov10.yaml <run folder>/checkpoints/best_model.pth --split test

Use the config the checkpoint was trained with. `--split val` scores the 193 validation clips, `--split test`
(the default) the 466 test clips. Any `checkpoints/epoch_XXX.pth` can be scored the same way.

### What a run folder holds

    config.json  train_log.csv  epoch_summary.csv  eval_log.csv  best_epoch.json
    checkpoints/latest.pth            full model, optimizer, scheduler (used to resume)
    checkpoints/best_model.pth        full model at the best validation AP
    checkpoints/epoch_000.pth ...     trainable weights only, one per epoch (about 33 MB each)
    scores/val_epoch_000.csv ...      per-clip validation scores of every epoch
    scores/test_best_model.csv        per-clip test scores, written by evaluate_taa.py
    scores/test_best_model_metrics.json

Score files have one row per clip: `split, class, id, is_positive, clip_score, f000 ... f099`. `clip_score` is the
highest frame score among the frames the metric uses. The dark-clip and masked-time-stamp checks can be computed
from these files without running the model again.

`eval_log.csv` has `metric/ap`, `metric/mtta`, `metric/tta_r80` and `metric/p_r80`.

## 2. Protocol switches

| Config key | Released behaviour | Protocol value |
|---|---|---|
| `dataset.val_split_file` | `null`: train on the whole training folder, validate on the test folder | the clip list: train on 1,091 clips, validate on 193, test folder untouched |
| `train.seed` | `null` | `0` |
| `train.num_epochs`, `train.early_stop_patience` | 100, 10 | 20, `null` |
| `dataset.annotation_src_size` | `null` | `'auto'` |
| `train.save_epoch_checkpoints` | `false` | `true` |
| `train.run_name`, `train.exp_root`, `train.resume` | timestamped folder, `./taa/_experiments`, `false` | fixed name, your choice, `'auto'` |

Always on, with no switch, because they do not change released results:

- Augmentation is chosen by role, not by folder name. Validation clips come from the training folder and are
  never flipped or colour-jittered.
- Validation and test loaders keep the last incomplete batch, so all 193 and all 466 clips are scored. The
  training loader still drops it.
- The class-balancing sampler is built on the clips of the training role only (the 1,091).
- `metrics.py` returns P@R80 and no longer writes the shared `./taa/_charts/predictions.csv`.

Seeding: with a seed, the training loader has its own random stream, re-seeded from (seed, epoch) at the start of
every epoch. It draws the clips and seeds the loader workers, and `seed_worker` ties each worker's flip and colour
jitter to it. So every arm sees the same clips with the same augmentation in every epoch, also after a resume.
GPU arithmetic is still not exactly repeatable.

Things to know:

- Because of D4 (the released self-attention layer mixes the clips of a batch), a clip's score depends on its batch
  partner. The 193rd validation clip is scored alone. This is the same in every arm.
- The learning-rate schedule follows the validation loss, which includes 10 times the ranking loss in arms 1 and 2
  and none in arms 3 and 4. The rate per epoch is in `epoch_summary.csv`.

## 3. Track A: focal factor on AdaLEA

`taa/model/taa_yolov10.py`, class `AdaLEA`. Each frame's loss is multiplied by `(1 - p)^focal_gamma`, where `p` is
the probability the model gives to the correct class (`p = r` for accident clips, `p = 1 - r` for normal clips).
`loss.focal_gamma` is the focal strength. `loss.gamma` is AdaLEA's frame offset and is unchanged.

## 4. Track B: self-attention over objects, ranking loss off

`taa/model/module.py` (class `ObjectSelfAttention`), called in `forward` just before `self.AttFusion`. One 4-head
self-attention layer over the object embeddings of each frame, per clip, with layer norm, a residual connection
and a zeroed output projection, so a new Track B model gives exactly the baseline's outputs until training moves
it. Padded object slots are masked. `loss.lambda_attn: 0` turns the ranking loss off. Each epoch prints
`Track B object self-attention spread (train)`: 1.0 means flat attention, 0.0 means one object only. The attention
weights are computed in training only. The layer adds 26,080 parameters.

## 5. Optional fixes

| Switch | Off (released code) | On |
|---|---|---|
| `dataset.keep_all_annotations` | an accident clip that follows a normal clip in its batch loses its boxes, so the ranking loss is skipped for it | every accident clip keeps its boxes |
| `model.mask_padded_objects` | empty object slots share the scene-object attention with the real objects | empty slots get no attention |
| `model.obj_feats_mode` | `'backbone'` | `'all'` adds the neck features. Not used: about 3.5 times the memory in the object branch |

## 6. Speed study

    python speed_benchmark.py taa/configs/taa_DAD_yolov10.yaml <run folder>/checkpoints/best_model.pth

Runs at batch size 1, warms up, times 200 frames per setting with `torch.cuda.synchronize()`, and prints the GPU
name, FPS and ms/frame for FP32 and FP16 at 640, 480 and 320. The table is also written to
`<run folder>/speed_benchmark.csv`. Options: `--sizes 640 480 320`, `--precisions fp32 fp16`, `--frames 200`,
`--fp16-mode auto|half|autocast`, `--ap`.

- Image reading and resizing are not timed. The clock covers the model's forward pass on whole clips.
- FP16 has two modes. `half` uses float16 weights and input. `autocast` keeps float32 weights and runs the forward
  pass under `torch.autocast`. The default `auto` tries `half` and falls back to `autocast` if it raises an error.
  The printed label says which one produced the number. FP16 has not been run on a GPU yet, so try one setting
  first: `--sizes 640 --precisions fp16`.
- `--ap` adds a full pass over the test clips per setting and reports **batch-size-1 AP**. Because of D4 this is
  not the same quantity as the batch-size-2 AP of the training arms. Do not put them in one column.

## 7. Not changed

`ultralytics/`, `main_taa_ddp.py`, `evaluate_taa_ddp.py`, `taa/dataset/transforms.py`, the AP and mTTA calculation,
the optimizer, the learning rate and the batch size.
