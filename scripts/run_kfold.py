import argparse, os, yaml, json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from pathlib import Path
import subprocess

def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def build_subject_labels(df, speaker_col, label_col):
    # assume per speaker single label; take first occurrence
    sub_df = df[[speaker_col, label_col]].drop_duplicates(subset=[speaker_col]).reset_index(drop=True)
    return sub_df[speaker_col].tolist(), sub_df[label_col].astype(int).tolist()

def make_fold_manifest(df, speakers_train, speakers_val, cfg, out_csv):
    split_col = cfg['data']['split_column']
    speaker_col = cfg['data'].get('speaker_column', 'speaker')
    w = df.copy()
    w[split_col] = 'ignore'
    w.loc[w[speaker_col].isin(speakers_train), split_col] = 'train'
    w.loc[w[speaker_col].isin(speakers_val), split_col] = 'val'
    # also export a test split identical to val for unified infer
    test_rows = w.loc[w[speaker_col].isin(speakers_val)].copy()
    test_rows[split_col] = 'test'
    w = pd.concat([w, test_rows], axis=0, ignore_index=True)
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    w.to_csv(out_csv, index=False)
    return out_csv

def write_temp_config(base_cfg, manifest_csv, out_dir, mode, args):
    cfg = json.loads(json.dumps(base_cfg))  # deep copy via json
    cfg['training']['output_dir'] = out_dir
    cfg['data']['manifest_csv'] = manifest_csv
    # modality flags
    if mode == 'audio':
        cfg['data']['use_audio'] = True; cfg['data']['use_text'] = False
    elif mode == 'text':
        cfg['data']['use_audio'] = False; cfg['data']['use_text'] = True
    else:
        cfg['data']['use_audio'] = True; cfg['data']['use_text'] = True
    # regularization and alpha constraints
    cfg['models']['modality_dropout_p'] = args.modality_dropout_p
    cfg['models']['alpha_min'] = args.alpha_min
    cfg['models']['alpha_max'] = args.alpha_max
    cfg['training']['alpha_lr'] = args.alpha_lr
    cfg['training']['freeze_encoders'] = args.freeze_encoders
    cfg['training']['weight_decay'] = args.weight_decay
    temp_config = os.path.join(out_dir, "temp_config.yaml")
    os.makedirs(out_dir, exist_ok=True)
    with open(temp_config, "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, allow_unicode=True)
    return temp_config

def run_cmd(cmd):
    print(">>", " ".join(cmd))
    subprocess.check_call(cmd)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--modes", type=str, nargs="+", default=["fusion"], choices=["audio","text","fusion"])
    parser.add_argument("--alpha_lr", type=float, default=5e-4)
    parser.add_argument("--alpha_min", type=float, default=0.2)
    parser.add_argument("--alpha_max", type=float, default=0.8)
    parser.add_argument("--freeze_encoders", action="store_true")
    parser.add_argument("--modality_dropout_p", type=float, default=0.2)
    parser.add_argument("--weight_decay", type=float, default=0.02)
    args = parser.parse_args()

    base_cfg = load_config(args.config)
    df = pd.read_csv(base_cfg['data']['manifest_csv'])
    speaker_col = base_cfg['data'].get('speaker_column', 'speaker')
    label_col = base_cfg['data']['label_column']
    split_col = base_cfg['data']['split_column']
    # use only original train/val speakers for K-fold CV
    df_tv = df[df[split_col].isin(['train','val'])].reset_index(drop=True)
    speakers, y = build_subject_labels(df_tv, speaker_col, label_col)
    skf = StratifiedKFold(n_splits=args.k, shuffle=True, random_state=base_cfg['training']['seed'])

    kfold_root = Path("outputs/kfold")
    kfold_root.mkdir(parents=True, exist_ok=True)

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(speakers, y)):
        sp_train = [speakers[i] for i in train_idx]
        sp_val = [speakers[i] for i in val_idx]
        for mode in args.modes:
            fold_dir = kfold_root / f"fold_{fold_idx}_{mode}"
            manifest_csv = fold_dir / "manifest.csv"
            make_fold_manifest(df, sp_train, sp_val, base_cfg, str(manifest_csv))
            temp_cfg = write_temp_config(base_cfg, str(manifest_csv), str(fold_dir), mode, args)
            # train
            run_cmd(["python", "train.py", "--config", temp_cfg])
            # infer on val/test and save preds
            ckpt = str(fold_dir / "best.ckpt")
            run_cmd(["python", "scripts/save_fold_preds.py", "--config", temp_cfg, "--checkpoint", ckpt, "--split", "val", "--out_csv", str(fold_dir / "val_preds.csv")])
            run_cmd(["python", "scripts/save_fold_preds.py", "--config", temp_cfg, "--checkpoint", ckpt, "--split", "test", "--out_csv", str(fold_dir / "test_preds.csv")])

    print("[SUCCESS] K-fold training and predictions completed.")

if __name__ == "__main__":
    main()


