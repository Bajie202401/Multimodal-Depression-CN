import argparse, yaml, torch, os, sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
import numpy as np
import pandas as pd
from utils.data import make_loader
from models.fusion_model import LateFusionModel

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", required=True, choices=["train","val","test"])
    parser.add_argument("--out_csv", required=True)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model = LateFusionModel(cfg); model.load_state_dict(ckpt['model'])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); model.to(device).eval()
    loader = make_loader(cfg['data']['manifest_csv'], args.split, cfg, shuffle=False)
    all_labels, all_scores = [], []
    for batch in loader:
        for k in batch:
            batch[k] = batch[k].to(device) if isinstance(batch[k], torch.Tensor) else batch[k]
        logits, _ = model(batch, train_mode=False)
        if cfg['task']=="binary":
            prob = torch.softmax(logits, dim=-1)[:,1]
            all_scores.extend(prob.cpu().numpy().tolist()); all_labels.extend(batch['labels'].cpu().numpy().tolist())
        else:
            pred = logits.squeeze(-1)
            all_scores.extend(pred.cpu().numpy().tolist()); all_labels.extend(batch['labels'].cpu().numpy().tolist())
    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    pd.DataFrame({"label": all_labels, "score": all_scores}).to_csv(args.out_csv, index=False)
    print(f"Saved: {args.out_csv} ({len(all_labels)} rows)")

if __name__ == "__main__":
    main()


