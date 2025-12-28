import argparse, yaml, torch, numpy as np
from utils.data import make_loader
from models.fusion_model import LateFusionModel
from utils.metrics import classification_metrics, regression_metrics
@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test")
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
    if cfg['task']=="binary":
        m = classification_metrics(np.array(all_labels), np.array(all_scores), cfg['evaluation']['threshold'])
    else:
        m = regression_metrics(np.array(all_labels), np.array(all_scores))
    print("Eval on split=", args.split); print(m)
if __name__ == "__main__":
    main()
