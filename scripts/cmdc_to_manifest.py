import argparse, os, csv, glob, os.path as osp, pandas as pd, yaml
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mapping_yaml", default="scripts/cmdc_mapping.yaml")
    ap.add_argument("--labels_csv", default=None)
    ap.add_argument("--audio_root", default=None)
    ap.add_argument("--out_csv", default=None)
    args = ap.parse_args()
    with open(args.mapping_yaml, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    labels_csv = args.labels_csv or cfg.get("labels_csv")
    audio_root = args.audio_root or cfg.get("audio_root")
    out_csv = args.out_csv or cfg.get("out_csv", "data/cmdc_manifest.csv")
    columns = cfg["columns"]
    assert osp.exists(labels_csv), f"labels_csv not found: {labels_csv}"
    assert osp.exists(audio_root), f"audio_root not found: {audio_root}"
    df = pd.read_csv(labels_csv)
    def get_col(k):
        col = columns.get(k, "")
        return col if (col and col in df.columns) else None
    col_filename, col_text, col_label, col_split, col_speaker = map(get_col, ["filename","text","label","split","speaker"])
    rows = [("audio_path","text","label","split","speaker")]
    for _, r in df.iterrows():
        fname = str(r[col_filename]) if col_filename else None
        if not fname: continue
        wav_path = osp.join(audio_root, fname if fname.lower().endswith(".wav") else fname + ".wav")
        if not osp.exists(wav_path):
            cand = glob.glob(osp.join(audio_root, "**", osp.basename(wav_path)), recursive=True)
            wav_path = cand[0] if cand else None
        if wav_path is None: continue
        text = str(r[col_text]) if col_text and pd.notna(r[col_text]) else ""
        label = r[col_label] if col_label and pd.notna(r[col_label]) else 0
        try: label = int(label)
        except Exception:
            try: label = float(label)
            except Exception: label = 0
        if col_split and pd.notna(r[col_split]): split = str(r[col_split]).strip().lower()
        else: split = "train"
        if split not in ("train","val","test"): split = "train"
        speaker = str(r[col_speaker]) if col_speaker and pd.notna(r[col_speaker]) else osp.splitext(osp.basename(wav_path))[0][:8]
        rows.append((osp.abspath(wav_path), text, label, split, speaker))
    os.makedirs(osp.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(rows)
    print(f"Wrote manifest: {out_csv} (n={len(rows)-1})")
if __name__ == "__main__":
    main()
