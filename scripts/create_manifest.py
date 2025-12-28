import argparse, os, csv, glob
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio_root", required=True, help="dir with wav files")
    ap.add_argument("--out_csv", required=True)
    args = ap.parse_args()
    rows = [("audio_path","text","label","split","speaker")]
    for wav in glob.glob(os.path.join(args.audio_root, "**", "*.wav"), recursive=True):
        name = os.path.splitext(os.path.basename(wav))[0]
        rows.append((os.path.abspath(wav), "", 0, "train", name[:8]))
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    with open(args.out_csv, "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(rows)
    print("Wrote", args.out_csv, "with", len(rows)-1, "rows.")
if __name__ == "__main__":
    main()
