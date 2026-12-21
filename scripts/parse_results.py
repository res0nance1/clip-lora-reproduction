"""Collect accuracies from logs/*.log into results/repro_results.csv and print a comparison table."""
import csv, glob, os, re, statistics as st

# CLIP-LoRA paper, Table 2 (ViT-B/16): (zero-shot, 1-shot, 4-shot, 16-shot)
PAPER = {
    "eurosat":        (47.5, {1: 72.3, 4: 84.9, 16: 92.1}),
    "dtd":            (43.6, {1: 54.3, 4: 63.8, 16: 72.0}),
    "oxford_flowers": (71.4, {1: 83.2, 4: 93.7, 16: 98.0}),
    "oxford_pets":    (89.1, {1: 92.3, 4: 91.0, 16: 92.4}),
    "caltech101":     (92.9, {1: 93.7, 4: 95.2, 16: 96.4}),
    "fgvc":           (24.7, {1: 30.2, 4: 37.9, 16: 54.7}),
    "food101":        (86.1, {1: 84.3, 4: 82.7, 16: 84.2}),
    "ucf101":         (66.7, {1: 76.3, 4: 81.1, 16: 86.7}),
    "stanford_cars":  (65.3, {1: 70.1, 4: 77.4, 16: 86.3}),
    "sun397":         (62.6, {1: 70.4, 4: 72.8, 16: 76.1}),
    "imagenet":       (66.7, {1: 70.4, 4: 71.4, 16: 73.6}),
}

rows = []
for f in sorted(glob.glob("logs/*.log")):
    m = re.match(r"(.+)_(\d+)s_s(\d+)\.log$", os.path.basename(f))
    if not m:
        continue
    txt = open(f, errors="ignore").read()
    zs = re.search(r"Zero-shot CLIP's test accuracy: (\d+(?:\.\d+)?)", txt)
    fa = re.search(r"Final test accuracy: (\d+(?:\.\d+)?)", txt)
    if not fa:
        continue
    rows.append({"dataset": m[1], "shots": int(m[2]), "seed": int(m[3]),
                 "zero_shot": float(zs[1]) if zs else None, "acc": float(fa[1])})

os.makedirs("results", exist_ok=True)
with open("results/repro_results.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["dataset", "shots", "seed", "zero_shot", "acc"])
    w.writeheader(); w.writerows(rows)

print("| Dataset | Shots | Seeds | Ours (mean ± std) | Paper | Δ |")
print("|---|---|---|---|---|---|")
for (d, k) in sorted({(r["dataset"], r["shots"]) for r in rows}):
    accs = [r["acc"] for r in rows if r["dataset"] == d and r["shots"] == k]
    mean = st.mean(accs); std = st.stdev(accs) if len(accs) > 1 else 0.0
    paper = PAPER.get(d, (None, {}))[1].get(k)
    delta = f"{mean - paper:+.1f}" if paper else "–"
    print(f"| {d} | {k} | {len(accs)} | {mean:.2f} ± {std:.2f} | {paper or '–'} | {delta} |")
