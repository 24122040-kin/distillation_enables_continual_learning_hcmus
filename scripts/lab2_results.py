"""Collect the Lab 2 results and turn them into the poster's two tables.

Usage::

    # 1) Copy every lab2-*.json from the Kaggle outputs into results/lab2/ (sub-folders are fine).
    # 2) Optional: fetch the KL curves of the two SDFT runs from W&B (needs `pip install wandb` and
    #    WANDB_API_KEY in the environment); they are cached in results/lab2/kl_curves.json.
    python scripts/lab2_results.py --fetch_kl
    # 3) Summary (markdown, with paired tests) + Canva replace_text operations for the two tables.
    python scripts/lab2_results.py
    # 4) Rebuild the pptx poster; it reads the same tables through poster_tables().
    python scripts/make_poster.py

Every number has a source: the evaluation JSONs written by ``src/evaluate.py`` (one per W&B run,
with every answer, so paired tests are exact) and the W&B history of ``train/kl_forward`` /
``train/kl_reverse``. A cell without a result says "chờ chạy". Lab 1 numbers (3B Science) fill the
p = 0 row and the Lab 1 rows until Lab 2 replaces them.
"""

import argparse
import glob
import json
import math
import os
import random
import shutil
from typing import Dict, List, Optional, Tuple

PENDING = "chờ chạy"
NONE = "—"
M3 = "Qwen2.5-3B-Instruct"
ENTITY_PROJECT = "baokin91ltri-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/sdft-continual-learning"

# Lab 1, 3B Science (results/summary_21-11.md): used where Lab 2 has no run of its own.
LAB1 = {"sft": 34.7, "sdft": 37.3, "teacher3b": 89.6, "teacher7b": 92.5, "base": 27.8}  # 3B Science, Lab 1
LAB1_FILES = {
    "sft": "results/b-tool2/test-sft_science_Qwen2.5-3B-Instruct_n352_s42-epoch1.json",
    "sdft": "results/b-tool2/test-sdft_science_Qwen2.5-3B-Instruct_n352_ema0.01_forward_s42-epoch1.json",
}

# Canva locators of the table cells (design DAHcxI67C_I, build of 05/12).
CANVA = {
    "t1h2": "PB82xv05FxX826tB-LBF9DFyBjBQR2vyS", "t1h3": "PB82xv05FxX826tB-LBMdBCw19gYn9BFQ",
    "t1c1": "PB82xv05FxX826tB-LBNRHC1BBmBFL9sW", "t1c2": "PB82xv05FxX826tB-LBWh8CXxRXtHBpZt",
    "t1c3": "PB82xv05FxX826tB-LBm5Ybzyq6Z407K9",
    "t2c1": "PB82xv05FxX826tB-LBBVtHs3hSsgg2RN", "t2c2": "PB82xv05FxX826tB-LB445fTQjMPzKPQt",
    "t2c3": "PB82xv05FxX826tB-LBK9B4SfptbM2lSR", "t2c4": "PB82xv05FxX826tB-LBMVXK9TSPjvFq1M",
    "h1f": "PB82xv05FxX826tB-LBMzLphXYHr3601Y",
    "ref": "PB82xv05FxX826tB-LBr79DWRWqZ9G2GK",
}
FOOTER_OLD = "Điểm yếu khác (chi phí ~11× SFT trên T4, mẹo che 3 token đầu): xem README."
FOOTER_NEW = ("Điểm yếu khác (chi phí sinh rollout ≥ 2× SFT, lợi thế ít quên mất khi dùng LoRA, test Tool chỉ 97 câu): "
              "xem README.")
# Note under the Limitation 1 table (pptx and Canva).
H1_NOTE = ("KL: trung bình 3 bước đầu → 3 bước cuối của epoch 1. Dự đoán nếu §3.1 đúng: reverse ≥ forward, "
           "và train forward làm KL_rev giảm. W&B tag lab2.")


def noise_sfx(p: str) -> str:
    return "" if p == "0" else f"_noise{p}"


def run_dir(method: str, kl: str = "forward", p: str = "0") -> str:
    """Directory / W&B name stem of a Lab 2 training run (same rule as scripts/kaggle_jobs.sh)."""
    if method == "sdft":
        return f"sdft_science_{M3}_n352_ema0.01_{kl}{noise_sfx(p)}_s42"
    return f"sft_science_{M3}_n352{noise_sfx(p)}_s42"


def find(root: str, name: str) -> Optional[str]:
    hits = glob.glob(os.path.join(root, "**", name), recursive=True)
    return sorted(hits)[0] if hits else None


def load_eval(path: Optional[str]) -> Optional[Dict]:
    if not path or not os.path.exists(path):
        return None
    d = json.load(open(path))
    return {"acc": d["metrics"]["acc"], "metrics": d["metrics"], "file": path,
            "per_id": {r["id"]: int(r["acc"] > 0) for r in d.get("records", [])}}


def collect(root: str) -> Dict[str, Optional[Dict]]:
    """Every Lab 2 evaluation the poster uses, keyed by a short name (None when missing)."""
    out = {}
    for kl in ("forward", "reverse"):
        out[f"sdft_{kl}_0"] = load_eval(find(root, f"lab2-test-{run_dir('sdft', kl)}-epoch1.json"))
    for p in ("0.5", "1"):
        out[f"sdft_forward_{p}"] = load_eval(find(root, f"lab2-test-{run_dir('sdft', 'forward', p)}-epoch1.json"))
    for p in ("0", "0.5", "1"):
        out[f"sft_{p}"] = load_eval(find(root, f"lab2-test-{run_dir('sft', p=p)}-epoch1.json"))
        for size in ("3B", "7B"):
            out[f"teacher{size}_{p}"] = load_eval(find(root, f"lab2-teacher-Qwen2.5-{size}-Instruct-science-noise{p}.json"))
    out["lab1_sft"] = load_eval(LAB1_FILES["sft"])
    out["lab1_sdft"] = load_eval(LAB1_FILES["sdft"])
    return out


# --------------------------------------------------------------------------- import from Kaggle outputs
def import_outputs(sources: List[str], root: str) -> None:
    """Copy the Lab 2 files of downloaded Kaggle outputs (folders, possibly nested) into root/<source name>/:
    evaluation JSONs, lm-eval folders prior/lab2-*, GPU logs and FAILED.txt."""
    for src in sources:
        dest = os.path.join(root, os.path.basename(os.path.normpath(src)))
        n = 0
        for path in glob.glob(os.path.join(src, "**", "*"), recursive=True):
            base = os.path.basename(path)
            if os.path.isfile(path) and (base.startswith("lab2-") and base.endswith(".json")
                                         or base.startswith("lab2_gpu") or base == "FAILED.txt"):
                os.makedirs(dest, exist_ok=True)
                shutil.copy2(path, os.path.join(dest, base))
                n += 1
            elif os.path.isdir(path) and base.startswith("lab2-") and os.path.basename(os.path.dirname(path)) == "prior":
                shutil.copytree(path, os.path.join(dest, "prior", base), dirs_exist_ok=True)
                n += 1
        print(f"imported {n} item(s) from {src} -> {dest}")


# --------------------------------------------------------------------------- KL curves (W&B)
def fetch_kl(root: str) -> None:
    """Download train/kl_forward and train/kl_reverse of the two Lab 2 SDFT runs into kl_curves.json."""
    import wandb  # only needed for this step

    api = wandb.Api()
    curves = {}
    for kl in ("forward", "reverse"):
        name = f"lab2-{run_dir('sdft', kl)}"
        runs = list(api.runs(ENTITY_PROJECT, filters={"display_name": name}))
        if not runs:
            print(f"W&B: no run named {name}")
            continue
        run = runs[-1]
        hist = [row for row in run.scan_history(keys=["_step", "train/kl_forward", "train/kl_reverse"])]
        curves[kl] = {"run_id": run.id, "url": run.url,
                      "kl_forward": [r["train/kl_forward"] for r in hist if r.get("train/kl_forward") is not None],
                      "kl_reverse": [r["train/kl_reverse"] for r in hist if r.get("train/kl_reverse") is not None]}
        print(f"W&B {name}: {run.id}, {len(hist)} steps")
    os.makedirs(root, exist_ok=True)
    json.dump(curves, open(os.path.join(root, "kl_curves.json"), "w"), indent=1)


def kl_from_logs(root: str) -> Dict:
    """Per-step KL of the *trained* direction, from the "[ep 1 step k/22] kl=..." lines of lab2_gpu*.log
    (a chain log holds one SDFT run, named in its "View run lab2-sdft_..." line)."""
    import re

    out = {}
    for path in glob.glob(os.path.join(root, "**", "lab2_gpu*.log"), recursive=True):
        text = open(path, errors="replace").read()
        for kl_mode in ("forward", "reverse"):
            name = f"lab2-{run_dir('sdft', kl_mode)}"
            if f"View run {name} " not in text and f"Syncing run {name}\n" not in text:
                continue
            vals = [float(v) for v in re.findall(r"^\[ep 1 step \d+/\d+\] kl=([0-9.]+)", text, re.M)]
            if vals:
                out.setdefault(kl_mode, {})[f"kl_{kl_mode}"] = vals
    return out


def kl_from_csv(root: str) -> Dict:
    """Per-step KL exported from W&B panels (⋯ → Export → CSV). A column named
    '<run name> - train/kl_<dir>' (not __MIN/__MAX) fills that run's curve."""
    import csv

    out = {}
    for path in glob.glob(os.path.join(root, "**", "*.csv"), recursive=True):
        rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
        if not rows:
            continue
        for col in rows[0]:
            for kl_mode in ("forward", "reverse"):
                for metric in ("kl_forward", "kl_reverse"):
                    if col.strip() == f"lab2-{run_dir('sdft', kl_mode)} - train/{metric}":
                        vals = [float(r[col]) for r in rows if r.get(col) not in (None, "")]
                        if vals:
                            out.setdefault(kl_mode, {})[metric] = vals
    return out


def load_kl(root: str) -> Dict:
    """KL curves of the two SDFT runs: kl_curves.json (W&B API) first, then W&B CSV exports, then the logs."""
    path = os.path.join(root, "kl_curves.json")
    curves = json.load(open(path)) if os.path.exists(path) else {}
    for extra in (kl_from_csv(root), kl_from_logs(root)):
        for kl_mode, metrics in extra.items():
            for metric, vals in metrics.items():
                curves.setdefault(kl_mode, {}).setdefault(metric, vals)
    return curves


def first_last(values: List[float], k: int = 3) -> str:
    """Mean of the first k and last k optimizer steps, e.g. '0.27 → 0.12'."""
    if not values:
        return PENDING
    a = sum(values[:k]) / len(values[:k])
    b = sum(values[-k:]) / len(values[-k:])
    return f"{a:.2f}→{b:.2f}"


# --------------------------------------------------------------------------- paired tests
def paired(a: Optional[Dict], b: Optional[Dict], n_boot: int = 5000) -> Optional[Tuple[float, float, float, float, int]]:
    """b − a on the questions both answered: difference (pp), bootstrap 95% CI, exact McNemar p, n."""
    if not a or not b:
        return None
    ids = sorted(set(a["per_id"]) & set(b["per_id"]))
    if not ids:
        return None
    x, y = a["per_id"], b["per_id"]
    only_b = sum(1 for i in ids if y[i] and not x[i])
    only_a = sum(1 for i in ids if x[i] and not y[i])
    n, k = only_a + only_b, min(only_a, only_b)
    p = min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1.0
    rng = random.Random(0)
    diffs = sorted(100.0 * sum(y[i] - x[i] for i in s) / len(ids)
                   for s in ([rng.choice(ids) for _ in ids] for _ in range(n_boot)))
    d = 100.0 * sum(y[i] - x[i] for i in ids) / len(ids)
    return d, diffs[int(0.025 * n_boot)], diffs[int(0.975 * n_boot) - 1], p, len(ids)


# --------------------------------------------------------------------------- poster tables
def cell(r: Optional[Dict], fallback: Optional[float] = None) -> str:
    if r is not None:
        return f"{r['acc']:.1f}"
    return f"{fallback:.1f}" if fallback is not None else PENDING


def poster_tables(root: str = "results/lab2") -> Tuple[List[List[str]], List[List[str]]]:
    """(H1 table, H2 table) as rows of strings, header row first, for make_poster.py and Canva."""
    r, kl = collect(root), load_kl(root)
    h1 = [["Run (352 mẫu, seed 42)", "Acc test", "KL_fwd", "KL_rev"],
          ["SDFT forward (Lab 1)", cell(None, LAB1["sdft"]), NONE, NONE]]
    for kl_mode in ("forward", "reverse"):
        c = kl.get(kl_mode, {})
        h1.append([f"SDFT {kl_mode} (Lab 2)", cell(r[f"sdft_{kl_mode}_0"]),
                   first_last(c.get("kl_forward", [])), first_last(c.get("kl_reverse", []))])
    h1.append([f"SFT ({'Lab 2' if r['sft_0'] else 'Lab 1'})", cell(r["sft_0"], LAB1["sft"]), NONE, NONE])

    h2 = [["p (demo bị tráo)", "Teacher 3B", "Teacher 7B", "SFT", "SDFT"]]
    for p in ("0", "0.5", "1"):
        lab1 = p == "0"
        h2.append([p,
                   cell(r[f"teacher3B_{p}"], LAB1["teacher3b"] if lab1 else None),
                   cell(r[f"teacher7B_{p}"], LAB1["teacher7b"] if lab1 else None),
                   cell(r[f"sft_{p}"], LAB1["sft"] if lab1 else None),
                   # p = 0: SFT and SDFT from the same lab, so their gap is a paired one (Lab 1 has both).
                   cell(r["sdft_forward_0"] if r["sft_0"] else None, LAB1["sdft"]) if lab1
                   else cell(r[f"sdft_forward_{p}"])])
    return h1, h2


def sign(v: float) -> str:
    return f"{v:+.1f}".replace("-", "−")


def h1_note(root: str = "results/lab2") -> str:
    """Line under the Limitation 1 table: the measured result once both SDFT runs exist, else the prediction."""
    r, kl = collect(root), load_kl(root)
    t = paired(r["sdft_forward_0"], r["sdft_reverse_0"])
    if not t:
        return H1_NOTE
    noise = paired(r["lab1_sdft"], r["sdft_forward_0"])
    note = f"Kết quả: reverse − forward = {t[0]:+.1f} pp (p = {t[3]:.2f})"
    if noise:
        note += f"; chạy lại forward cùng cấu hình lệch {sign(noise[0])} pp"
    note += "."
    # A training instability: a step whose trained-direction KL exceeds 3x the median of the run.
    for mode in ("reverse", "forward"):
        vals = kl.get(mode, {}).get(f"kl_{mode}", [])
        if len(vals) >= 5:
            med = sorted(vals)[len(vals) // 2]
            spikes = [i + 1 for i, v in enumerate(vals) if v > 3 * med]
            if spikes:
                note += (f" {mode.capitalize()} mất ổn định ở bước {spikes[0]}–{spikes[-1]} "
                         f"(KL ×{max(vals) / med:.0f}).")
    return note + " KL: TB 3 bước đầu → 3 bước cuối."


H2_NOTE = "Kết quả: chờ chạy (lab2_e5)."


def fmt_p(p: float) -> str:
    return f"{p:.3f}" if p < 0.01 else f"{p:.2f}"


def h2_note(root: str = "results/lab2") -> str:
    """Line under the Limitation 2 table: what the swapped-demonstration runs show (Lab 1 runs are p = 0)."""
    r = collect(root)
    sd0, sf0, sd5, sd1, sf1 = r["lab1_sdft"], r["lab1_sft"], r["sdft_forward_0.5"], r["sdft_forward_1"], r["sft_1"]
    gap, drop = paired(sf1, sd1), paired(sd0, sd1)
    if not (gap and drop and sf0):
        return H2_NOTE
    chain = " → ".join(f"{e['acc']:.1f}" for e in (sd0, sd5, sd1) if e)
    return (f"Kết quả: SDFT giảm theo teacher ({chain}; {sign(drop[0])} pp, p = {fmt_p(drop[3])}). Dự đoán "
            f"“SDFT − SFT co lại” [[bị bác]]: SFT học thẳng demo sai nên tụt mạnh hơn ({sf1['acc']:.1f}, dưới base "
            f"{LAB1['base']:.1f}), khoảng cách [[{sign(gap[0])} pp]] (p = {fmt_p(gap[3])}). Tráo demo hỏng cả teacher "
            "lẫn nhãn SFT; cần thêm thí nghiệm teacher yếu, demo đúng.")


def canva_ops(h1: List[List[str]], h2: List[List[str]], note: str = H1_NOTE) -> List[Dict]:
    """replace_text operations for the Canva poster: one multi-line text per table column."""
    ops = [{"type": "find_and_replace_text", "locator_id": CANVA["ref"], "find_text": FOOTER_OLD,
            "replace_text": FOOTER_NEW},
           {"type": "replace_text", "locator_id": CANVA["h1f"], "text": note},
           {"type": "replace_text", "locator_id": CANVA["t1h2"], "text": h1[0][2]},
           {"type": "replace_text", "locator_id": CANVA["t1h3"], "text": h1[0][3]}]
    for j in (1, 2, 3):
        ops.append({"type": "replace_text", "locator_id": CANVA[f"t1c{j}"], "text": "\n".join(row[j] for row in h1[1:])})
    for j in (1, 2, 3, 4):
        ops.append({"type": "replace_text", "locator_id": CANVA[f"t2c{j}"], "text": "\n".join(row[j] for row in h2[1:])})
    return ops


# --------------------------------------------------------------------------- report
def md_table(rows: List[List[str]]) -> List[str]:
    out = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
    return out + ["| " + " | ".join(row) + " |" for row in rows[1:]]


def report(root: str) -> str:
    r = collect(root)
    h1, h2 = poster_tables(root)
    lines = ["# Lab 2 results (generated by scripts/lab2_results.py)", "",
             "## Files found", ""]
    for k, v in r.items():
        lines.append(f"- `{k}`: " + (f"{v['acc']:.1f} %, n = {v['metrics']['n']}, `{v['file']}`" if v else "missing"))
    lines += ["", "## Poster table, Limitation 1", ""] + md_table(h1) + ["", h1_note(root)]
    lines += ["", "## Poster table, Limitation 2", ""] + md_table(h2) + ["", h2_note(root).replace("[[", "**").replace("]]", "**")]

    teach = [(k, v["metrics"]) for k, v in r.items() if k.startswith("teacher") and v]
    if teach:
        lines += ["", "## Teacher accuracy split by clean / swapped demonstration (val)", "",
                  "| Teacher, p | acc | acc_clean | acc_corrupted | n_corrupted / n |", "|---|---|---|---|---|"]
        for k, m in teach:
            f = lambda key: f"{m[key]:.1f}" if key in m else NONE  # noqa: E731
            lines.append(f"| {k} | {m['acc']:.1f} | {f('acc_clean')} | {f('acc_corrupted')} | "
                         f"{m.get('n_corrupted', 0)} / {m['n']} |")

    comps = [
        ("L1: SDFT reverse − SDFT forward (Lab 2)", "sdft_forward_0", "sdft_reverse_0"),
        ("L1: SDFT forward, Lab 2 − Lab 1 (same config: run-to-run noise)", "lab1_sdft", "sdft_forward_0"),
        ("L1: SDFT reverse (Lab 2) − SFT (Lab 1)", "lab1_sft", "sdft_reverse_0"),
        ("L2: SDFT − SFT, p = 0 (Lab 1)", "lab1_sft", "lab1_sdft"),
        ("L2: SDFT − SFT, p = 0.5", "sft_0.5", "sdft_forward_0.5"),
        ("L2: SDFT − SFT, p = 1", "sft_1", "sdft_forward_1"),
        ("L2: SDFT p = 1 − SDFT p = 0 (Lab 1)", "lab1_sdft", "sdft_forward_1"),
        ("L2: SFT p = 1 − SFT p = 0 (Lab 1)", "lab1_sft", "sft_1"),
    ]
    lines += ["", "## Paired tests on the 507 test questions (B − A)", "",
              "| Comparison | Δ (pp) | Bootstrap 95% CI | McNemar p | n |", "|---|---|---|---|---|"]
    for title, a, b in comps:
        t = paired(r.get(a), r.get(b))
        lines.append(f"| {title} | " + (f"{t[0]:+.1f} | [{t[1]:+.1f}, {t[2]:+.1f}] | {t[3]:.3f} | {t[4]} |"
                                         if t else f"{PENDING} | | | |"))
    kl = load_kl(root)
    if kl:
        lines += ["", "## KL curves (W&B)", ""]
        for mode, c in kl.items():
            n = max(len(c.get("kl_forward", [])), len(c.get("kl_reverse", [])))
            src = f"run `{c['run_id']}`" if c.get("run_id") else "from the chain log"
            lines.append(f"- SDFT {mode} ({src}): KL_fwd {first_last(c.get('kl_forward', []))}, "
                         f"KL_rev {first_last(c.get('kl_reverse', []))} ({n} steps)")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", default="results/lab2")
    ap.add_argument("--import_from", nargs="*", default=[], metavar="DIR",
                    help="Downloaded Kaggle output folders to copy the Lab 2 files from (unzipped)")
    ap.add_argument("--fetch_kl", action="store_true", help="Download the KL curves from W&B first")
    ap.add_argument("--canva_out", default="presentation/poster/canva_lab2_ops.json")
    args = ap.parse_args()
    if args.import_from:
        import_outputs(args.import_from, args.dir)
    if args.fetch_kl:
        fetch_kl(args.dir)
    text = report(args.dir)
    os.makedirs(args.dir, exist_ok=True)
    open(os.path.join(args.dir, "summary_lab2.md"), "w").write(text)
    print(text)
    h1, h2 = poster_tables(args.dir)
    os.makedirs(os.path.dirname(args.canva_out), exist_ok=True)
    json.dump(canva_ops(h1, h2, h1_note(args.dir)), open(args.canva_out, "w"), ensure_ascii=False, indent=1)
    print(f"wrote {args.dir}/summary_lab2.md and {args.canva_out}")


if __name__ == "__main__":
    main()
