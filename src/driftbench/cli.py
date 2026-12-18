"""Command line: download data, run the benchmark, write table + plot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .data import build_stream, download
from .stream import run_stream

STRATEGIES = ["static", "continual", "ddm", "eddm", "page_hinkley"]


def _rolling(values: np.ndarray, width: int) -> np.ndarray:
    kernel = np.ones(width) / width
    return np.convolve(values, kernel, mode="valid")


def _aggregate(rows: list[dict]) -> dict:
    out = {"strategy": rows[0]["strategy"], "seeds": len(rows)}
    for key in rows[0]:
        if key == "strategy":
            continue
        vals = [r[key] for r in rows if r[key] is not None]
        out[key + "_mean"] = float(np.mean(vals)) if vals else None
        out[key + "_std"] = float(np.std(vals)) if vals else None
        if key == "detection_delay":
            out["detected_runs"] = len(vals)
    return out


def _markdown(table: list[dict]) -> str:
    def cell(row, key, pct=False, digits=0):
        mean, std = row[key + "_mean"], row[key + "_std"]
        if mean is None:
            return "-"
        if pct:
            return f"{100 * mean:.2f} ± {100 * std:.2f}"
        return f"{mean:.{digits}f} ± {std:.{digits}f}"

    lines = [
        "| Strategy | Accuracy % | Before change % | After change % | "
        "False alarms | Detection delay (samples) | Detected | Labels used for updates |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in table:
        has_detector = row["strategy"] not in ("static", "continual")
        lines.append(
            "| {s} | {a} | {b} | {c} | {fa} | {d} | {n} | {u} |".format(
                s=row["strategy"],
                a=cell(row, "accuracy", pct=True),
                b=cell(row, "accuracy_before", pct=True),
                c=cell(row, "accuracy_after", pct=True),
                fa=cell(row, "false_alarms", digits=1) if has_detector else "-",
                d=cell(row, "detection_delay") if has_detector else "-",
                n=f"{row['detected_runs']}/{row['seeds']}" if has_detector else "-",
                u=cell(row, "model_updates"),
            )
        )
    return "\n".join(lines) + "\n"


COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]


def _plot(runs: dict, warmup: int, change_point: int, path: Path) -> None:
    """Write the rolling error curves as a small dependency-free SVG."""
    width, step = 1000, 500
    w, h, left, right, top, bottom = 900, 380, 60, 15, 50, 70
    total = warmup + len(next(iter(runs.values())).errors)
    curves = {n: _rolling(r.errors.astype(float), width)[::step] for n, r in runs.items()}
    y_max = max(c.max() for c in curves.values()) * 1.05

    def px(pos: float) -> float:
        return left + (w - left - right) * pos / total

    def py(val: float) -> float:
        return top + (h - top - bottom) * (1 - val / y_max)

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        'font-family="sans-serif" font-size="12">',
        f'<rect width="{w}" height="{h}" fill="white"/>',
        f'<text x="{w / 2}" y="18" text-anchor="middle" font-size="14">Prequential '
        "error on NSL-KDD: KDDTrain+ followed by KDDTest+ (seed 0)</text>",
    ]
    for i in range(6):
        val = y_max * i / 5
        out.append(f'<line x1="{left}" x2="{w - right}" y1="{py(val):.1f}" '
                   f'y2="{py(val):.1f}" stroke="#ddd"/>')
        out.append(f'<text x="{left - 6}" y="{py(val) + 4:.1f}" '
                   f'text-anchor="end">{val:.2f}</text>')
    for pos in range(0, total, 20000):
        out.append(f'<text x="{px(pos):.1f}" y="{h - bottom + 32}" '
                   f'text-anchor="middle">{pos}</text>')
    out.append(f'<line x1="{px(change_point):.1f}" x2="{px(change_point):.1f}" '
               f'y1="{top}" y2="{h - bottom}" stroke="black" stroke-dasharray="5 4"/>')
    out.append(f'<text x="{px(change_point) - 5:.1f}" y="{top + 12}" '
               'text-anchor="end">KDDTest+ starts</text>')
    for i, (name, curve) in enumerate(curves.items()):
        color = COLORS[i % len(COLORS)]
        points = " ".join(
            f"{px(warmup + width + j * step):.1f},{py(v):.1f}" for j, v in enumerate(curve))
        out.append(f'<polyline points="{points}" fill="none" stroke="{color}" '
                   'stroke-width="1.5"/>')
        for alarm in runs[name].alarms:
            x, y = px(alarm), h - bottom + 6
            out.append(f'<path d="M{x:.1f} {y} l-4 8 h8 z" fill="{color}"/>')
        lx = left + 10 + i * 150
        out.append(f'<line x1="{lx}" x2="{lx + 22}" y1="34" y2="34" stroke="{color}" '
                   'stroke-width="2"/>')
        out.append(f'<text x="{lx + 28}" y="38">{name}</text>')
    out.append(f'<text x="{w / 2}" y="{h - 8}" text-anchor="middle">stream position '
               "(samples); triangles = drift alarms</text>")
    out.append(f'<text transform="translate(14 {h / 2}) rotate(-90)" '
               f'text-anchor="middle">error rate (rolling {width})</text>')
    out.append("</svg>")
    path.write_text("\n".join(out) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--max-train", type=int, default=None,
                        help="use only this many KDDTrain+ rows (faster)")
    parser.add_argument("--warmup", type=int, default=5000)
    args = parser.parse_args(argv)

    download(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    per_strategy: dict[str, list[dict]] = {s: [] for s in STRATEGIES}
    first_seed_runs = {}
    change_point = 0
    for seed in range(args.seeds):
        x, y, change_point = build_stream(args.data_dir, seed, args.max_train)
        for strategy in STRATEGIES:
            run = run_stream(x, y, strategy, warmup=args.warmup, seed=seed)
            per_strategy[strategy].append(run.summary(args.warmup, change_point))
            if seed == 0:
                first_seed_runs[strategy] = run
        print(f"seed {seed} done")

    table = [_aggregate(per_strategy[s]) for s in STRATEGIES]
    markdown = _markdown(table)
    (out_dir / "results.json").write_text(
        json.dumps({"table": table, "per_seed": per_strategy}, indent=2) + "\n")
    (out_dir / "results.md").write_text(markdown)
    _plot(first_seed_runs, args.warmup, change_point, out_dir / "error_curve.svg")
    print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
