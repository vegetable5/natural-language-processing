"""Topic-drift analysis between week 1 and week 2."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from config import DATA, TOP_N
from analysis.frequency import top_n


@dataclass
class DriftReport:
    source: str
    stack: str
    week1_top: list[tuple[str, int]]
    week2_top: list[tuple[str, int]]
    jaccard: float
    persistent: list[str]
    emerged: list[str]
    faded: list[str]
    week1_total: int
    week2_total: int


def jaccard(a: set[str], b: set[str]) -> float:
    union = a | b
    return (len(a & b) / len(union)) if union else 0.0


def compute_drift(
    source: str,
    stack: str,
    week1_lemmas: list[str],
    week2_lemmas: list[str],
    n: int = TOP_N,
) -> DriftReport:
    w1_top = top_n(week1_lemmas, n)
    w2_top = top_n(week2_lemmas, n)
    set1 = {w for w, _ in w1_top}
    set2 = {w for w, _ in w2_top}
    return DriftReport(
        source=source,
        stack=stack,
        week1_top=w1_top,
        week2_top=w2_top,
        jaccard=jaccard(set1, set2),
        persistent=sorted(set1 & set2),
        emerged=sorted(set2 - set1),
        faded=sorted(set1 - set2),
        week1_total=len(week1_lemmas),
        week2_total=len(week2_lemmas),
    )


def save_drift_csv(report: DriftReport, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section", "field", "value"])
        w.writerow(["meta", "source", report.source])
        w.writerow(["meta", "stack", report.stack])
        w.writerow(["meta", "jaccard", f"{report.jaccard:.4f}"])
        w.writerow(["meta", "week1_total_lemmas", report.week1_total])
        w.writerow(["meta", "week2_total_lemmas", report.week2_total])
        w.writerow([])
        w.writerow(["section", "rank", "lemma", "count"])
        for i, (lemma, c) in enumerate(report.week1_top, 1):
            w.writerow(["week1_top", i, lemma, c])
        for i, (lemma, c) in enumerate(report.week2_top, 1):
            w.writerow(["week2_top", i, lemma, c])
        w.writerow([])
        w.writerow(["dynamics", "category", "lemma"])
        for lemma in report.persistent:
            w.writerow(["dynamics", "persistent", lemma])
        for lemma in report.emerged:
            w.writerow(["dynamics", "emerged_week2", lemma])
        for lemma in report.faded:
            w.writerow(["dynamics", "faded_after_week1", lemma])


def save_top_csv(source: str, stack: str, week: str, top: list[tuple[str, int]]) -> Path:
    out = DATA / "reports" / f"top10_{source}_{stack}_{week}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "lemma", "count"])
        for i, (lemma, c) in enumerate(top, 1):
            w.writerow([i, lemma, c])
    return out


def save_drift_text(reports: list[DriftReport], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    lines.append("Аналіз трансформації тематики новин за два тижні")
    lines.append("=" * 60)
    for r in reports:
        lines.append("")
        lines.append(f"Видання: {r.source}, стек: {r.stack}")
        lines.append(f"  Лем у тиждні 1: {r.week1_total}, у тиждні 2: {r.week2_total}")
        lines.append(f"  Jaccard top-{len(r.week1_top)} = {r.jaccard:.3f}")
        lines.append(f"  Стабільні теми ({len(r.persistent)}): {', '.join(r.persistent) or '—'}")
        lines.append(f"  Нові теми у тиждні 2 ({len(r.emerged)}): {', '.join(r.emerged) or '—'}")
        lines.append(f"  Зниклі після тиждня 1 ({len(r.faded)}): {', '.join(r.faded) or '—'}")
    path.write_text("\n".join(lines), encoding="utf-8")
