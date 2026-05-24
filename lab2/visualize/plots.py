"""Word clouds and top-N bar charts."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from wordcloud import WordCloud

from config import DATA, TOP_N


def _font_path() -> str | None:
    for c in (
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\calibri.ttf",
        r"C:\Windows\Fonts\verdana.ttf",
    ):
        if Path(c).exists():
            return c
    return None


def wordcloud_png(lemmas: list[str], title: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not lemmas:
        return
    wc = WordCloud(
        width=900,
        height=500,
        background_color="white",
        font_path=_font_path(),
        collocations=False,
    ).generate(" ".join(lemmas))
    plt.figure(figsize=(9, 5))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def top10_bar(
    lemmas: list[str],
    title: str,
    out_path: Path,
    highlight: set[str] | None = None,
    n: int = TOP_N,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter(lemmas).most_common(n)
    if not counts:
        return
    labels = [w for w, _ in counts]
    values = [c for _, c in counts]
    colors = [
        "#d62728" if (highlight and w in highlight) else "#1f77b4"
        for w in labels
    ]
    plt.figure(figsize=(9, 5))
    plt.barh(range(len(labels)), values, color=colors)
    plt.yticks(range(len(labels)), labels)
    plt.gca().invert_yaxis()
    plt.title(title)
    plt.xlabel("Occurrences")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def plot_source(source: str, stack: str, week: str, lemmas: list[str], highlight: set[str] | None = None) -> None:
    base = DATA / "reports"
    wordcloud_png(
        lemmas,
        f"WordCloud — {source} / {stack} / {week}",
        base / f"wordcloud_{source}_{stack}_{week}.png",
    )
    top10_bar(
        lemmas,
        f"Top-{TOP_N} lemmas — {source} / {stack} / {week}",
        base / f"top10_{source}_{stack}_{week}.png",
        highlight=highlight,
    )
