"""Word cloud and time series charts. Cyrillic fonts auto-detected on Windows."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from wordcloud import WordCloud


def _find_cyrillic_font() -> str | None:
    for path in ("C:/Windows/Fonts/arial.ttf",
                  "C:/Windows/Fonts/calibri.ttf",
                  "C:/Windows/Fonts/times.ttf"):
        if Path(path).exists():
            return path
    return None


def plot_wordcloud(word_freqs: dict[str, int], output_path: Path,
                    title: str = "Хмара слів") -> None:
    if not word_freqs:
        print("  [skip]   empty frequencies for wordcloud")
        return
    wc = WordCloud(
        width=1200, height=600, background_color="white",
        font_path=_find_cyrillic_font(), max_words=100, colormap="viridis",
    ).generate_from_frequencies(word_freqs)
    plt.figure(figsize=(14, 7))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.title(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  [ok]     wordcloud {output_path.name}")


def plot_line_chart(x_labels: list[str], y: list[int], output_path: Path,
                     title: str, ylabel: str = "Сума частот") -> None:
    plt.figure(figsize=(14, 5))
    plt.plot(range(len(y)), y, marker="o", linewidth=2, color="#1f77b4")
    plt.xticks(range(len(x_labels)), x_labels, rotation=70, fontsize=8)
    plt.ylabel(ylabel)
    plt.xlabel("Слот спостереження (день, час)")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  [ok]     line chart {output_path.name}")


def plot_trend_forecast(observed: np.ndarray, trend: np.ndarray,
                         forecast: np.ndarray, output_path: Path,
                         title: str, r2: float | None = None) -> None:
    n_obs = len(observed)
    t_obs = np.arange(n_obs)
    t_full = np.arange(len(forecast))

    plt.figure(figsize=(14, 6))
    plt.plot(t_obs, observed, "o-", label="Спостереження", color="#1f77b4", markersize=5)
    plt.plot(t_obs, trend, "--", label="Тренд МНК", color="#ff7f0e", linewidth=2)
    plt.plot(t_full[n_obs:], forecast[n_obs:], ":", label="Прогноз",
              color="#d62728", linewidth=2)
    plt.axvline(x=n_obs - 0.5, color="gray", linestyle=":", alpha=0.6,
                 label="Межа спостереження")
    plt.xlabel("Часовий індекс t")
    plt.ylabel("Значення")
    plt.title(title if r2 is None else f"{title}  (R² = {r2:.3f})")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  [ok]     trend+forecast {output_path.name}")


def plot_top3_trends(series_dict: dict[str, dict], output_path: Path) -> None:
    plt.figure(figsize=(14, 7))
    colors = ["#1f77b4", "#2ca02c", "#d62728"]

    for (term, data), color in zip(series_dict.items(), colors):
        observed = data["observed"]
        n_obs = len(observed)
        t_obs = np.arange(n_obs)
        t_forecast = np.arange(n_obs, len(data["forecast"]))
        plt.plot(t_obs, observed, "o-", color=color,
                  label=f'"{term}" (R²={data["r2"]:.3f})', markersize=6)
        plt.plot(t_obs, data["trend"], "--", color=color, alpha=0.6)
        plt.plot(t_forecast, data["forecast"][n_obs:], ":", color=color, linewidth=2)

    n_obs_all = len(next(iter(series_dict.values()))["observed"])
    plt.axvline(x=n_obs_all - 0.5, color="gray", linestyle=":", alpha=0.6)
    plt.xlabel("День (1..7 спостереження, 8..14 прогноз)")
    plt.ylabel("Денна сума частот")
    plt.title("Тренд і прогноз для топ-3 термінів за період моніторингу (бонус ***)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  [ok]     top-3 trends {output_path.name}")
