"""Training analytics: history aggregation and Matplotlib (Agg) charts in pygame."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pygame
from matplotlib import rcParams
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

from .components import Button, draw_panel, draw_progress_bar, draw_text, format_float, format_int, truncate_text
from .i18n import get_language, shape_text, t
from .theme import COLORS, WINDOW_HEIGHT, WINDOW_WIDTH, get_font

# Matplotlib renders off-screen into RGB buffers; no GUI backend or internet is used.
rcParams["font.family"] = "DejaVu Sans"
rcParams["axes.unicode_minus"] = False

MODAL_RECT = pygame.Rect(40, 30, 1280, 780)
RANGE_OPTIONS: Tuple[Tuple[str, str], ...] = (
    ("all", "All"),
    ("half", "Last 50%"),
    ("quarter", "Last 25%"),
)
RANGE_LABELS: Dict[str, str] = dict(RANGE_OPTIONS)
CHART_KEYS: Tuple[str, ...] = ("scores", "rolling", "best", "survival", "epsilon", "segments")

MPL = {
    "bg": "#0F1623",
    "axes_bg": "#101927",
    "grid": "#1E2C42",
    "spine": "#2A3B55",
    "title": "#E6EDF7",
    "tick": "#8A9BB4",
    "legend": "#A9B8CC",
    "sky": "#38BDF8",
    "teal": "#2DD4BF",
    "amber": "#FBBF24",
    "violet": "#A78BFA",
    "coral": "#FB7185",
    "slate": "#94A3B8",
}


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SegmentSummary:
    index: int
    start_episode: int
    end_episode: int
    episodes: int
    avg_score: float
    best_score: int


@dataclass
class AnalyticsData:
    range_key: str
    total_records_available: int
    range_start_index: int
    episodes: np.ndarray
    scores: np.ndarray
    steps: np.ndarray
    epsilons: np.ndarray
    window: int
    rolling_x: np.ndarray
    rolling_avg: np.ndarray
    rolling_best: np.ndarray
    cumulative_best: np.ndarray
    rolling_steps: np.ndarray
    segments: List[SegmentSummary]
    kpi_episodes: int
    kpi_avg_score: float
    kpi_best_score: int
    kpi_avg_survival: float
    kpi_final_epsilon: float
    mean_score: float

    @property
    def count(self) -> int:
        return int(self.episodes.shape[0])


def _num(record: Dict[str, Any], key: str, default: float = 0.0) -> float:
    value = record.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return float(default)
    return float(value)


def _window_for(n: int) -> int:
    if n <= 1:
        return max(1, n)
    return int(min(50, max(2, n // 10), n))


def _rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    if values.size == 0:
        return np.zeros(0, dtype=np.float64)
    if window <= 1:
        return values.astype(np.float64)
    kernel = np.ones(window, dtype=np.float64) / window
    return np.convolve(values.astype(np.float64), kernel, mode="valid")


def _rolling_max(values: np.ndarray, window: int) -> np.ndarray:
    if values.size == 0:
        return np.zeros(0, dtype=np.float64)
    if window <= 1:
        return values.astype(np.float64)
    windows = np.lib.stride_tricks.sliding_window_view(values, window)
    return windows.max(axis=1).astype(np.float64)


def compute_analytics(records: Sequence[Dict[str, Any]], range_key: str = "all") -> AnalyticsData:
    """Aggregate raw history records into chart series and KPI values.

    ``range_key`` selects all records, the last 50% or the last 25% so that
    different periods of training can be compared interactively.
    """
    clean = [record for record in records if isinstance(record, dict)]
    total = len(clean)
    if range_key == "quarter":
        start = total - max(1, total // 4) if total else 0
    elif range_key == "half":
        start = total // 2
    else:
        start = 0
    selected = clean[start:]
    n = len(selected)

    if n:
        episodes = np.asarray(
            [int(_num(record, "episode", start + index + 1)) for index, record in enumerate(selected)],
            dtype=np.int64,
        )
        scores = np.asarray([_num(record, "score") for record in selected], dtype=np.float64)
        steps = np.asarray([_num(record, "steps") for record in selected], dtype=np.float64)
        epsilons = np.asarray([_num(record, "epsilon") for record in selected], dtype=np.float64)
    else:
        episodes = np.zeros(0, dtype=np.int64)
        scores = np.zeros(0)
        steps = np.zeros(0)
        epsilons = np.zeros(0)

    window = _window_for(n)
    if n:
        rolling_x = episodes[window - 1 :]
        rolling_avg = _rolling_mean(scores, window)
        rolling_best = _rolling_max(scores, window)
        rolling_steps = _rolling_mean(steps, window)
        cumulative_best = np.maximum.accumulate(scores)
    else:
        rolling_x = np.zeros(0, dtype=np.int64)
        rolling_avg = np.zeros(0)
        rolling_best = np.zeros(0)
        rolling_steps = np.zeros(0)
        cumulative_best = np.zeros(0)

    segments: List[SegmentSummary] = []
    if n:
        segment_count = min(8, n)
        edges = np.linspace(0, n, segment_count + 1).astype(int)
        for index in range(segment_count):
            a, b = int(edges[index]), int(edges[index + 1])
            if b <= a:
                continue
            chunk = scores[a:b]
            segments.append(
                SegmentSummary(
                    index=index + 1,
                    start_episode=int(episodes[a]),
                    end_episode=int(episodes[b - 1]),
                    episodes=b - a,
                    avg_score=float(chunk.mean()),
                    best_score=int(chunk.max()),
                )
            )

    avg_score = float(scores.mean()) if n else 0.0
    return AnalyticsData(
        range_key=range_key,
        total_records_available=total,
        range_start_index=start,
        episodes=episodes,
        scores=scores,
        steps=steps,
        epsilons=epsilons,
        window=window,
        rolling_x=rolling_x,
        rolling_avg=rolling_avg,
        rolling_best=rolling_best,
        cumulative_best=cumulative_best,
        rolling_steps=rolling_steps,
        segments=segments,
        kpi_episodes=n,
        kpi_avg_score=avg_score,
        kpi_best_score=int(scores.max()) if n else 0,
        kpi_avg_survival=float(steps.mean()) if n else 0.0,
        kpi_final_epsilon=float(epsilons[-1]) if n else 0.0,
        mean_score=avg_score,
    )


# --------------------------------------------------------------------------- #
# Matplotlib chart rendering
# --------------------------------------------------------------------------- #
def _new_chart(data: AnalyticsData, title: str, width: int, height: int, dpi: int = 100):
    # Persian text needs a Persian-capable font; shaping already produced
    # presentation forms in visual order before Matplotlib draws the string.
    rcParams["font.family"] = "Tahoma" if get_language() == "fa" else "DejaVu Sans"
    figure = Figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor=MPL["bg"])
    canvas = FigureCanvasAgg(figure)
    axes = figure.add_subplot(111)
    axes.set_facecolor(MPL["axes_bg"])
    axes.set_title(shape_text(title), loc="left", fontsize=9.2, fontweight="bold", color=MPL["title"], pad=7)
    axes.tick_params(axis="both", colors=MPL["tick"], labelsize=7.0, length=0, pad=3)
    axes.spines["top"].set_visible(False)
    axes.spines["right"].set_visible(False)
    axes.spines["left"].set_color(MPL["spine"])
    axes.spines["bottom"].set_color(MPL["spine"])
    axes.spines["left"].set_linewidth(0.8)
    axes.spines["bottom"].set_linewidth(0.8)
    axes.grid(True, axis="y", color=MPL["grid"], linewidth=0.7, alpha=0.9)
    axes.set_axisbelow(True)
    axes.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    axes.yaxis.set_major_locator(MaxNLocator(nbins=4))
    axes.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    figure.subplots_adjust(left=0.078, right=0.982, top=0.80, bottom=0.21)
    return figure, canvas, axes


def _legend(axes, **kwargs: Any) -> None:
    options = dict(
        fontsize=6.8,
        frameon=False,
        labelcolor=MPL["legend"],
        loc="upper left",
        handlelength=1.5,
        borderaxespad=0.15,
        columnspacing=1.0,
    )
    options.update(kwargs)
    legend = axes.legend(**options)
    if legend is not None:
        legend.set_zorder(5)


def _headroom(axes, values: Iterable[float], *, lower_zero: bool = True, pad: float = 1.18) -> None:
    data = [float(v) for v in values if np.isfinite(v)]
    top = max(data) if data else 1.0
    bottom = 0.0 if lower_zero else min(data)
    if top <= bottom:
        top = bottom + 1.0
    if lower_zero and top <= 0:
        top = 1.0
    span = top - bottom
    axes.set_ylim(bottom if lower_zero else bottom - span * 0.08, top + span * (pad - 1.0))


def _figure_to_surface(figure: Figure, canvas: FigureCanvasAgg, width: int, height: int) -> pygame.Surface:
    canvas.draw()
    rgba = np.asarray(canvas.buffer_rgba())
    rgb = np.ascontiguousarray(rgba[:, :, :3])
    surface = pygame.image.frombuffer(rgb.tobytes(), (width, height), "RGB")
    try:
        return surface.convert()
    except pygame.error:  # no display initialised (pure unit tests)
        return surface


def render_chart_surface(
    data: AnalyticsData, chart_key: str, width: int = 609, height: int = 192, dpi: int = 100
) -> pygame.Surface:
    """Render one analytics chart with Matplotlib's Agg backend."""
    window = data.window
    if chart_key == "scores":
        figure, canvas, axes = _new_chart(
            data,
            t("Episode score · raw + rolling average (w={window})", window=window),
            width,
            height,
            dpi,
        )
        axes.plot(data.episodes, data.scores, color=MPL["sky"], alpha=0.38, linewidth=0.8, label=shape_text(t("score")))
        axes.plot(
            data.rolling_x,
            data.rolling_avg,
            color=MPL["teal"],
            linewidth=1.7,
            label=shape_text(t("avg (w={window})", window=window)),
        )
        _headroom(axes, data.scores)
        _legend(axes, ncol=2)
    elif chart_key == "rolling":
        figure, canvas, axes = _new_chart(
            data,
            t("Rolling average score (window = {window})", window=window),
            width,
            height,
            dpi,
        )
        axes.plot(
            data.rolling_x,
            data.rolling_avg,
            color=MPL["teal"],
            linewidth=1.8,
            label=shape_text(t("rolling average")),
        )
        axes.fill_between(data.rolling_x, 0, data.rolling_avg, color=MPL["teal"], alpha=0.12)
        axes.axhline(
            data.mean_score,
            color=MPL["amber"],
            linewidth=0.9,
            linestyle="--",
            alpha=0.75,
            label=shape_text(t("range mean {mean}", mean=f"{data.mean_score:.2f}")),
        )
        _headroom(axes, data.rolling_avg)
        _legend(axes, ncol=2)
    elif chart_key == "best":
        figure, canvas, axes = _new_chart(
            data,
            t("Best score per window (window = {window})", window=window),
            width,
            height,
            dpi,
        )
        axes.step(
            data.episodes,
            data.cumulative_best,
            where="post",
            color=MPL["slate"],
            linewidth=1.0,
            linestyle="--",
            label=shape_text(t("best so far (range)")),
        )
        axes.plot(
            data.rolling_x,
            data.rolling_best,
            color=MPL["amber"],
            linewidth=1.7,
            label=shape_text(t("best in window")),
        )
        _headroom(axes, data.cumulative_best)
        _legend(axes, ncol=2)
    elif chart_key == "survival":
        figure, canvas, axes = _new_chart(
            data,
            t("Average survival steps (window = {window})", window=window),
            width,
            height,
            dpi,
        )
        axes.plot(
            data.rolling_x,
            data.rolling_steps,
            color=MPL["violet"],
            linewidth=1.8,
            label=shape_text(t("avg steps survived")),
        )
        axes.fill_between(data.rolling_x, 0, data.rolling_steps, color=MPL["violet"], alpha=0.10)
        _headroom(axes, data.rolling_steps)
    elif chart_key == "epsilon":
        figure, canvas, axes = _new_chart(
            data,
            t("Epsilon decay · exploration vs. exploitation"),
            width,
            height,
            dpi,
        )
        axes.plot(
            data.episodes,
            data.epsilons,
            color=MPL["coral"],
            linewidth=1.8,
            label=shape_text(t("epsilon")),
        )
        axes.fill_between(data.episodes, 0, data.epsilons, color=MPL["coral"], alpha=0.08)
        axes.set_ylim(0.0, max(0.05, float(data.epsilons.max()) * 1.12) if data.count else 1.0)
        if data.count:
            axes.annotate(
                f"{data.epsilons[-1]:.3f}",
                xy=(float(data.episodes[-1]), float(data.epsilons[-1])),
                xytext=(-4, 6),
                textcoords="offset points",
                ha="right",
                fontsize=7.2,
                color=MPL["coral"],
                fontweight="bold",
            )
    elif chart_key == "segments":
        figure, canvas, axes = _new_chart(
            data,
            t("Average score by chronological training segment"),
            width,
            height,
            dpi,
        )
        if data.segments:
            positions = np.arange(1, len(data.segments) + 1)
            averages = [segment.avg_score for segment in data.segments]
            top = max(1.0, max(averages))
            colors = []
            for value in averages:
                ratio = max(0.0, min(1.0, value / top))
                colors.append((0.22 + 0.0 * ratio, 0.45 + 0.38 * ratio, 0.62 + 0.30 * ratio))
            axes.bar(positions, averages, width=0.62, color=colors, edgecolor="none", zorder=3)
            axes.set_xticks(positions)
            axes.set_xticklabels([str(segment.index) for segment in data.segments])
            axes.set_xlim(0.35, len(data.segments) + 0.65)
            axes.set_ylim(0.0, top * 1.24)
            for x, value in zip(positions, averages):
                axes.text(x, value + top * 0.035, f"{value:.2f}", ha="center", va="bottom", fontsize=7.0, color=MPL["title"], fontweight="bold")
            axes.grid(True, axis="y", color=MPL["grid"], linewidth=0.7, alpha=0.9)
            axes.set_xlabel(
                shape_text(t("chronological segment · equal number of episodes")),
                fontsize=6.8,
                color=MPL["tick"],
                labelpad=2,
            )
        else:
            axes.set_ylim(0, 1)
    else:
        raise ValueError(f"Unknown chart key: {chart_key!r}")

    return _figure_to_surface(figure, canvas, width, height)


# --------------------------------------------------------------------------- #
# Modal view
# --------------------------------------------------------------------------- #
class StatisticsView:
    """Full-screen analytics modal with range tabs and six live charts."""

    def __init__(self) -> None:
        self.rect = pygame.Rect(MODAL_RECT)
        self.range_key = "all"
        self._cache: Dict[Tuple[Any, ...], pygame.Surface] = {}
        self._cache_seed: Optional[Tuple[Any, ...]] = None
        self._data: Optional[AnalyticsData] = None
        self.is_open = False

        close_size = 34
        self.close_button = Button(
            (self.rect.right - 24 - close_size, self.rect.y + 18, close_size, close_size),
            "×",
            "close",
            font_size=13,
        )
        self.tab_buttons: Dict[str, Button] = {}
        tab_w, tab_h, gap = 92, 30, 8
        total = len(RANGE_OPTIONS) * tab_w + (len(RANGE_OPTIONS) - 1) * gap
        start_x = self.close_button.rect.x - 14 - total
        for index, (key, label) in enumerate(RANGE_OPTIONS):
            self.tab_buttons[key] = Button(
                (start_x + index * (tab_w + gap), self.rect.y + 52, tab_w, tab_h),
                label,
                f"range:{key}",
                font_size=11,
            )
        self.language_button = Button(
            (self.close_button.rect.x - 10 - 96, self.rect.y + 18, 96, 34),
            "",
            "language",
            font_size=11,
        )
        self.refresh_language()

    # ------------------------------------------------------------------ #
    def refresh_language(self) -> None:
        """Re-label static controls and drop cached charts of the old language."""
        for key, button in self.tab_buttons.items():
            button.label = t(RANGE_LABELS[key])
        self.language_button.label = "English" if get_language() == "fa" else "فارسی"
        self.invalidate()

    # ------------------------------------------------------------------ #
    def open(self) -> None:
        self.is_open = True
        self._cache.clear()
        self._cache_seed = None

    def close(self) -> None:
        self.is_open = False

    def invalidate(self) -> None:
        self._cache.clear()
        self._cache_seed = None

    # ------------------------------------------------------------------ #
    def handle_click(self, pos: Tuple[int, int]) -> Optional[str]:
        """Return ``"close"``, ``"language"``, ``"range:<key>"`` or ``None``."""
        if self.close_button.hit(pos):
            return "close"
        if self.language_button.hit(pos):
            return "language"
        for key, button in self.tab_buttons.items():
            if button.hit(pos):
                self.range_key = key
                return f"range:{key}"
        return None

    # ------------------------------------------------------------------ #
    def draw(
        self,
        surface: pygame.Surface,
        records: Sequence[Dict[str, Any]],
        mouse_pos: Tuple[int, int] = (-1, -1),
    ) -> None:
        scrim = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.SRCALPHA)
        scrim.fill((4, 7, 12, 196))
        surface.blit(scrim, (0, 0))

        draw_panel(
            surface,
            self.rect,
            fill=COLORS["modal"],
            border=COLORS["modal_border"],
            radius=18,
            shadow=True,
        )
        left = self.rect.x + 24
        right = self.rect.right - 24
        data = compute_analytics(records, self.range_key)
        self._data = data

        # Header ------------------------------------------------------- #
        draw_text(surface, t("Training Analytics"), (left, self.rect.y + 20), size=22, bold=True)
        if data.total_records_available:
            subtitle = t(
                "{count} real training episodes recorded locally  ·  charts render straight from data/training_history.json",
                count=format_int(data.total_records_available),
            )
        else:
            subtitle = t("No training data yet  ·  charts render straight from data/training_history.json")
        draw_text(surface, subtitle, (left, self.rect.y + 50), size=10, color=COLORS["muted"])

        for key, button in self.tab_buttons.items():
            button.draw(surface, selected=(key == self.range_key), mouse_pos=mouse_pos)
        self.language_button.draw(surface, mouse_pos=mouse_pos)
        self.close_button.draw(surface, mouse_pos=mouse_pos)

        if data.kpi_episodes == 0:
            self._draw_empty_state(surface, mouse_pos)
            return

        # KPI row ------------------------------------------------------ #
        kpi_y = self.rect.y + 98
        kpi_h = 62
        gap = 12
        kpi_w = (right - left - 4 * gap) // 5
        first_ep = int(data.episodes[0])
        last_ep = int(data.episodes[-1])
        cards = [
            (
                t("EPISODES IN RANGE"),
                format_int(data.kpi_episodes),
                t("global #{first} – #{last}", first=f"{first_ep:,}", last=f"{last_ep:,}"),
                COLORS["text"],
            ),
            (t("AVERAGE SCORE"), format_float(data.kpi_avg_score, 2), t("apples per episode"), COLORS["accent"]),
            (t("BEST SCORE"), format_int(data.kpi_best_score), t("maximum in range"), COLORS["amber"]),
            (
                t("AVG SURVIVAL STEPS"),
                format_float(data.kpi_avg_survival, 1),
                t("steps before episode end"),
                COLORS["violet"],
            ),
            (
                t("FINAL EPSILON"),
                format_float(data.kpi_final_epsilon, 3),
                t("exploration at end of range"),
                COLORS["coral"] if "coral" in COLORS else COLORS["food"],
            ),
        ]
        for index, (label, value, sub, color) in enumerate(cards):
            rect = pygame.Rect(left + index * (kpi_w + gap), kpi_y, kpi_w, kpi_h)
            pygame.draw.rect(surface, COLORS["card"], rect, border_radius=11)
            pygame.draw.rect(surface, COLORS["card_border"], rect, width=1, border_radius=11)
            draw_text(surface, label, (rect.x + 13, rect.y + 9), size=9, bold=True, color=COLORS["muted"])
            draw_text(surface, value, (rect.x + 13, rect.y + 24), size=21, bold=True, color=color)
            sub_font = get_font(9)
            draw_text(surface, truncate_text(sub, sub_font, kpi_w - 26), (rect.right - 12, rect.y + 11), font=sub_font, color=COLORS["muted"], anchor="topright")

        # Charts grid -------------------------------------------------- #
        chart_top = self.rect.y + 172
        chart_gap_x, chart_gap_y = 14, 10
        area_bottom = self.rect.bottom - 22
        chart_w = (right - left - chart_gap_x) // 2
        chart_h = (area_bottom - chart_top - 2 * chart_gap_y) // 3

        seed = (
            get_language(),
            self.range_key,
            data.total_records_available,
            data.range_start_index,
            first_ep,
            last_ep,
            round(float(data.scores.sum()), 4),
            round(float(data.scores[-1]), 4),
            data.window,
        )
        if seed != self._cache_seed:
            self._cache.clear()
            self._cache_seed = seed

        for index, chart_key in enumerate(CHART_KEYS):
            col = index % 2
            row = index // 2
            cache_key = (chart_key, chart_w, chart_h)
            chart = self._cache.get(cache_key)
            if chart is None:
                chart = render_chart_surface(data, chart_key, chart_w, chart_h)
                self._cache[cache_key] = chart
            x = left + col * (chart_w + chart_gap_x)
            y = chart_top + row * (chart_h + chart_gap_y)
            surface.blit(chart, (x, y))

    # ------------------------------------------------------------------ #
    def _draw_empty_state(self, surface: pygame.Surface, mouse_pos: Tuple[int, int]) -> None:
        inner = pygame.Rect(self.rect.x + 24, self.rect.y + 98, self.rect.width - 48, self.rect.height - 122)
        pygame.draw.rect(surface, COLORS["card"], inner, border_radius=14)
        pygame.draw.rect(surface, COLORS["card_border"], inner, width=1, border_radius=14)
        cx, cy = inner.centerx, inner.centery - 20
        # Simple placeholder bars
        for index, height in enumerate((30, 46, 38, 62, 54, 78, 70)):
            bar = pygame.Rect(cx - 96 + index * 28, cy + 44 - height, 16, height)
            pygame.draw.rect(surface, (27, 43, 63), bar, border_radius=4)
        draw_text(surface, t("No training history yet"), (cx, cy + 74), size=20, bold=True, anchor="center")
        draw_text(
            surface,
            t("Run “Start Training” to generate real episodes — charts and KPIs will appear here automatically."),
            (cx, cy + 104),
            size=11,
            color=COLORS["text_secondary"],
            anchor="center",
        )
