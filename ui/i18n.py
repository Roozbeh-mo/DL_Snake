"""Localization helpers for the DL Snake user interface.

The interface supports English (default) and Persian (فارسی).  English source
strings double as translation keys, so the English UI needs no separate table
and existing English wording stays untouched.  Persian text is reshaped and
reordered with ``arabic_reshaper`` and ``python-bidi`` before it is handed to
pygame or Matplotlib, because neither draws connected Arabic script natively.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Tuple

from storage.json_manager import atomic_write_json, read_json

LANGUAGES: Tuple[str, ...] = ("en", "fa")
LANGUAGE_LABELS: Dict[str, str] = {"en": "English", "fa": "فارسی"}

_current = "en"

try:  # Pillow-free shaping: both packages are small pure-Python dependencies.
    import arabic_reshaper as _reshaper
    from bidi.algorithm import get_display as _get_display

    _SHAPING_AVAILABLE = True
except Exception:  # pragma: no cover - graceful fallback when not installed
    _reshaper = None  # type: ignore[assignment]
    _get_display = None  # type: ignore[assignment]
    _SHAPING_AVAILABLE = False

_ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")
_shape_cache: Dict[str, str] = {}


# --------------------------------------------------------------------------- #
# Language selection
# --------------------------------------------------------------------------- #
def normalize_language(language: Any) -> str:
    value = str(language or "").strip().lower()
    if value.startswith("fa") or value == "persian":
        return "fa"
    return "en"


def get_language() -> str:
    return _current


def set_language(language: Any) -> str:
    global _current
    _current = normalize_language(language)
    return _current


def toggle_language() -> str:
    return set_language("fa" if _current == "en" else "en")


def other_language(language: str | None = None) -> str:
    current = _current if language is None else normalize_language(language)
    return "fa" if current == "en" else "en"


def load_language_preference(path: Any) -> str:
    data = read_json(path, default=None)
    if isinstance(data, dict):
        return normalize_language(data.get("language", "en"))
    return "en"


def save_language_preference(path: Any, language: str) -> None:
    atomic_write_json(path, {"language": normalize_language(language)})


# --------------------------------------------------------------------------- #
# Translation lookup
# --------------------------------------------------------------------------- #
def t(key: str, **kwargs: Any) -> str:
    """Return *key* translated into the active language, formatted if needed."""
    template = _TRANSLATIONS.get(_current, {}).get(key, key)
    if kwargs:
        try:
            return template.format(**kwargs)
        except (KeyError, IndexError, ValueError):
            return template
    return template


# --------------------------------------------------------------------------- #
# Script shaping (Arabic/Persian joining + right-to-left ordering)
# --------------------------------------------------------------------------- #
def has_rtl(text: Any) -> bool:
    return bool(_ARABIC_RE.search(str(text)))


def shape_text(text: Any) -> str:
    """Return *text* in visual order for pygame/Matplotlib rendering.

    Pure Latin/number strings are returned unchanged.  Strings containing
    Persian/Arabic letters are reshaped into presentation forms and reordered
    right-to-left.  The result is safe to pass to ``font.render``.
    """
    value = str(text)
    if not value or not _ARABIC_RE.search(value):
        return value
    cached = _shape_cache.get(value)
    if cached is not None:
        return cached
    if _SHAPING_AVAILABLE and _reshaper is not None and _get_display is not None:
        try:
            # Base direction RTL keeps mixed Persian/Latin sentences readable.
            shaped = _get_display(_reshaper.reshape(value), base_dir="R")
        except Exception:  # pragma: no cover - malformed exotic input
            shaped = value
    else:  # pragma: no cover - only when optional dependencies are missing
        shaped = value
    if len(_shape_cache) > 4096:
        _shape_cache.clear()
    _shape_cache[value] = shaped
    return shaped


def text_width(font: Any, text: Any) -> int:
    """Pixel width of *text* after shaping, for layout and truncation."""
    return int(font.size(shape_text(text))[0])


# --------------------------------------------------------------------------- #
# Config error localization
# --------------------------------------------------------------------------- #
_CONFIG_ERROR_PATTERNS = (
    (re.compile(r"^(?P<name>[A-Za-z0-9_]+) must be a number$"), "{name} باید یک عدد باشد"),
    (re.compile(r"^(?P<name>[A-Za-z0-9_]+) must be an integer$"), "{name} باید یک عدد صحیح باشد"),
    (
        re.compile(
            r"^(?P<name>[A-Za-z0-9_]+) must be between (?P<low>[^ ]+) and (?P<high>[^ ]+) "
            r"\(got (?P<value>.+)\)$"
        ),
        "{name} باید بین {low} و {high} باشد (مقدار دریافتی: {value})",
    ),
    (re.compile(r"^epsilon_min cannot be greater than epsilon_start$"), "مقدار epsilon_min نمی تواند از epsilon_start بیشتر باشد"),
    (re.compile(r"^batch_size cannot be greater than replay_capacity$"), "مقدار batch_size نمی تواند از replay_capacity بیشتر باشد"),
    (re.compile(r"^learning_rate_min cannot be greater than learning_rate$"), "مقدار learning_rate_min نمی تواند از learning_rate بیشتر باشد"),
)


def localize_config_error(message: Any) -> str:
    """Translate known ``ConfigError`` messages while keeping field names."""
    raw = str(message)
    if _current == "en":
        return raw
    for pattern, template in _CONFIG_ERROR_PATTERNS:
        match = pattern.match(raw)
        if match:
            return template.format(**match.groupdict())
    return raw


# --------------------------------------------------------------------------- #
# Persian translations (keyed by the English source string)
# --------------------------------------------------------------------------- #
_TRANSLATIONS: Dict[str, Dict[str, str]] = {
    "fa": {
        # ---- app: status, training lifecycle, messages --------------------
        "Ready.": "آماده.",
        "Untrained": "آموزش ندیده",
        "no model loaded": "مدلی بارگذاری نشده",
        "random policy": "سیاست تصادفی",
        "Loaded": "بارگذاری شده",
        "Saved": "ذخیره شده",
        "Trained": "آموزش دیده",
        "Training": "در حال آموزش",
        "Idle": "بی کار",
        "Stopped": "متوقف شده",
        "Completed": "تکمیل شده",
        "No episodes": "بدون اپیزود",
        "Failed": "ناموفق",
        "checkpoint only (model export failed)": "فقط چک پوینت (خروجی مدل ناموفق بود)",
        "no active run": "اجرای فعالی وجود ندارد",
        "run {completed}/{target} episodes": "اجرا {completed}/{target} اپیزود",
        "finishing episode {completed}/{target}": "در حال پایان اپیزود {completed}/{target}",
        "Stopping…": "در حال توقف…",
        "{name} · {episodes} ep": "{name} · {episodes} اپیزود",
        "dqn_model.pt · {episodes} ep": "dqn_model.pt · {episodes} اپیزود",
        "checkpoint every {episodes} ep": "چک پوینت هر {episodes} اپیزود",
        "{completed}/{target} ep this session": "{completed}/{target} اپیزود در این نشست",
        "see status line": "خط وضعیت را ببینید",
        "stopped before the first episode finished": "پیش از پایان اولین اپیزود متوقف شد",
        "Loaded model · trained with {episodes} episodes": "مدل بارگذاری شد · آموزش با {episodes} اپیزود",
        "Loaded checkpoint · trained with {episodes} episodes": "چک پوینت بارگذاری شد · آموزش با {episodes} اپیزود",
        "Loaded model · trained with {episodes} episodes. Live AI is using the greedy policy.": "مدل بارگذاری شد · آموزش با {episodes} اپیزود. هوش مصنوعی زنده از سیاست حریصانه استفاده می کند.",
        "Loaded checkpoint · trained with {episodes} episodes. Live AI is using the greedy policy.": "چک پوینت بارگذاری شد · آموزش با {episodes} اپیزود. هوش مصنوعی زنده از سیاست حریصانه استفاده می کند.",
        "Saved model could not be loaded: {error}": "بارگذاری مدل ذخیره شده ممکن نشد: {error}",
        "No trained model yet — press Start Training to teach the DQN agent, or play with arrow keys.": "هنوز مدل آموزش دیده ای نیست — برای آموزش عامل DQN دکمه «شروع آموزش» را بزنید یا با کلید های جهت دار بازی کنید.",
        "Nothing to save yet — train or load a model first.": "هنوز چیزی برای ذخیره نیست — ابتدا یک مدل را آموزش دهید یا بارگذاری کنید.",
        "Could not save model: {error}": "ذخیره مدل ممکن نشد: {error}",
        "Model saved to models/dqn_model.pt ({episodes} episodes of training).": "مدل در models/dqn_model.pt ذخیره شد ({episodes} اپیزود آموزش).",
        "Load failed: {error}": "بارگذاری ناموفق بود: {error}",
        "Model loaded from models/dqn_model.pt · {episodes} episodes trained.": "مدل از models/dqn_model.pt بارگذاری شد · {episodes} اپیزود آموزش دیده.",
        "Model loaded from the training checkpoint · {episodes} episodes trained.": "مدل از چک پوینت آموزش بارگذاری شد · {episodes} اپیزود آموزش دیده.",
        "Best model loaded from models/best_dqn_model.pt · best score {score} · {episodes} episodes trained.": "بهترین مدل از models/best_dqn_model.pt بارگذاری شد · بهترین امتیاز {score} · {episodes} اپیزود آموزش دیده.",
        "No best model found yet — train first or check models/best_dqn_model.pt.": "هنوز بهترین مدلی پیدا نشد — ابتدا آموزش دهید یا فایل models/best_dqn_model.pt را بررسی کنید.",
        "Live AI — greedy policy from loaded model at {speed} steps/s.": "هوش مصنوعی زنده — سیاست حریصانه از مدل بارگذاری شده با سرعت {speed} گام بر ثانیه.",
        "Live AI — greedy policy from trained network at {speed} steps/s.": "هوش مصنوعی زنده — سیاست حریصانه از شبکه آموزش دیده با سرعت {speed} گام بر ثانیه.",
        "Live AI — no trained model yet: the network is untrained (random policy). Press Start Training.": "هوش مصنوعی زنده — هنوز مدل آموزش دیده ای نیست: شبکه آموزش ندیده است (سیاست تصادفی). دکمه «شروع آموزش» را بزنید.",
        "Human Play — use arrow keys / WASD to move. Speed {speed} steps/s.": "بازی انسانی — برای حرکت از کلید های جهت دار یا WASD استفاده کنید. سرعت {speed} گام بر ثانیه.",
        "New live episode started.": "اپیزود جدید زنده آغاز شد.",
        "New human episode — press an arrow key or WASD to start.": "اپیزود جدید انسانی — برای شروع یک کلید جهت دار یا WASD را فشار دهید.",
        "No training checkpoint found — start a fresh run first.": "هیچ چک پوینت آموزشی پیدا نشد — ابتدا یک اجرای تازه شروع کنید.",
        "Could not resume training: {error}": "از سرگیری آموزش ممکن نشد: {error}",
        "Could not start training: {error}": "شروع آموزش ممکن نشد: {error}",
        "Could not start training thread: {error}": "راه اندازی رشته آموزش ممکن نشد: {error}",
        "Resumed training from checkpoint ({resumed} episodes in previous session) · {episodes} episodes this session.": "آموزش از چک پوینت از سر گرفته شد ({resumed} اپیزود در نشست قبلی) · {episodes} اپیزود در این نشست.",
        "Started a fresh training run · {episodes} episodes on {device}.": "اجرای تازه آموزش شروع شد · {episodes} اپیزود روی {device}.",
        "Stopping training after the current episode — progress will be checkpointed.": "آموزش پس از اپیزود جاری متوقف می شود — پیشرفت در چک پوینت ذخیره خواهد شد.",
        "Training failed: {error}": "آموزش ناموفق بود: {error}",
        "Training failed: Training ended unexpectedly.": "آموزش ناموفق بود: آموزش به طور غیر منتظره پایان یافت.",
        "Training ended unexpectedly.": "آموزش به طور غیر منتظره پایان یافت.",
        "Training stopped before completing an episode — nothing was overwritten.": "آموزش پیش از تکمیل یک اپیزود متوقف شد — چیزی بازنویسی نشد.",
        "Training completed: {completed}/{target} episodes · run mean {mean} · best {best} · ε {epsilon}": "آموزش تکمیل شد: {completed}/{target} اپیزود · میانگین اجرا {mean} · بهترین {best} · ε {epsilon}",
        "Training stopped: {completed}/{target} episodes · run mean {mean} · best {best} · ε {epsilon}": "آموزش متوقف شد: {completed}/{target} اپیزود · میانگین اجرا {mean} · بهترین {best} · ε {epsilon}",
        " · storage warning: {error}": " · هشدار ذخیره سازی: {error}",
        "Settings applied in memory, but saving failed: {error}": "تنظیمات در حافظه اعمال شد، اما ذخیره سازی ناموفق بود: {error}",
        "Settings applied and saved to data/settings.json.": "تنظیمات اعمال و در data/settings.json ذخیره شد.",
        "180° reversal is blocked — the snake cannot turn directly into itself. Pick another direction.": "چرخش ۱۸۰ درجه ممنوع است — مار نمی تواند مستقیم به سمت خودش بچرخد. جهت دیگری را انتخاب کنید.",
        "Episode finished, but statistics could not be saved: {error}": "اپیزود تمام شد، اما ذخیره آمار ممکن نشد: {error}",
        "New best score: {score} — saved to data/statistics.json.": "بهترین امتیاز جدید: {score} — در data/statistics.json ذخیره شد.",
        "settings.json was unreadable or corrupt; defaults restored": "settings.json خوانا نبود یا خراب بود؛ مقادیر پیش فرض بازیابی شد",
        "settings.json has an invalid structure; defaults restored": "ساختار settings.json نامعتبر است؛ مقادیر پیش فرض بازیابی شد",
        "settings.json rejected ({error}); defaults restored": "settings.json رد شد ({error})؛ مقادیر پیش فرض بازیابی شد",
        # ---- app: top bar, buttons, headers, overlays ---------------------
        "DL Snake · Deep Q-Network Lab": "DL Snake · آزمایشگاه دیپ کیو",
        "Deep Q-Network Lab": "آزمایشگاه دیپ کیو",
        "FAST TRAINING": "آموزش سریع",
        "STOPPING TRAINING": "در حال توقف آموزش",
        "LIVE AI": "هوش مصنوعی زنده",
        "HUMAN PLAY": "بازی انسانی",
        "{mode} · PAUSED": "{mode} · متوقف",
        "Local training only · DQN v1.0": "فقط آموزش محلی · DQN v1.0",
        "Fullscreen": "تمام صفحه",
        "Windowed": "پنجره ای",
        "Minimize": "کوچک سازی",
        "Space · Pause": "Space · توقف",
        "R · Reset episode": "R · شروع دوباره اپیزود",
        "Start Training": "شروع آموزش",
        "Stop Training": "توقف آموزش",
        "Resume Training": "ادامه آموزش",
        "Live AI": "هوش مصنوعی زنده",
        "Human Play": "بازی انسانی",
        "Reset Game": "شروع دوباره بازی",
        "Pause": "توقف",
        "Resume": "ادامه",
        "Save Model": "ذخیره مدل",
        "Load Model": "بارگذاری مدل",
        "Load Best": "بارگذاری بهترین مدل",
        "View Statistics": "مشاهده آمار",
        "Settings": "تنظیمات",
        "Training · stopping…": "آموزش · در حال توقف…",
        "Fast training · background thread": "آموزش سریع · رشته پس زمینه",
        "Live AI · paused": "هوش مصنوعی زنده · متوقف",
        "Human Play · paused": "بازی انسانی · متوقف",
        "Human Play · episode ended": "بازی انسانی · اپیزود تمام شد",
        "Human Play · waiting for input": "بازی انسانی · در انتظار ورودی",
        "Live AI · {speed} steps/s · {policy}": "هوش مصنوعی زنده · {speed} گام بر ثانیه · {policy}",
        "greedy policy": "سیاست حریصانه",
        "untrained policy": "سیاست آموزش ندیده",
        "Human Play · {speed} steps/s": "بازی انسانی · {speed} گام بر ثانیه",
        "Score {score} · Best {best} · {steps} steps": "امتیاز {score} · بهترین {best} · {steps} گام",
        "Perfect Game": "بازی کامل",
        "Board filled! {detail}": "صفحه پر شد! {detail}",
        "Time Limit": "محدودیت زمان",
        "No food within {limit} steps · {detail}": "غذایی در {limit} گام پیدا نشد · {detail}",
        "Game Over": "پایان بازی",
        "Next episode starting…": "اپیزود بعدی در حال شروع…",
        "Press R or click Reset Game to play again": "برای بازی دوباره R را بزنید یا «شروع دوباره بازی» را کلیک کنید",
        "Paused": "متوقف",
        "The game is frozen — press Space or click Resume to continue": "بازی منجمد شده است — برای ادامه Space را بزنید یا «ادامه» را کلیک کنید",
        "Space or Resume": "Space یا ادامه",
        "Use the arrow keys or W A S D to move": "برای حرکت از کلید های جهت دار یا W A S D استفاده کنید",
        "Eat apples · avoid the walls and your own body": "سیب ها را بخورید · از دیوار ها و بدن خودتان دوری کنید",
        # ---- game_view ----------------------------------------------------
        "Game Board": "صفحه بازی",
        "STOPPING…": "در حال توقف…",
        "COMPLETED": "تکمیل شده",
        "FAILED": "ناموفق",
        "FAST TRAINING · BACKGROUND": "آموزش سریع · پس زمینه",
        "Training in background": "آموزش در پس زمینه",
        "Headless simulation · the interface stays responsive": "شبیه سازی بدون پنجره · رابط کاربری پاسخگو می ماند",
        "EPISODES THIS RUN": "اپیزود های این اجرا",
        "AVG SCORE": "میانگین امتیاز",
        "BEST SCORE": "بهترین امتیاز",
        "EPSILON": "اپسیلون",
        "SPEED": "سرعت",
        "{value} steps/s": "{value} گام بر ثانیه",
        "RUN STEPS": "گام های اجرا",
        "REPLAY BUFFER": "بافر بازپخش",
        "RECENT SCORES · LAST 60 EPISODES": "امتیاز های اخیر · ۶۰ اپیزود آخر",
        "waiting for the first episodes…": "در انتظار اولین اپیزود ها…",
        "Waiting for the first episode to finish…": "در انتظار پایان اولین اپیزود…",
        "Last episode: died at score {score} (collision)": "اپیزود آخر: با امتیاز {score} مرد (برخورد)",
        "Last episode: ended at score {score} (time limit)": "اپیزود آخر: با امتیاز {score} تمام شد (پایان زمان)",
        "Last episode: won at score {score}": "اپیزود آخر: با امتیاز {score} برد",
        "Last episode: score {score}": "اپیزود آخر: امتیاز {score}",
        "Storage warning: {error}": "هشدار ذخیره سازی: {error}",
        "Stopping after the current episode — checkpoint will be saved": "توقف پس از اپیزود جاری — چک پوینت ذخیره خواهد شد",
        "Checkpoint, statistics and history are saved automatically": "چک پوینت، آمار و تاریخچه به طور خودکار ذخیره می شوند",
        "Checkpoint, statistics and history are saved every {interval} episodes": "چک پوینت، آمار و تاریخچه هر {interval} اپیزود ذخیره می شوند",
        # ---- dashboard ----------------------------------------------------
        "Dashboard": "داشبورد",
        "Project metrics · persisted in data/statistics.json": "شاخص های پروژه · ذخیره شده در data/statistics.json",
        "CURRENT SCORE": "امتیاز فعلی",
        "step {steps}": "گام {steps}",
        "all-time record": "رکورد کل",
        "TOTAL EPISODES": "کل اپیزود ها",
        "{runs} training run(s)": "{runs} اجرای آموزشی",
        "TOTAL TRAINING STEPS": "کل گام های آموزش",
        "environment steps": "گام های محیط",
        "AVERAGE SCORE": "میانگین امتیاز",
        "training episodes": "اپیزود های آموزشی",
        "AVG SURVIVAL STEPS": "میانگین گام های بقا",
        "best {best} steps": "بهترین {best} گام",
        "WIN / LOSS STATS": "آمار برد / باخت",
        "{timeouts} timeouts · {rate}% wins": "{timeouts} پایان زمان · {rate}% برد",
        "CURRENT EPSILON": "اپسیلون فعلی",
        "min {minimum} · decay {decay}": "کمینه {minimum} · کاهش {decay}",
        "TRAINING STATUS": "وضعیت آموزش",
        "MODEL STATUS": "وضعیت مدل",
        "Straight": "مستقیم",
        "Right": "راست",
        "Left": "چپ",
        "Agent Monitor": "ناظر عامل",
        "{params} params": "{params} پارامتر",
        "ACTION VALUES · Q(s, a)": "مقادیر کنش · Q(s, a)",
        "Chosen action": "کنش انتخاب شده",
        "argmax Q · greedy policy": "argmax Q · سیاست حریصانه",
        "latest policy output": "آخرین خروجی سیاست",
        "Q-values appear here while an AI agent controls the snake.": "هنگامی که یک عامل هوش مصنوعی مار را کنترل کند، مقادیر Q اینجا نمایش داده می شوند.",
        "TRAINING RUN": "اجرای آموزش",
        "RUN #{run_id} · {status}": "دوره {run_id} · {status}",
        "NO RUN YET": "هنوز اجرایی نیست",
        "{completed} / {target} episodes": "{completed} / {target} اپیزود",
        "GRADIENT UPDATES": "به روز رسانی های گرادیان",
        "LAST EPISODE": "آخرین اپیزود",
        "loss {loss}": "زیان {loss}",
        "reward {reward}": "پاداش {reward}",
        "{rate} ep/min": "{rate} اپیزود/دقیقه",
        "idle": "بی کار",
        "starting": "در حال شروع",
        "training": "در حال آموزش",
        "stopping": "در حال توقف",
        "completed": "تکمیل شده",
        "stopped": "متوقف شده",
        "failed": "ناموفق",
        # ---- statistics ---------------------------------------------------
        "All": "همه",
        "Last 50%": "۵۰٪ آخر",
        "Last 25%": "۲۵٪ آخر",
        "Episode score · raw + rolling average (w={window})": "امتیاز اپیزود · خام + میانگین متحرک (پنجره={window})",
        "score": "امتیاز",
        "avg (w={window})": "میانگین (پنجره={window})",
        "Rolling average score (window = {window})": "میانگین متحرک امتیاز (پنجره = {window})",
        "rolling average": "میانگین متحرک",
        "range mean {mean}": "میانگین بازه {mean}",
        "Best score per window (window = {window})": "بهترین امتیاز در هر پنجره (پنجره = {window})",
        "best so far (range)": "بهترین تا کنون (بازه)",
        "best in window": "بهترین در پنجره",
        "Average survival steps (window = {window})": "میانگین گام های بقا (پنجره = {window})",
        "avg steps survived": "میانگین گام های زنده ماندن",
        "Epsilon decay · exploration vs. exploitation": "کاهش اپسیلون · اکتشاف در برابر بهره برداری",
        "epsilon": "اپسیلون",
        "Average score by chronological training segment": "میانگین امتیاز بر اساس بخش های زمانی آموزش",
        "chronological segment · equal number of episodes": "بخش زمانی · تعداد برابر اپیزود",
        "Training Analytics": "تحلیل های آموزش",
        "{count} real training episodes recorded locally  ·  charts render straight from data/training_history.json": "{count} اپیزود آموزشی واقعی به صورت محلی ثبت شده  ·  نمودار ها مستقیماً از data/training_history.json رسم می شوند",
        "No training data yet  ·  charts render straight from data/training_history.json": "هنوز داده آموزشی نیست  ·  نمودار ها مستقیماً از data/training_history.json رسم می شوند",
        "EPISODES IN RANGE": "اپیزود های بازه",
        "global #{first} – #{last}": "سراسری از {first} تا {last}",
        "apples per episode": "سیب در هر اپیزود",
        "maximum in range": "بیشینه در بازه",
        "steps before episode end": "گام تا پایان اپیزود",
        "FINAL EPSILON": "اپسیلون نهایی",
        "exploration at end of range": "اکتشاف در پایان بازه",
        "No training history yet": "هنوز تاریخچه آموزشی نیست",
        "Run “Start Training” to generate real episodes — charts and KPIs will appear here automatically.": "برای تولید اپیزود های واقعی «شروع آموزش» را اجرا کنید — نمودار ها و شاخص ها به طور خودکار اینجا ظاهر می شوند.",
        # ---- settings -----------------------------------------------------
        "Episodes per session": "اپیزود در هر نشست",
        "Learning rate (Adam)": "نرخ یادگیری (Adam)",
        "Learning rate decay (per episode)": "کاهش نرخ یادگیری (در هر اپیزود)",
        "Learning rate minimum": "کف نرخ یادگیری",
        "State encoder": "نوع نمایش حالت",
        "Double DQN": "یادگیری Double DQN",
        "On": "روشن",
        "Off": "خاموش",
        "Grid + CNN": "گرید + CNN",
        "Features + MLP": "ویژگی‌ها + MLP",
        "Discount factor (gamma)": "ضریب تخفیف (gamma)",
        "Epsilon start": "اپسیلون شروع",
        "Epsilon minimum": "کمینه اپسیلون",
        "Epsilon decay (per episode)": "کاهش اپسیلون (در هر اپیزود)",
        "Target network update (steps)": "به روز رسانی شبکه هدف (گام)",
        "Hidden layers": "لایه های پنهان",
        "Neurons per layer": "نورون در هر لایه",
        "Replay buffer capacity": "ظرفیت بافر بازپخش",
        "Batch size": "اندازه دسته",
        "Learning starts (warmup steps)": "شروع یادگیری (گام های گرم کردن)",
        "Max steps without food": "بیشینه گام بدون غذا",
        "Checkpoint interval (episodes)": "فاصله چک پوینت (اپیزود)",
        "Food reward": "پاداش غذا",
        "Death penalty": "جریمه مرگ",
        "Step penalty": "جریمه گام",
        "Distance shaping (closer / farther)": "شکل دهی فاصله (نزدیک تر / دور تر)",
        "Repeat-cell penalty": "جریمه تکرار خانه",
        "Truncation penalty (no food)": "جریمه قطع (بدون غذا)",
        "Win reward (full board)": "پاداش برد (صفحه کامل)",
        "Live AI speed (steps / second)": "سرعت هوش مصنوعی زنده (گام / ثانیه)",
        "Human play speed (steps / second)": "سرعت بازی انسانی (گام / ثانیه)",
        "Every ordinary step costs step_penalty. Moving one cell closer to the apple earns "
        "distance_reward and moving away loses the same, so the agent is nudged towards food "
        "without being rewarded for merely surviving. Revisiting cells since the last apple "
        "adds repeat_penalty; exceeding max steps without food ends the episode with "
        "truncation_penalty. Apples pay food_reward and dying costs death_penalty. "
        "New values apply to the next episode or training session.": "هر گام معمولی هزینه step_penalty را می پردازد. حرکت یک خانه به سیب نزدیک تر distance_reward می گیرد و دور شدن همان مقدار را از دست می دهد، بنابراین عامل بدون پاداش صرفاً زنده ماندن به سمت غذا هدایت می شود. بازگشت به خانه های دیده شده از آخرین سیب repeat_penalty را اضافه می کند؛ عبور از بیشینه گام های بدون غذا اپیزود را با truncation_penalty پایان می دهد. سیب ها food_reward می پردازند و مردن death_penalty دارد. مقادیر جدید از اپیزود یا نشست آموزشی بعدی اعمال می شوند.",
        "Apply Settings": "اعمال تنظیمات",
        "Cancel": "انصراف",
        "Restore Defaults": "بازیابی پیش فرض ها",
        "Use − / + to step, click a value to type an exact number, or scroll over a row (Shift = ×10). Validated before applying.": "برای تغییر مقدار از − / + استفاده کنید، برای تایپ عدد دقیق روی مقدار کلیک کنید یا روی سطر اسکرول کنید (Shift = ×۱۰). پیش از اعمال اعتبارسنجی می شود.",
        "TRAINING": "آموزش",
        "DQN hyper-parameters": "ابرپارامتر های DQN",
        "REWARD FUNCTION": "تابع پاداش",
        "Reward shaping": "شکل دهی پاداش",
        "PLAYBACK": "پخش",
        "Live & human speed": "سرعت زنده و انسانی",
        "HOW THE REWARD WORKS": "پاداش چگونه کار می کند",
        "Saved to data/settings.json when applied": "هنگام اعمال در data/settings.json ذخیره می شود",
        "{label}: enter a number": "{label}: یک عدد وارد کنید",
        "{label}: '{text}' is not a valid number": "{label}: «{text}» عدد معتبری نیست",
        "{label}: value must be finite": "{label}: مقدار باید متناهی باشد",
        "{label}: enter a value between {minimum} and {maximum}": "{label}: مقداری بین {minimum} و {maximum} وارد کنید",
    }
}


# --------------------------------------------------------------------------- #
# Introspection helper (used by tests and tooling)
# --------------------------------------------------------------------------- #
def translation_keys() -> Tuple[str, ...]:
    return tuple(sorted(_TRANSLATIONS["fa"].keys()))


def missing_translation_keys(keys: Any) -> list[str]:
    table = _TRANSLATIONS["fa"]
    return sorted({key for key in keys if key not in table})
