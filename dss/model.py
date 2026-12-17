"""Прототип на системата за подпомагане на решения (т. 5.2 на труда).

Оценява една непубликувана единица във видео платформата: проект на заглавие
и миниатюра. Всички величини са от вече направените изчисления:

  * шестте афективни признака и правилата им – от вариант 1 (лексиконите
    в attentionlab/features/lexicons.py, само за четене);
  * стандартизацията на E и Δ – със средните и отклоненията от двойките на C2;
  * повърхността A(E, Δ) – с коефициентите от C2 на AttentionLab2 (формула 5.1);
  * допусканията D(E, Δ) = λ_E·E² + λ_Δ·Δ² (формула 5.2) по мрежа 10 × 10 в
    обявената правдоподобна област; оптимумът по (5.4) и делът π по (5.5).

Нова статистическа оценка няма. Системата подрежда алтернативи и не
предсказва гледания (Таблица 5.6).
"""
from __future__ import annotations

import ast
import importlib.util
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True        # нищо не се записва в папките на вариант 1

DSS = Path(__file__).resolve().parent
ROOT = DSS.parent                     # AttentionLab2
PARAMS_FILE = DSS / "параметри.json"
C2_SOURCE = ROOT / "attentionlab2" / "experiments" / "c2_capital.py"

# Правилата на вариант 1, които не са константи в lexicons.py (attentionlab/features/text.py):
_WORD_RE = re.compile(r"\w+", re.UNICODE)      # _WORD_RE
BODY_CHAR_LIMIT = 600                          # BODY_CHAR_LIMIT

# Правдоподобната област на допусканията (т. 5.2, формула 5.5): сто комбинации
LAMBDA_E_RANGE = (0.05, 0.50)
LAMBDA_D_RANGE = (0.15, 0.60)
LAMBDA_STEPS = 10
ALPHA_WORK = 0.30      # работната допустима загуба (т. 5.2)
ALPHA_STRICT = 0.05    # петпроцентната зона от т. 5.1


# ---------------------------------------------------------------------------
# Константите на C2 се четат от изходния текст на модула, без той да се внася
# ---------------------------------------------------------------------------
def c2_constants(path: Path = C2_SOURCE) -> dict:
    """INTENSITY, TERMS, LAMBDA_E, LAMBDA_D и ZONE_SHARE така, както са в c2_capital.py."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: dict = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if names and names[0] in ("INTENSITY", "TERMS", "ZONE_SHARE"):
                out[names[0]] = ast.literal_eval(node.value)
            tup = node.targets[0]
            if isinstance(tup, ast.Tuple) and [e.id for e in tup.elts] == ["LAMBDA_E", "LAMBDA_D"]:
                out["LAMBDA_E"], out["LAMBDA_D"] = ast.literal_eval(node.value)
    missing = {"INTENSITY", "TERMS", "ZONE_SHARE", "LAMBDA_E", "LAMBDA_D"} - set(out)
    if missing:
        raise RuntimeError(f"В {path} не са намерени: {', '.join(sorted(missing))}")
    return out


def v1_root(explicit: str | None = None) -> Path:
    """Папката на вариант 1: параметър, ATTENTIONLAB_V1 или v1.root от config.yaml."""
    if explicit:
        return Path(explicit)
    if os.environ.get("ATTENTIONLAB_V1"):
        return Path(os.environ["ATTENTIONLAB_V1"])
    text = (ROOT / "config.yaml").read_text(encoding="utf-8")
    m = re.search(r"^v1:\s*\n\s+root:\s*'([^']+)'", text, re.M)
    if not m:
        raise RuntimeError("Не е намерен v1.root в config.yaml; подай --v1.")
    return Path(m.group(1))


def config_vectors() -> dict:
    """Имената на моделите за кросмодалната двойка от config.yaml (раздел vectors)."""
    text = (ROOT / "config.yaml").read_text(encoding="utf-8")
    out = {}
    for key in ("clip_image_model", "clip_text_model", "raw_dir"):
        m = re.search(rf"^\s+{key}:\s*['\"]([^'\"]+)['\"]", text, re.M)
        if m:
            out[key] = m.group(1)
    return out


# ---------------------------------------------------------------------------
# Шестте афективни признака (правилата на вариант 1, attentionlab/features/text.py)
# ---------------------------------------------------------------------------
class Lexicon:
    """Лексиконите на вариант 1, заредени от файла, без да се внася пакетът attentionlab."""

    def __init__(self, root: Path):
        path = Path(root) / "attentionlab" / "features" / "lexicons.py"
        spec = importlib.util.spec_from_file_location("v1_lexicons", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.module = module
        self.source = path
        self._matchers: dict[tuple[str, str], re.Pattern | None] = {}

    def _share(self, language: str, category: str, text: str, n_words: int) -> float:
        key = (language, category)
        if key not in self._matchers:
            self._matchers[key] = self.module.stem_matcher(language, category)
        matcher = self._matchers[key]
        return 0.0 if matcher is None else len(matcher.findall(text)) / n_words

    def features(self, title: str, text: str = "", language: str = "bg") -> dict[str, float]:
        """Шестте признака на E по правилата на _features_for (вариант 1)."""
        title = "" if title is None else str(title)
        body = ("" if text is None else str(text))[:BODY_CHAR_LIMIT]
        full = f"{title}. {body}".strip() if body and body != title else title
        n_title = max(len(_WORD_RE.findall(title)), 1)
        n_full = max(len(_WORD_RE.findall(full)), 1)
        positive = self._share(language, "positive", title, n_title)
        negative = self._share(language, "negative", title, n_title)
        return {
            "t_arousal": self._share(language, "arousal", title, n_title),
            "t_abs_valence": abs(positive - negative),
            "t_intensifier": self._share(language, "intensifier", full, n_full),
            "t_exclamations": float(title.count("!")),
            "t_superlative": float(len(self.module.SUPERLATIVE.findall(title))) / n_title,
            "t_imperative": float(len(self.module.BG_IMPERATIVE.findall(title))) / n_title,
        }


# ---------------------------------------------------------------------------
# Разминаване текст–образ (моделите на вариант 1; C1: Δ = 1 − косинусова близост)
# ---------------------------------------------------------------------------
class Embedder:
    """Двата модела на кросмодалната двойка; зарежда се само при нужда."""

    def __init__(self, text_model: str, image_model: str):
        self.text_model_name, self.image_model_name = text_model, image_model
        self._text = self._image = None

    @staticmethod
    def _load(name: str):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("Разминаването изисква sentence-transformers (dss\\requirements.txt).") from exc
        return SentenceTransformer(name, device="cpu")

    @staticmethod
    def _normalize(m: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.maximum(norms, 1e-9)

    def text(self, titles: list[str]) -> np.ndarray:
        if self._text is None:
            self._text = self._load(self.text_model_name)
        return self._normalize(np.asarray(self._text.encode(list(titles), convert_to_numpy=True), dtype=np.float32))

    def images(self, images: list) -> np.ndarray:
        """images: пътища или вече отворени изображения (PIL)."""
        from PIL import Image
        if self._image is None:
            self._image = self._load(self.image_model_name)
        opened = [im.convert("RGB") if hasattr(im, "convert") else Image.open(im).convert("RGB") for im in images]
        return self._normalize(np.asarray(self._image.encode(opened, convert_to_numpy=True), dtype=np.float32))

    def dissonance(self, titles: list[str], images: list) -> np.ndarray:
        """Δ дисонанс = 1 − косинусова близост между заглавието и миниатюрата (както в C1)."""
        return 1.0 - np.sum(self.text(titles) * self.images(images), axis=1)


# ---------------------------------------------------------------------------
# Повърхността, допусканията и делът π
# ---------------------------------------------------------------------------
@dataclass
class Params:
    intensity: list[str]
    feature_mean: dict[str, float]
    feature_sd: dict[str, float]
    delta_mean: float
    delta_sd: float
    coef: dict[str, float]
    grid_e: tuple[float, float]
    grid_d: tuple[float, float]
    lambda_base: tuple[float, float]
    zone_share: float
    scope: dict
    sources: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path = PARAMS_FILE) -> "Params":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})

    # ---- E и Δ в единиците на модела ----
    def e_parts(self, feats: dict[str, float]) -> dict[str, float]:
        """Приносът на всеки признак към E: z / 6 (E е средната на стандартизираните признаци)."""
        z = {k: (feats[k] - self.feature_mean[k]) / self.feature_sd[k]
             for k in self.intensity if self.feature_sd.get(k)}
        return {k: v / len(z) for k, v in z.items()}

    def e_value(self, feats: dict[str, float]) -> float:
        return float(sum(self.e_parts(feats).values()))

    def delta_value(self, raw: float) -> float:
        return (raw - self.delta_mean) / self.delta_sd

    # ---- формули 5.1–5.4 ----
    def surface(self, e, d):
        c = self.coef
        return c["(Constant)"] + c["E"] * e + c["Δ"] * d + c["E²"] * e**2 + c["Δ²"] * d**2 + c["E×Δ"] * e * d

    def net(self, e, d, le: float, ld: float):
        return self.surface(e, d) - (le * e**2 + ld * d**2)

    def optimum(self, le: float, ld: float) -> tuple[float, float, float]:
        """E*, Δ* по (5.4) и N в тях."""
        c = self.coef
        a = np.array([[2 * (c["E²"] - le), c["E×Δ"]], [c["E×Δ"], 2 * (c["Δ²"] - ld)]])
        e, d = np.linalg.solve(a, -np.array([c["E"], c["Δ"]]))
        return float(e), float(d), float(self.net(e, d, le, ld))


def lambda_grid(steps: int = LAMBDA_STEPS) -> list[tuple[float, float]]:
    """Сто комбинации, равномерно разпределени в правдоподобната област (Приложение 15)."""
    le = np.linspace(*LAMBDA_E_RANGE, steps)
    ld = np.linspace(*LAMBDA_D_RANGE, steps)
    return [(float(a), float(b)) for a in le for b in ld]


def inside(p: Params, e, d, alpha: float, lambdas=None, optimum: str = "analytic", one_sided: bool = True):
    """Масив (λ × точки): 1, ако точката е в препоръчаната област при допускане λ.

    По формула (5.5): N_λ(E, Δ) ≥ N*_λ − α·|N*_λ|. При one_sided=True (решение на автора
    от 17.12.2026) по оста на разминаването по-малкото се приравнява на оптималното: точка с Δ под
    оптималното Δ*_λ се оценява като при Δ*_λ, т.е. N_λ(E, max(Δ, Δ*_λ)). Причината е,
    че квадратичната цена λ_Δ·Δ² е симетрична и иначе системата би препоръчала повече
    разминаване, противно на първото следствие в Таблица 5.5.
    """
    lambdas = lambdas or lambda_grid()
    e, d = np.asarray(e, float), np.asarray(d, float)
    if optimum != "analytic":
        ge, gd = np.meshgrid(np.linspace(*p.grid_e, 120), np.linspace(*p.grid_d, 120))
    rows = []
    for le, ld in lambdas:
        if optimum == "analytic":
            e_star, d_star, n_star = p.optimum(le, ld)
        else:  # оптимумът от мрежата 120 × 120, както в C2
            grid_net = p.net(ge, gd, le, ld)
            b = np.unravel_index(np.argmax(grid_net), grid_net.shape)
            d_star, n_star = float(gd[b]), float(grid_net[b])
        d_eff = np.maximum(d, d_star) if one_sided else d
        rows.append(p.net(e, d_eff, le, ld) >= n_star - alpha * abs(n_star))
    return np.array(rows)


def share_pi(p: Params, e, d, alpha: float = ALPHA_WORK, **kw):
    """π: дял от правдоподобните допускания, при които точката е в препоръчаната област."""
    return inside(p, e, d, alpha, **kw).mean(axis=0)


def regions(p: Params, n: int = 120, **kw) -> dict:
    """Обвивката (обединението на петпроцентните зони) и областта с π = 1 при α = 0.30."""
    ge, gd = np.meshgrid(np.linspace(*p.grid_e, n), np.linspace(*p.grid_d, n))
    strict = inside(p, ge.ravel(), gd.ravel(), ALPHA_STRICT, **kw)
    work = inside(p, ge.ravel(), gd.ravel(), ALPHA_WORK, **kw)
    union = strict.any(axis=0)
    core = work.all(axis=0)
    def box(mask):
        if not mask.any():
            return None
        return {"E от": float(ge.ravel()[mask].min()), "E до": float(ge.ravel()[mask].max()),
                "Δ от": float(gd.ravel()[mask].min()), "Δ до": float(gd.ravel()[mask].max())}
    return {"обвивка": box(union), "π = 1": box(core),
            "точки π = 1": np.c_[ge.ravel()[core], gd.ravel()[core]]}


# ---------------------------------------------------------------------------
# Оценка на една единица и правилото за решение с три степени (т. 5.2)
# ---------------------------------------------------------------------------
@dataclass
class Evaluation:
    title: str
    features: dict[str, float]
    e_parts: dict[str, float]
    E: float
    delta_raw: float
    Δ: float
    pi: float
    pi_strict: float
    level: str
    message: str
    by_lambda_e: dict[float, float]
    gap: dict[str, float] | None


def evaluate(p: Params, lex: Lexicon, title: str, delta_raw: float, text: str = "",
             region: dict | None = None) -> Evaluation:
    feats = lex.features(title, text)
    parts = p.e_parts(feats)
    e = float(sum(parts.values()))
    d = p.delta_value(delta_raw)
    lambdas = lambda_grid()
    mask = inside(p, [e], [d], ALPHA_WORK, lambdas)[:, 0]
    pi = float(mask.mean())
    pi_strict = float(share_pi(p, [e], [d], ALPHA_STRICT)[0])
    by_le: dict[float, float] = {}
    for (le, _), ok in zip(lambdas, mask):
        by_le.setdefault(round(le, 3), []).append(bool(ok))
    by_le = {k: float(np.mean(v)) for k, v in by_le.items()}
    region = region or regions(p)
    pts = region["точки π = 1"]
    gap = None
    if len(pts):
        j = int(np.argmin((pts[:, 0] - e) ** 2 + (pts[:, 1] - d) ** 2))
        # разлика под една стъпка на мрежата е от дискретизацията, не недостиг
        step_e = (p.grid_e[1] - p.grid_e[0]) / 119
        step_d = (p.grid_d[1] - p.grid_d[0]) / 119
        ge_, gd_ = float(pts[j, 0] - e), float(pts[j, 1] - d)
        ge_ = 0.0 if abs(ge_) < step_e else ge_
        gd_ = 0.0 if abs(gd_) < step_d else gd_
        gap = {"по E (SD)": ge_, "по Δ (SD)": gd_, "разстояние (SD)": float(np.hypot(ge_, gd_))}
    if pi == 1.0:
        level, message = "π = 1", "В препоръчаната област при всяко правдоподобно допускане."
    elif pi == 0.0:
        level = "π = 0"
        message = "Извън препоръчаната област при всяко допускане."
        if gap:
            def word(x, more, less):
                return "" if abs(x) < 1e-9 else (f"{more} с {abs(x):.2f} SD" if x > 0 else f"{less} с {abs(x):.2f} SD")
            moves = [w for w in (word(gap["по E (SD)"], "повече интензитет", "по-малко интензитет"),
                                 word(gap["по Δ (SD)"], "повече разминаване", "по-малко разминаване")) if w]
            message += " До най-близката точка с π = 1: " + "; ".join(moves) + "."
    else:
        level = "0 < π < 1"
        yes = [k for k, v in by_le.items() if v > 0]
        message = (f"В областта при {pi:.0%} от допусканията; отговорът зависи от цената на интензитета "
                   f"(в областта при λ_E от {min(yes):.2f} до {max(yes):.2f}).")
    return Evaluation(title, feats, parts, e, float(delta_raw), d, pi, pi_strict, level, message, by_le, gap)


LABELS = {
    "обхват": "Видео платформа; двойки уеб заглавие ↔ видео от единадесет оператора, 07.2024–06.2026.",
    "допускания": f"λ_E ∈ [{LAMBDA_E_RANGE[0]}; {LAMBDA_E_RANGE[1]}], λ_Δ ∈ [{LAMBDA_D_RANGE[0]}; {LAMBDA_D_RANGE[1]}], "
                  f"сто комбинации; допустима загуба α = {ALPHA_WORK}; разминаване, по-малко от оптималното, се приравнява на оптималното.",
    "смисъл": "Системата подрежда алтернативи, а не предсказва резултат.",
}


def rank_key(r: Evaluation) -> tuple:
    """Подредба: по-голям дял π, после по-близо до областта с π = 1."""
    return (-r.pi, -r.pi_strict, r.gap["разстояние (SD)"] if r.gap else float("inf"))
