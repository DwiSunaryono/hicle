"""Plain names for the four views of past rows (context scales) and the seven models (learners) shown to users."""

SCALE_NAMES = {
    "short": "short window (last 5 rows)",
    "long": "long history (last 160 rows)",
    "joint": "short window + long history",
    "shortu": "short window + each unit's own baseline",
}

LEARNER_NAMES = {
    "hgb": "gradient boosting",
    "hgbw": "gradient boosting (rare classes weighted)",
    "lgb": "LightGBM",
    "lgbw": "LightGBM (rare classes weighted)",
    "et": "extra trees",
    "rfw": "random forest (rare classes weighted)",
    "lrw": "logistic regression (rare classes weighted)",
}


def describe(candidate: str) -> tuple[str, str]:
    """(view of past rows, model) for a candidate key such as ``shortu_lrw``."""
    scale, learner = candidate.split("_", 1)
    return SCALE_NAMES.get(scale, scale), LEARNER_NAMES.get(learner, learner)


def label(candidate: str) -> str:
    view, model = describe(candidate)
    return f"{model}, using {view}"
