"""Hand-crafted token features for the CRF baseline (Turkish-aware)."""
import re

DATE_RE = re.compile(r"^\d{1,2}[./]\d{1,2}[./]\d{2,4}")
TIME_RE = re.compile(r"^\d{1,2}[:.]\d{2}")


def _lower_tr(s: str) -> str:
    return s.replace("I", "ı").replace("İ", "i").lower()


def token_features(tokens: list[str], i: int) -> dict:
    w = tokens[i]
    lw = _lower_tr(w)
    f = {
        "bias": 1.0,
        "lower": lw,
        "pre3": lw[:3],
        "pre5": lw[:5],  # Turkish stems: prefix is more stable than suffix
        "suf3": lw[-3:],
        "is_title": w[:1].isupper(),
        "is_upper": w.isupper() and len(w) > 1,
        "has_digit": any(c.isdigit() for c in w),
        "has_apos": "'" in w or "’" in w,
        "looks_date": bool(DATE_RE.match(w)),
        "looks_time": bool(TIME_RE.match(w)) and not DATE_RE.match(w),
    }
    for off in (-2, -1, 1, 2):
        j = i + off
        if 0 <= j < len(tokens):
            lj = _lower_tr(tokens[j])
            f[f"{off}:lower"] = lj
            f[f"{off}:pre5"] = lj[:5]
            f[f"{off}:is_title"] = tokens[j][:1].isupper()
        else:
            f[f"{off}:pad"] = True
    return f


def sent_features(tokens: list[str]) -> list[dict]:
    return [token_features(tokens, i) for i in range(len(tokens))]
