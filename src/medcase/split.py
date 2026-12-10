"""Case-file-level train/dev/test split (70/15/15 by default)."""

import random

from .conll import Document


def split_by_case(
    docs: list[Document],
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> dict[str, list[Document]]:
    """Assign whole case files to splits so no case appears in two splits."""
    if abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError("ratios must sum to 1")
    case_ids = sorted({d.case_id for d in docs})
    rng = random.Random(seed)
    rng.shuffle(case_ids)

    n = len(case_ids)
    n_train = round(n * ratios[0])
    n_dev = round(n * ratios[1])
    if n >= 3:
        # keep at least one case in dev and test
        n_dev = max(n_dev, 1)
        n_train = min(n_train, n - n_dev - 1)
    groups = {
        "train": set(case_ids[:n_train]),
        "dev": set(case_ids[n_train : n_train + n_dev]),
        "test": set(case_ids[n_train + n_dev :]),
    }
    return {name: [d for d in docs if d.case_id in ids] for name, ids in groups.items()}
