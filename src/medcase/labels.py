"""Entity types and BIO tag set (annotation guideline v1)."""

ENTITY_TYPES = ["TARİH", "SAAT", "BİRİM", "KİŞİ_ROLÜ", "İŞLEM", "TANI", "İLAÇ"]

BIO_TAGS = ["O"] + [f"{prefix}-{t}" for t in ENTITY_TYPES for prefix in ("B", "I")]

TAG2ID = {tag: i for i, tag in enumerate(BIO_TAGS)}
ID2TAG = {i: tag for tag, i in TAG2ID.items()}


def is_valid_tag(tag: str) -> bool:
    return tag in TAG2ID


def bio_errors(tags: list[str]) -> list[int]:
    """Positions where an I- tag does not continue an entity of the same type."""
    errors = []
    prev = "O"
    for i, tag in enumerate(tags):
        if tag.startswith("I-"):
            etype = tag[2:]
            if prev == "O" or prev[2:] != etype:
                errors.append(i)
        prev = tag
    return errors
