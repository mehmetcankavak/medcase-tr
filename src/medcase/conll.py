"""Read and write MedCase-TR CoNLL files.

Format: one `token<TAB>tag` per line, a blank line between sentences.
Each document starts with `# doc_id = ...` and `# case_id = ...` comment lines.
"""

from dataclasses import dataclass, field
from pathlib import Path

from .labels import bio_errors, is_valid_tag


@dataclass
class Sentence:
    tokens: list[str]
    tags: list[str]


@dataclass
class Document:
    doc_id: str
    case_id: str
    sentences: list[Sentence] = field(default_factory=list)


class ConllError(ValueError):
    pass


def read_conll(path: str | Path) -> list[Document]:
    docs: list[Document] = []
    tokens: list[str] = []
    tags: list[str] = []

    def flush_sentence(lineno: int) -> None:
        if not tokens:
            return
        if not docs:
            raise ConllError(f"{path}:{lineno}: sentence before any '# doc_id' line")
        bad = bio_errors(tags)
        if bad:
            raise ConllError(
                f"{path}:{lineno}: invalid BIO sequence at token '{tokens[bad[0]]}' ({tags[bad[0]]})"
            )
        docs[-1].sentences.append(Sentence(tokens.copy(), tags.copy()))
        tokens.clear()
        tags.clear()

    pending_case: str | None = None
    lineno = 0
    with open(path, encoding="utf-8") as f:
        for lineno, raw in enumerate(f, start=1):
            line = raw.rstrip("\n")
            if line.startswith("#"):
                flush_sentence(lineno)
                key, _, value = line[1:].partition("=")
                key, value = key.strip(), value.strip()
                if key == "doc_id":
                    docs.append(Document(doc_id=value, case_id=pending_case or ""))
                    pending_case = None
                elif key == "case_id":
                    if docs and not docs[-1].case_id and not docs[-1].sentences:
                        docs[-1].case_id = value
                    else:
                        pending_case = value
                continue
            if not line.strip():
                flush_sentence(lineno)
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                raise ConllError(f"{path}:{lineno}: expected 'token<TAB>tag', got {line!r}")
            token, tag = parts
            if not is_valid_tag(tag):
                raise ConllError(f"{path}:{lineno}: unknown tag {tag!r}")
            tokens.append(token)
            tags.append(tag)
        flush_sentence(lineno + 1)

    for doc in docs:
        if not doc.case_id:
            raise ConllError(f"{path}: document {doc.doc_id} has no case_id")
    return docs


def write_conll(docs: list[Document], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for doc in docs:
            f.write(f"# doc_id = {doc.doc_id}\n# case_id = {doc.case_id}\n")
            for sent in doc.sentences:
                for token, tag in zip(sent.tokens, sent.tags):
                    f.write(f"{token}\t{tag}\n")
                f.write("\n")
