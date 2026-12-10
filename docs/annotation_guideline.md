# Annotation guideline

The MedCase-TR annotation guideline (Turkish, v1, 10.12.2026) is kept as a shared document:

https://claude.ai/artifact/A8JtqDg9qi5fmf2aPuuapt

Summary of the rules that the code depends on:

- 7 labels: `TARİH`, `SAAT`, `BİRİM`, `KİŞİ_ROLÜ`, `İŞLEM`, `TANI`, `İLAÇ`.
- Flat annotation, no nested entities; BIO tags in exported files.
- An entity covers whole tokens, suffixes included ("Acil Servise").
- Verbs are never part of an entity; person names are not annotated.
- 10% of documents are double-annotated; agreement is token-level Cohen's kappa, target ≥ 0.80.
- Split 70/15/15 at case-file level.
