# Synthetic documents (v1)

All people, hospitals, dates and events here are invented by the MedCase-TR team.
They are not based on any real patient or real investigation.

- `cases.csv`: one row per document (doc_id, case_id, doc_type, doc_date, file).
- `CXX/*.txt`: plain-text documents, one file per document.
- `CXX/chronology.tsv`: the gold chronology of the case, written from the documents
  (date, time, event, source document). Used to evaluate event ordering in Project II.

Hospital names are fictional ("Kuzeykent Devlet Hastanesi").
