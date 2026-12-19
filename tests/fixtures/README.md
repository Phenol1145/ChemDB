# Test fixtures

* `obelix/all.csv` — first two rows are verbatim from OBELiX (CC BY 4.0,
  NRC-Mila/OBELiX @ 4eaac88); remaining rows are **synthetic** edge cases
  with fake `10.1000/test.*` DOIs.
* `liion/LiIonDatabase.csv` — entirely **synthetic** rows that mimic the
  Liverpool Ionics Dataset column layout (including a UTF-8 BOM, leading
  whitespace, a glass entry, an exact duplicate, a zero value, an
  unparseable value and an impossible temperature).
* `user/*` — a user CSV and JSON mapping for `chemdb ingest`.

None of these values should be used for science.
