# Provenance

I directed the research and design of the project with the help of various AI systems for drafting, design,
implementation, critique, and proof building, with Claude AI as the main assistant.

— Brody

The proofs in `formal/` are checked by the Lean kernel. `formal/AxiomAudit.lean` prints the axioms of the principal
results, and `formal/check.py` rejects anything beyond `propext`, `Classical.choice` and `Quot.sound`. CI runs the Python
tests only; it does not rebuild the proofs. To check them, follow [formal/README.md](formal/README.md).

## Source of the files

This repository was cut on 2026-12-04, at v0.4, from a private development repository begun on 2026-11-08. Later work
was copied over on 2026-12-20 and 2026-12-23. The development history is not included; commit ids quoted in `docs/` and
`li-head-ranking/` refer to it.
