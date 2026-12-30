# Provenance

I directed the research and design of the project with the help of various AI systems for drafting, design,
implementation, critique, and proof building, with Claude AI as the main assistant.

— Brody

The proofs in `formal/` are checked by the Lean kernel. `formal/AxiomAudit.lean` prints the axioms of the principal
results, and `formal/check.py` rejects anything beyond `propext`, `Classical.choice` and `Quot.sound`. CI runs the Python
tests only; it does not rebuild the proofs. To check them, follow [formal/README.md](formal/README.md).

## Source of the files

This repository was cut on 2026-12-04, at v0.4, from a private development repository begun on 2026-11-08. Later work
was copied over on 2026-12-20, 2026-12-23 and 2026-12-29. The development history is not included; commit ids quoted
in `docs/`, `li-head-ranking/` and `prereg/binder-move-capacity.md` refer to it.

The binder experiment (finding 9) was run from the private copies of its files, and the hashes under `sources_sha256`
in `results/binder-move-*.json` are of those copies. The public `examples/binder_move_w1.py` differs from its private
copy in where it reads the sentences and prompt templates. It builds the same prompts (`prompts_sha256`) and, on the
recorded activations, the same statistics.

The held-out sentences of that experiment were written by a GPT model (OpenAI) and checked by a second GPT chat; the
eight development sentences were written by Claude. `prereg/binder-move-sentences.json` says how they were selected.
