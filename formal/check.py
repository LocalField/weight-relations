"""Check proofs offline against the pinned, already-built mathlib checkout.

Set MATHLIB_ROOT to another checkout at the exact revision when reproducing.
This checker does not download dependencies or write to the supplied checkout.
"""
import os
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
REVISION = "c55e6e786f49471c72fbddbec5415808896aec1e"
MATHLIB = Path(os.environ.get("MATHLIB_ROOT", str(ROOT / ".lake/packages/mathlib"))).resolve()
TOOLCHAIN = "leanprover--lean4---v4.35.0-rc3"
LEAN = Path(os.environ.get("LEAN_BINARY",
    str(Path.home() / ".elan/toolchains" / TOOLCHAIN / "bin/lean")))


def main():
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=MATHLIB, text=True).strip()
    if revision != REVISION:
        raise SystemExit(f"mathlib revision mismatch: {revision}")
    if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "Mathlib", "Mathlib.lean"],
                      cwd=MATHLIB).returncode:
        raise SystemExit("mathlib tracked sources differ from the pinned revision")
    version = subprocess.check_output([str(LEAN), "--version"], text=True).strip()
    if "version 4.35.0-rc3" not in version:
        raise SystemExit(f"Lean version mismatch: {version}")
    built = MATHLIB / ".lake/build/lib/lean"
    if not (built / "Mathlib.olean").is_file():
        raise SystemExit("The pinned mathlib checkout needs its prebuilt oleans")
    check = ROOT / ".check"
    check.mkdir(exist_ok=True)
    dependencies = sorted(MATHLIB.parent.glob("*/.lake/build/lib/lean"))
    dependencies += sorted((MATHLIB / ".lake/packages").glob("*/.lake/build/lib/lean"))
    env = dict(os.environ, LEAN_PATH=os.pathsep.join(map(str, [check, built, *dependencies])))
    files = sys.argv[1:] or ["WeightRelations/Augmented.lean", "WeightRelations/Rope.lean",
                           "WeightRelations/Frequencies.lean", "WeightRelations/Witness.lean",
                           "WeightRelations/QKNorm.lean", "WeightRelations/Residual.lean",
                           "WeightRelations.lean", "AxiomAudit.lean"]
    records = []
    for name in files:
        source = ROOT / name
        target = check / Path(name).with_suffix(".olean")
        target.parent.mkdir(parents=True, exist_ok=True)
        result = subprocess.run([str(LEAN), "-o", str(target), str(source)], cwd=ROOT,
                                env=env, text=True, capture_output=True)
        print(result.stdout, end="")
        print(result.stderr, end="", file=sys.stderr)
        result.check_returncode()
        for names in re.findall(r"depends on axioms:\s*\[([^\]]*)\]", result.stdout):
            unknown = {name.strip() for name in names.split(",")} - {
                "propext", "Classical.choice", "Quot.sound", ""}
            if unknown:
                raise SystemExit(f"Unexpected axioms: {sorted(unknown)}")
        if "sorryAx" in result.stdout:
            raise SystemExit("A proof depends on sorryAx")
        if name == "AxiomAudit.lean":
            (check / "axiom-audit.txt").write_text(result.stdout)
        records.append({"source": name, "sha256": hashlib.sha256(source.read_bytes()).hexdigest()})
        print(f"checked {name}", flush=True)
    (check / "provenance.json").write_text(json.dumps({
        "lean": version, "mathlib_revision": revision, "mathlib_sources_clean": True,
        "mathlib_cache": str(built), "sources": records,
        "cache_scope": "Existing compiled dependencies reused; this check does not rebuild or attest their origin."
    }, indent=2) + "\n")
    print(f"{version}; mathlib {revision}")


if __name__ == "__main__":
    main()
