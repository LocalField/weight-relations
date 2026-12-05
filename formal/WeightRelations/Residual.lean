import Mathlib
import WeightRelations.QKNorm

/-!
# The residual-stream gauge of a pre-norm decoder

In a pre-norm decoder (Qwen2, Qwen3, Llama) every sublayer reads the residual stream through a
root-mean-square normalisation and adds its output back to the stream. With the norm gain folded
into the reading matrix, a sublayer reads `read *ᵥ rmsNorm ε (H s)` at every position `s`, applies
an arbitrary map `inner` (attention mixes positions, the MLP does not), writes the result back
through `write`, and adds it to `H t` (`Sublayer.apply`).

* `sublayer_gauge`: for orthogonal `Q`, reading through `read * Qᵀ` and writing through
  `Q * write` makes the sublayer `Q`-equivariant: it sends the rotated stream to the rotated
  output. Nothing about `inner` is used, so one statement covers attention and the MLP.
* `stack_gauge`, `logits_gauge`: the same for a stack of sublayers. A whole model with rotated
  embeddings (`E v ↦ Q *ᵥ E v`) and unembedding (`U ↦ U * Qᵀ`, final gain folded) has unchanged
  logits. This is the computational invariance of RMSNorm transformers used by SliceGPT
  (Ashkboos et al. 2024), stated here for an arbitrary inner computation.
* `orthogonal_of_sublayer_equivariant`: conversely, for `ε ≥ 0`, an invertible `A` (inverse `B`,
  used on the read side) that makes even the simplest sublayer `H ↦ H + rmsNorm ε H` equivariant
  is orthogonal. So the residual gauge group is exactly `O(d)`.
* `scale_not_sublayer_symmetry`: a global scale `c ≠ 1` is not a symmetry of a sublayer, although
  at `ε = 0` every read is blind to it (`rmsNorm_zero_smul`). A map from one model's stream into
  another's by a rotation and a scale therefore uses the scale as a calibration of the residual
  norm, not as a symmetry.

Scope: one `ε` for every norm, as in Qwen2/Qwen3 configs. Folding the final gain into the
unembedding unties tied embeddings unless `Q` commutes with that gain, so `E` and `U` are taken
untied.
-/

namespace WeightRelations

open Matrix

noncomputable section

section Residual

variable {T d : Type*} [Fintype d] [DecidableEq d]

/-- One pre-norm sublayer acting on a sequence of residual vectors `H : T → d → ℝ`: read every
position through `rmsNorm ε` and `read` (the norm gain folded into `read`), apply `inner` (any map;
attention may mix positions), write back through `write`, and add the result to the stream. -/
structure Sublayer (T d m k : Type*) where
  /-- The reading matrix, with the norm gain folded in. -/
  read : Matrix m d ℝ
  /-- Everything between reading and writing; arbitrary. -/
  inner : (T → m → ℝ) → T → k → ℝ
  /-- The writing matrix. -/
  write : Matrix d k ℝ

variable {m k : Type*} [Fintype k]

/-- The sublayer's action on the residual stream. -/
def Sublayer.apply (ε : ℝ) (S : Sublayer T d m k) (H : T → d → ℝ) : T → d → ℝ :=
  fun t => H t + S.write *ᵥ S.inner (fun s => S.read *ᵥ rmsNorm ε (H s)) t

/-- Change the residual basis by `A`, with `B` on the read side: read through `read * B`, write
through `A * write`. For a gauge transformation `B` is the inverse of `A`. -/
def Sublayer.transform (A B : Matrix d d ℝ) (S : Sublayer T d m k) : Sublayer T d m k :=
  ⟨S.read * B, S.inner, A * S.write⟩

/-- Apply a matrix at every position of a sequence. -/
def seqMap (A : Matrix d d ℝ) (H : T → d → ℝ) : T → d → ℝ := fun t => A *ᵥ H t

/-- **The residual gauge of one sublayer.** For orthogonal `Q`, the transformed sublayer sends the
rotated stream to the rotated output, for every inner computation. -/
theorem sublayer_gauge {Q : Matrix d d ℝ} (hQ : Qᵀ * Q = 1) (ε : ℝ) (S : Sublayer T d m k)
    (H : T → d → ℝ) :
    (S.transform Q Qᵀ).apply ε (seqMap Q H) = seqMap Q (S.apply ε H) := by
  have hread : (fun s => (S.read * Qᵀ) *ᵥ rmsNorm ε (Q *ᵥ H s)) =
      fun s => S.read *ᵥ rmsNorm ε (H s) := by
    funext s
    rw [rmsNorm_orthogonal hQ, mulVec_mulVec, Matrix.mul_assoc, hQ, Matrix.mul_one]
  funext t
  simp only [Sublayer.apply, Sublayer.transform, seqMap]
  rw [hread, mulVec_add, mulVec_mulVec]

/-- A sublayer with finite inner dimensions, so that sublayers of different shapes stack. -/
structure Layer (T d : Type*) where
  /-- Read dimension. -/
  m : ℕ
  /-- Write dimension. -/
  k : ℕ
  /-- The sublayer. -/
  S : Sublayer T d (Fin m) (Fin k)

/-- The transformed layer. -/
def Layer.transform (A B : Matrix d d ℝ) (L : Layer T d) : Layer T d :=
  ⟨L.m, L.k, L.S.transform A B⟩

/-- Run a stack of layers, first layer first. -/
def runStack (ε : ℝ) : List (Layer T d) → (T → d → ℝ) → T → d → ℝ
  | [], H => H
  | L :: Ls, H => runStack ε Ls (L.S.apply ε H)

/-- **The residual gauge of a stack.** -/
theorem stack_gauge {Q : Matrix d d ℝ} (hQ : Qᵀ * Q = 1) (ε : ℝ) (Ls : List (Layer T d))
    (H : T → d → ℝ) :
    runStack ε (Ls.map (Layer.transform Q Qᵀ)) (seqMap Q H) = seqMap Q (runStack ε Ls H) := by
  induction Ls generalizing H with
  | nil => rfl
  | cons L Ls ih =>
    simp only [List.map_cons, runStack, Layer.transform]
    rw [sublayer_gauge hQ, ih]

/-- The logits of a model: embed the tokens, run the stack, apply the final `rmsNorm` (gain folded
into `U`), unembed. -/
def logits {V : Type*} (ε : ℝ) (E : V → d → ℝ) (Ls : List (Layer T d)) (U : Matrix V d ℝ)
    (x : T → V) : T → V → ℝ :=
  fun t => U *ᵥ rmsNorm ε (runStack ε Ls (fun s => E (x s)) t)

/-- **The residual gauge of a whole model.** Rotating the embeddings, every sublayer and the
unembedding by an orthogonal `Q` leaves every logit unchanged. -/
theorem logits_gauge {V : Type*} {Q : Matrix d d ℝ} (hQ : Qᵀ * Q = 1) (ε : ℝ) (E : V → d → ℝ)
    (Ls : List (Layer T d)) (U : Matrix V d ℝ) (x : T → V) :
    logits ε (fun v => Q *ᵥ E v) (Ls.map (Layer.transform Q Qᵀ)) (U * Qᵀ) x =
      logits ε E Ls U x := by
  have hE : (fun s => Q *ᵥ E (x s)) = seqMap Q (fun s => E (x s)) := rfl
  funext t
  simp only [logits]
  rw [hE, stack_gauge hQ]
  simp only [seqMap]
  rw [rmsNorm_orthogonal hQ, mulVec_mulVec, Matrix.mul_assoc, hQ, Matrix.mul_one]

/-- The simplest sublayer, `H ↦ H + rmsNorm ε H`: read and write everything, inner identity. -/
def identityProbe : Sublayer Unit d d d := ⟨1, fun R => R, 1⟩

/-- **Only orthogonal maps are residual gauges.** For `ε ≥ 0`, if `A` has left inverse `B` and the
transformed probe sublayer is `A`-equivariant, then `A` is orthogonal. -/
theorem orthogonal_of_sublayer_equivariant {ε : ℝ} (hε : 0 ≤ ε) {A B : Matrix d d ℝ}
    (hBA : B * A = 1)
    (h : ∀ H : Unit → d → ℝ,
      (identityProbe.transform A B).apply ε (seqMap A H) = seqMap A (identityProbe.apply ε H)) :
    Aᵀ * A = 1 := by
  have hAB : A * B = 1 := mul_eq_one_comm.mp hBA
  have hn : ∀ v, rmsNorm ε (A *ᵥ v) = A *ᵥ rmsNorm ε v := by
    intro v
    have hv := congrFun (h fun _ => v) ()
    simp only [Sublayer.apply, Sublayer.transform, seqMap, identityProbe, Matrix.mul_one,
      Matrix.one_mul, one_mulVec, mulVec_add, add_right_inj, mulVec_mulVec, hAB] at hv
    exact hv
  apply transpose_mul_self_of_dot
  intro v
  by_cases hv : v = 0
  · simp [hv]
  have hAv : A *ᵥ v ≠ 0 := by
    intro h0
    apply hv
    have hBAv : B *ᵥ (A *ᵥ v) = v := by rw [mulVec_mulVec, hBA, one_mulVec]
    rw [← hBAv, h0, mulVec_zero]
  have hs : rmsScale ε (A *ᵥ v) = rmsScale ε v := by
    have h1 := hn v
    rw [rmsNorm, rmsNorm, mulVec_smul] at h1
    exact smul_left_injective ℝ hAv h1
  rw [rmsScale_def, rmsScale_def, _root_.inv_inj] at hs
  have h1 : 0 ≤ (A *ᵥ v) ⬝ᵥ (A *ᵥ v) / Fintype.card d + ε := by
    linarith [mean_sq_nonneg (A *ᵥ v)]
  have h2 : 0 ≤ v ⬝ᵥ v / Fintype.card d + ε := by linarith [mean_sq_nonneg v]
  have h3 := (Real.sqrt_inj h1 h2).mp hs
  have hcard : (Fintype.card d : ℝ) ≠ 0 := by
    rcases isEmpty_or_nonempty d with hd | hd
    · exact (hv (funext fun i => isEmptyElim i)).elim
    · exact_mod_cast Fintype.card_ne_zero
  have h4 : (A *ᵥ v) ⬝ᵥ (A *ᵥ v) / Fintype.card d = v ⬝ᵥ v / Fintype.card d := by linarith
  exact (div_left_inj' hcard).mp h4

/-- A sublayer that adds the fixed vector `b` at every position, whatever it reads. -/
def constSublayer (b : d → ℝ) : Sublayer T d d d := ⟨1, fun _ _ => b, 1⟩

/-- **A global scale is not a residual symmetry.** For `c ≠ 1` and a nonzero written vector, the
sublayer does not commute with scaling the stream by `c`, at every `ε`. -/
theorem scale_not_sublayer_symmetry (ε : ℝ) {c : ℝ} (hc : c ≠ 1) [Nonempty T] {b : d → ℝ}
    (hb : b ≠ 0) :
    ¬ ∀ H : T → d → ℝ,
      (constSublayer (T := T) b).apply ε (c • H) = c • (constSublayer (T := T) b).apply ε H := by
  intro h
  have key := congrFun (h 0) (Classical.arbitrary T)
  simp only [Sublayer.apply, constSublayer, smul_zero, Pi.zero_apply, zero_add, one_mulVec,
    Pi.smul_apply] at key
  have h1 : (1 - c) • b = 0 := by rw [sub_smul, one_smul, ← key, sub_self]
  rcases smul_eq_zero.mp h1 with h2 | h2
  · exact hc (by linarith)
  · exact hb h2

end Residual

end

end WeightRelations
