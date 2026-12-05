import Mathlib
import WeightRelations.Frequencies

/-!
# Qwen3 per-head QK normalisation and the RoPE gauge

Qwen3 applies to each head's query and key a root-mean-square normalisation with stabiliser `ε`
(`rms_norm_eps`), then a learned diagonal gain (`q_norm.weight`, `k_norm.weight`), then RoPE.
For pre-normalisation head vectors `u`, `v` at positions `s`, `t`, the pre-softmax score is, up to
the fixed factor `1/√d`, `normScore ε (qkKernel gq gk θ (t - s)) u v` (`qwen3_score_eq`), where
`qkKernel gq gk θ δ = diagonal gq * rope θ δ * diagonal gk`.

A gauge transformation replaces the query and key reading matrices `Wq`, `Wk` by `A * Wq` and
`B * Wk`; on head vectors it is `u ↦ A *ᵥ u`, `v ↦ B *ᵥ v`. Without the normalisation the gauge
is the plane commutant of `Rope.lean` (`aI + bJ` on each frequency plane). With it:

* `rmsNorm_orthogonal`: orthogonal maps commute with the normalisation.
* `orthogonal_of_score_invariant`: for `ε > 0`, if `(A, B)` leaves every score against one
  invertible kernel unchanged, even when the transformed scores use another kernel, then `A` and
  `B` are orthogonal. `normScore_scale_invariant_of_eps_zero` shows that `ε > 0` is needed:
  without it every positive rescaling is a symmetry.
* `qknorm_gauge_of_offsets_zero_one`: for nonzero gains and distinct RoPE angles in `(0, π)`, if
  `(A, B)` preserves every score at offsets `0` and `1` alone, then on each frequency plane `A` and
  `B` are one rotation conjugated into the query and key gain frames (`gainConj`), and that rotation
  is the identity or a half-turn unless both gains are pair-symmetric on the plane
  (`PairSymmetric`). `gainConj_score_invariant` is the converse at every real offset, so
  `qknorm_gauge_int_iff` (integer offsets, i.e. token positions) and `qknorm_gauge_iff` (real
  offsets) are both equivalences.
* `qknorm_gauge_sign_iff`: if no plane has pair-symmetric gains on both sides, the gauge over
  integer offsets is exactly one sign per plane.
* `qwen3_qknorm_gauge_iff`: the integer-offset classification at the plain frequencies
  `base ^ (-j/n)`.
* `witness_*`: the rotation branch is inhabited, the gain condition is not vacuous, and the
  stabiliser is load-bearing.

The `Fin 2 × ι` coordinates are the half-split pairs `(j, j + n)` of `Rope.lean`. In Qwen3 the
gain vector is shared by all heads of a layer and `B` is shared by the query heads of a GQA group;
both points are bookkeeping on top of the per-head statements proved here.
-/

namespace WeightRelations

open Matrix

noncomputable section

/-! ## Root-mean-square normalisation -/

section Norm

variable {n : Type*} [Fintype n]

/-- The inverse root-mean-square factor `1 / √(mean(v²) + ε)`. -/
def rmsScale (ε : ℝ) (v : n → ℝ) : ℝ :=
  (Real.sqrt (v ⬝ᵥ v / Fintype.card n + ε))⁻¹

/-- Root-mean-square normalisation with stabiliser `ε`, before the learned gain. -/
def rmsNorm (ε : ℝ) (v : n → ℝ) : n → ℝ := rmsScale ε v • v

/-- The score after normalising both sides, for an arbitrary kernel. -/
def normScore (ε : ℝ) (K : Matrix n n ℝ) (u v : n → ℝ) : ℝ :=
  rmsNorm ε u ⬝ᵥ (K *ᵥ rmsNorm ε v)

lemma rmsScale_def (ε : ℝ) (v : n → ℝ) :
    rmsScale ε v = (Real.sqrt (v ⬝ᵥ v / Fintype.card n + ε))⁻¹ := rfl

lemma dot_self_nonneg (v : n → ℝ) : 0 ≤ v ⬝ᵥ v :=
  Finset.sum_nonneg fun i _ => mul_self_nonneg (v i)

lemma mean_sq_nonneg (v : n → ℝ) : 0 ≤ v ⬝ᵥ v / Fintype.card n :=
  div_nonneg (dot_self_nonneg v) (Nat.cast_nonneg _)

lemma rmsScale_pos {ε : ℝ} (hε : 0 < ε) (v : n → ℝ) : 0 < rmsScale ε v :=
  inv_pos.mpr (Real.sqrt_pos.mpr (by linarith [mean_sq_nonneg v]))

lemma rmsScale_smul (ε c : ℝ) (v : n → ℝ) :
    rmsScale ε (c • v) = (Real.sqrt (c ^ 2 * (v ⬝ᵥ v / Fintype.card n) + ε))⁻¹ := by
  rw [rmsScale_def, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul]
  congr 2
  ring

lemma normScore_eq (ε : ℝ) (K : Matrix n n ℝ) (u v : n → ℝ) :
    normScore ε K u v = rmsScale ε u * (rmsScale ε v * (u ⬝ᵥ (K *ᵥ v))) := by
  simp only [normScore, rmsNorm, mulVec_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul]
  ring

lemma dot_left_mulVec (A : Matrix n n ℝ) (x w : n → ℝ) :
    (A *ᵥ x) ⬝ᵥ w = x ⬝ᵥ (Aᵀ *ᵥ w) := by
  rw [dotProduct_mulVec x Aᵀ w, vecMul_transpose]

lemma normScore_swap (ε : ℝ) (K : Matrix n n ℝ) (u v : n → ℝ) :
    normScore ε K u v = normScore ε Kᵀ v u := by
  unfold normScore
  rw [dotProduct_comm, dot_left_mulVec]

/-- Cross-multiplication for two nonzero denominators. -/
lemma inv_mul_cross {x y P Q : ℝ} (hx : x ≠ 0) (hy : y ≠ 0) (h : x⁻¹ * P = y⁻¹ * Q) :
    P * y = Q * x := by
  calc P * y = (x⁻¹ * x) * (P * y) := by rw [inv_mul_cancel₀ hx, one_mul]
    _ = (x⁻¹ * P) * (x * y) := by ring
    _ = (y⁻¹ * Q) * (x * y) := by rw [h]
    _ = (y⁻¹ * y) * (Q * x) := by ring
    _ = Q * x := by rw [inv_mul_cancel₀ hy, one_mul]

variable [DecidableEq n]

omit [DecidableEq n] in
lemma dot_mulVec_mulVec (A : Matrix n n ℝ) (u v : n → ℝ) :
    (A *ᵥ u) ⬝ᵥ (A *ᵥ v) = u ⬝ᵥ ((Aᵀ * A) *ᵥ v) := by
  rw [dot_left_mulVec, mulVec_mulVec]

lemma rmsScale_orthogonal {A : Matrix n n ℝ} (hA : Aᵀ * A = 1) (ε : ℝ) (v : n → ℝ) :
    rmsScale ε (A *ᵥ v) = rmsScale ε v := by
  rw [rmsScale_def, rmsScale_def, dot_mulVec_mulVec, hA, one_mulVec]

/-- Orthogonal maps commute with root-mean-square normalisation. -/
theorem rmsNorm_orthogonal {A : Matrix n n ℝ} (hA : Aᵀ * A = 1) (ε : ℝ) (v : n → ℝ) :
    rmsNorm ε (A *ᵥ v) = A *ᵥ rmsNorm ε v := by
  rw [rmsNorm, rmsNorm, rmsScale_orthogonal hA, mulVec_smul]

lemma normScore_orthogonal {A B : Matrix n n ℝ} (hA : Aᵀ * A = 1) (hB : Bᵀ * B = 1)
    (ε : ℝ) (K : Matrix n n ℝ) (u v : n → ℝ) :
    normScore ε K (A *ᵥ u) (B *ᵥ v) = normScore ε (Aᵀ * K * B) u v := by
  unfold normScore
  rw [rmsNorm_orthogonal hA, rmsNorm_orthogonal hB, dot_left_mulVec]
  simp only [mulVec_mulVec, Matrix.mul_assoc]

/-- Scores against all inputs determine the kernel. -/
lemma normScore_injective {ε : ℝ} (hε : 0 < ε) {M K : Matrix n n ℝ}
    (h : ∀ u v, normScore ε M u v = normScore ε K u v) : M = K := by
  ext i j
  have e := h (Pi.single i 1) (Pi.single j 1)
  rw [normScore_eq, normScore_eq, mulVec_single_one, mulVec_single_one,
    single_one_dotProduct, single_one_dotProduct, ← mul_assoc, ← mul_assoc] at e
  have hpos := mul_pos (rmsScale_pos hε (Pi.single i (1 : ℝ) : n → ℝ))
    (rmsScale_pos hε (Pi.single j (1 : ℝ) : n → ℝ))
  simpa [col_apply] using mul_left_cancel₀ hpos.ne' e

/-! ## The stabiliser forces orthogonality -/

/-- Two scalings separate the stabiliser from the length: the algebraic core of the converse. -/
lemma eq_of_two_scales {ε m m' F G : ℝ} (hε : 0 < ε) (hm : 0 ≤ m) (hm' : 0 ≤ m') (hG : G ≠ 0)
    (h1 : F * Real.sqrt (m + ε) = G * Real.sqrt (m' + ε))
    (h4 : F * Real.sqrt (4 * m + ε) = G * Real.sqrt (4 * m' + ε)) : m' = m := by
  have s1 : F ^ 2 * (m + ε) = G ^ 2 * (m' + ε) := by
    have := congrArg (· ^ 2) h1
    simpa only [mul_pow, Real.sq_sqrt (by linarith : (0 : ℝ) ≤ m + ε),
      Real.sq_sqrt (by linarith : (0 : ℝ) ≤ m' + ε)] using this
  have s4 : F ^ 2 * (4 * m + ε) = G ^ 2 * (4 * m' + ε) := by
    have := congrArg (· ^ 2) h4
    simpa only [mul_pow, Real.sq_sqrt (by linarith : (0 : ℝ) ≤ 4 * m + ε),
      Real.sq_sqrt (by linarith : (0 : ℝ) ≤ 4 * m' + ε)] using this
  have hFG : F ^ 2 = G ^ 2 := by
    have h3 : (F ^ 2 - G ^ 2) * (3 * ε) = 0 := by linear_combination 4 * s1 - s4
    have := (mul_eq_zero.mp h3).resolve_right (mul_pos (by norm_num) hε).ne'
    linarith
  have h5 : G ^ 2 * (m - m') = 0 := by linear_combination s1 - (m + ε) * hFG
  have := (mul_eq_zero.mp h5).resolve_left (pow_ne_zero 2 hG)
  linarith

/-- With `ε > 0`, preserving every score against an invertible kernel forces the query map to
preserve the mean square. -/
lemma mean_sq_mulVec_of_score_invariant {ε : ℝ} (hε : 0 < ε) {K K' A B : Matrix n n ℝ}
    (hK : K.det ≠ 0)
    (h : ∀ u v, normScore ε K' (A *ᵥ u) (B *ᵥ v) = normScore ε K u v) (u : n → ℝ) :
    (A *ᵥ u) ⬝ᵥ (A *ᵥ u) / Fintype.card n = u ⬝ᵥ u / Fintype.card n := by
  by_cases hu : u = 0
  · simp [hu]
  have hKu : Kᵀ *ᵥ u ≠ 0 := by
    intro h0
    apply hK
    rw [← det_transpose]
    exact exists_mulVec_eq_zero_iff.mp ⟨u, hu, h0⟩
  have hY : u ⬝ᵥ (K *ᵥ (Kᵀ *ᵥ u)) ≠ 0 := by
    rw [dotProduct_mulVec u K, ← mulVec_transpose]
    exact fun h0 => hKu (dotProduct_self_eq_zero.mp h0)
  have hsv := rmsScale_pos hε (Kᵀ *ᵥ u)
  have e1 := h u (Kᵀ *ᵥ u)
  have e2 := h ((2 : ℝ) • u) (Kᵀ *ᵥ u)
  rw [normScore_eq, normScore_eq] at e1 e2
  rw [mulVec_smul, smul_dotProduct, smul_dotProduct, smul_eq_mul, smul_eq_mul,
    rmsScale_smul ε 2 (A *ᵥ u), rmsScale_smul ε 2 u] at e2
  rw [rmsScale_def ε (A *ᵥ u), rmsScale_def ε u] at e1
  have hm := mean_sq_nonneg u
  have hmA := mean_sq_nonneg (A *ᵥ u)
  generalize (A *ᵥ u) ⬝ᵥ (K' *ᵥ (B *ᵥ (Kᵀ *ᵥ u))) = X at e1 e2
  generalize u ⬝ᵥ (K *ᵥ (Kᵀ *ᵥ u)) = Y at e1 e2 hY
  generalize rmsScale ε (B *ᵥ (Kᵀ *ᵥ u)) = sB at e1 e2
  generalize rmsScale ε (Kᵀ *ᵥ u) = sv at e1 e2 hsv
  generalize u ⬝ᵥ u / (Fintype.card n : ℝ) = m at e1 e2 hm ⊢
  generalize (A *ᵥ u) ⬝ᵥ (A *ᵥ u) / (Fintype.card n : ℝ) = mA at e1 e2 hmA ⊢
  have pos : ∀ t, 0 ≤ t → Real.sqrt (t + ε) ≠ 0 :=
    fun t ht => (Real.sqrt_pos.mpr (by linarith)).ne'
  have h1 := inv_mul_cross (pos _ hmA) (pos _ hm) e1
  have h2 := inv_mul_cross (pos _ (by positivity)) (pos _ (by positivity)) e2
  rw [show (2 : ℝ) ^ 2 = 4 by norm_num] at h2
  exact eq_of_two_scales hε hm hmA (mul_ne_zero hsv.ne' hY) h1 (by linear_combination h2 / 2)

/-- A linear map preserving every squared length is orthogonal (polarisation). -/
lemma transpose_mul_self_of_dot {A : Matrix n n ℝ}
    (h : ∀ u, (A *ᵥ u) ⬝ᵥ (A *ᵥ u) = u ⬝ᵥ u) : Aᵀ * A = 1 := by
  have hp : ∀ u w, (A *ᵥ u) ⬝ᵥ (A *ᵥ w) = u ⬝ᵥ w := by
    intro u w
    have h1 := h (u + w)
    simp only [mulVec_add, add_dotProduct, dotProduct_add] at h1
    rw [h u, h w, dotProduct_comm (A *ᵥ w) (A *ᵥ u), dotProduct_comm w u] at h1
    linarith
  ext i j
  have e := hp (Pi.single i 1) (Pi.single j 1)
  rw [mulVec_single_one, mulVec_single_one, single_one_dotProduct, Pi.single_apply] at e
  rw [Matrix.mul_apply, one_apply, ← e]
  simp [dotProduct, col_apply]

lemma transpose_mul_self_of_score_invariant {ε : ℝ} (hε : 0 < ε) {K K' A B : Matrix n n ℝ}
    (hK : K.det ≠ 0)
    (h : ∀ u v, normScore ε K' (A *ᵥ u) (B *ᵥ v) = normScore ε K u v) : Aᵀ * A = 1 := by
  apply transpose_mul_self_of_dot
  intro u
  rcases Nat.eq_zero_or_pos (Fintype.card n) with h0 | hpos
  · haveI := Fintype.card_eq_zero_iff.mp h0
    simp [dotProduct]
  · exact (div_left_inj' (Nat.cast_pos.mpr hpos).ne').mp
      (mean_sq_mulVec_of_score_invariant hε hK h u)

/-- **The converse.** With `ε > 0`, if transforming the pre-normalisation query and key vectors by
`A` and `B` leaves every score against an invertible kernel `K` unchanged, where the transformed
scores may use any kernel `K'` (so gains may change too), then `A` and `B` are orthogonal. -/
theorem orthogonal_of_score_invariant {ε : ℝ} (hε : 0 < ε) {K K' A B : Matrix n n ℝ}
    (hK : K.det ≠ 0)
    (h : ∀ u v, normScore ε K' (A *ᵥ u) (B *ᵥ v) = normScore ε K u v) :
    A ∈ orthogonalGroup n ℝ ∧ B ∈ orthogonalGroup n ℝ := by
  refine ⟨(mem_orthogonalGroup_iff' _ ℝ).mpr (transpose_mul_self_of_score_invariant hε hK h),
    (mem_orthogonalGroup_iff' _ ℝ).mpr (transpose_mul_self_of_score_invariant (K := Kᵀ) (K' := K'ᵀ)
      (B := A) hε (by rwa [det_transpose]) fun v u => ?_)⟩
  rw [← normScore_swap, ← normScore_swap]
  exact h u v

omit [DecidableEq n] in
/-- Without the stabiliser, every positive rescaling commutes with the normalisation. -/
lemma rmsNorm_zero_smul {c : ℝ} (hc : 0 < c) (v : n → ℝ) : rmsNorm 0 (c • v) = rmsNorm 0 v := by
  rw [rmsNorm, rmsNorm, rmsScale_smul, rmsScale_def, add_zero, add_zero,
    Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq hc.le, smul_smul, mul_inv,
    mul_comm c⁻¹, mul_assoc, inv_mul_cancel₀ hc.ne', mul_one]

/-- **Witness: the stabiliser is load-bearing.** At `ε = 0` the non-orthogonal map `2 • 1`
preserves every score for every kernel. -/
theorem normScore_scale_invariant_of_eps_zero [Nonempty n] :
    (∀ (K : Matrix n n ℝ) (u v : n → ℝ),
      normScore 0 K (((2 : ℝ) • (1 : Matrix n n ℝ)) *ᵥ u) (((2 : ℝ) • (1 : Matrix n n ℝ)) *ᵥ v) =
        normScore 0 K u v) ∧
      (2 : ℝ) • (1 : Matrix n n ℝ) ∉ orthogonalGroup n ℝ := by
  refine ⟨fun K u v => ?_, fun hmem => ?_⟩
  · simp only [normScore, smul_mulVec, one_mulVec, rmsNorm_zero_smul (by norm_num : (0 : ℝ) < 2)]
  · have h1 := (mem_orthogonalGroup_iff _ ℝ).mp hmem
    obtain ⟨i⟩ := ‹Nonempty n›
    have e := congrFun (congrFun h1 i) i
    simp [Matrix.mul_apply, one_apply] at e
    norm_num at e

end Norm

/-! ## The gauge on the gained, rotated kernel -/

section Gauge

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- Gain, RoPE at relative offset `δ`, gain. -/
def qkKernel (gq gk : Fin 2 × ι → ℝ) (θ : ι → ℝ) (δ : ℝ) :
    Matrix (Fin 2 × ι) (Fin 2 × ι) ℝ :=
  diagonal gq * rope θ δ * diagonal gk

/-- Equal gain magnitudes on the two coordinates of frequency plane `i`. -/
def PairSymmetric (g : Fin 2 × ι → ℝ) (i : ι) : Prop :=
  g (0, i) ^ 2 = g (1, i) ^ 2

/-- A plane-wise scaled rotation, transposed and conjugated into the frame of the gain `g`. -/
def gainConj (g : Fin 2 × ι → ℝ) (a b : ι → ℝ) : Matrix (Fin 2 × ι) (Fin 2 × ι) ℝ :=
  diagonal (fun p => (g p)⁻¹) * (blockDiagonal fun i => scaledRotation (a i) (b i))ᵀ *
    diagonal g

lemma rotation_zero : rotation 0 = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [rotation]

omit [Fintype ι] in
lemma rope_zero (θ : ι → ℝ) : rope θ 0 = 1 := by
  simp only [rope, zero_mul, rotation_zero]
  exact blockDiagonal_one

lemma rotation_transpose_mul_rotation (s t : ℝ) :
    (rotation s)ᵀ * rotation t = rotation (t - s) := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [rotation, Matrix.mul_apply, Fin.sum_univ_two, Real.cos_sub, Real.sin_sub] <;> ring

lemma rope_transpose_mul_rope (θ : ι → ℝ) (s t : ℝ) :
    (rope θ s)ᵀ * rope θ t = rope θ (t - s) := by
  simp only [rope, blockDiagonal_transpose, ← blockDiagonal_mul, rotation_transpose_mul_rotation,
    sub_mul]

/-- The Qwen3 score at query position `s` and key position `t`, before the factor `1/√d`. -/
theorem qwen3_score_eq (ε : ℝ) (gq gk : Fin 2 × ι → ℝ) (θ : ι → ℝ) (s t : ℝ)
    (u v : Fin 2 × ι → ℝ) :
    (rope θ s *ᵥ (diagonal gq *ᵥ rmsNorm ε u)) ⬝ᵥ (rope θ t *ᵥ (diagonal gk *ᵥ rmsNorm ε v)) =
      normScore ε (qkKernel gq gk θ (t - s)) u v := by
  rw [normScore, qkKernel, dot_left_mulVec, dot_left_mulVec, diagonal_transpose,
    ← rope_transpose_mul_rope]
  simp only [mulVec_mulVec, Matrix.mul_assoc]

section Diagonal

variable {m : Type*} [Fintype m] [DecidableEq m]

lemma diag_inv_mul {g : m → ℝ} (hg : ∀ p, g p ≠ 0) :
    diagonal (fun p => (g p)⁻¹) * diagonal g = 1 := by
  rw [diagonal_mul_diagonal]
  simp [hg]

lemma diag_mul_inv {g : m → ℝ} (hg : ∀ p, g p ≠ 0) :
    diagonal g * diagonal (fun p => (g p)⁻¹) = 1 := by
  rw [diagonal_mul_diagonal]
  simp [hg]

/-- Conjugating by a symmetric invertible `D`: `D⁻¹ Sᵀ D` is orthogonal iff `S` preserves `D²`. -/
lemma conj_orthogonal_iff {D Di S : Matrix m m ℝ} (hl : Di * D = 1) (hr : D * Di = 1)
    (hD : Dᵀ = D) (hDi : Diᵀ = Di) :
    (Di * Sᵀ * D) * (Di * Sᵀ * D)ᵀ = 1 ↔ Sᵀ * (D * D) * S = D * D := by
  have ht : (Di * Sᵀ * D)ᵀ = D * S * Di := by
    rw [transpose_mul, transpose_mul, hD, hDi, transpose_transpose, Matrix.mul_assoc]
  rw [ht]
  constructor
  · intro h
    calc Sᵀ * (D * D) * S = (D * Di) * (Sᵀ * (D * D) * S) * (Di * D) := by
          rw [hr, hl, Matrix.one_mul, Matrix.mul_one]
      _ = D * (Di * Sᵀ * D * (D * S * Di)) * D := by simp only [Matrix.mul_assoc]
      _ = D * D := by rw [h, Matrix.mul_one]
  · intro h
    calc Di * Sᵀ * D * (D * S * Di) = Di * (Sᵀ * (D * D) * S) * Di := by
          simp only [Matrix.mul_assoc]
      _ = (Di * D) * (D * Di) := by rw [h]; simp only [Matrix.mul_assoc]
      _ = 1 := by rw [hl, hr, Matrix.one_mul]

end Diagonal

lemma scaledRotation_transpose_mul_diagonal_mul (a b : ℝ) (w : Fin 2 → ℝ) :
    (scaledRotation a b)ᵀ * diagonal w * scaledRotation a b =
      !![a ^ 2 * w 0 + b ^ 2 * w 1, a * b * (w 1 - w 0);
        a * b * (w 1 - w 0), b ^ 2 * w 0 + a ^ 2 * w 1] := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [scaledRotation, Matrix.mul_apply, Fin.sum_univ_two, diagonal] <;> ring

/-- **The two-by-two core.** A scaled rotation preserves a positive diagonal form iff it is a
rotation, and a proper (non-half-turn) one only when the two weights agree. -/
lemma scaledRotation_preserves_diagonal_iff (a b : ℝ) {w : Fin 2 → ℝ} (h0 : 0 < w 0) :
    (scaledRotation a b)ᵀ * diagonal w * scaledRotation a b = diagonal w ↔
      a ^ 2 + b ^ 2 = 1 ∧ (b ≠ 0 → w 0 = w 1) := by
  rw [scaledRotation_transpose_mul_diagonal_mul]
  constructor
  · intro h
    have e00 := congrFun (congrFun h 0) 0
    have e01 := congrFun (congrFun h 0) 1
    have e11 := congrFun (congrFun h 1) 1
    simp only [of_apply, cons_val', cons_val_zero, cons_val_one, empty_val',
      cons_val_fin_one, diagonal_apply_eq, diagonal_apply_ne _ zero_ne_one] at e00 e01 e11
    by_cases hw : w 0 = w 1
    · refine ⟨?_, fun _ => hw⟩
      have : (a ^ 2 + b ^ 2 - 1) * w 0 = 0 := by rw [← hw] at e00; linear_combination e00
      have := (mul_eq_zero.mp this).resolve_right h0.ne'
      linarith
    · have hab : a * b = 0 := by
        have : a * b * (w 1 - w 0) = 0 := e01
        exact (mul_eq_zero.mp this).resolve_right (sub_ne_zero.mpr (Ne.symm hw))
      have hdiff : (a ^ 2 - b ^ 2 - 1) * (w 0 - w 1) = 0 := by linear_combination e00 - e11
      have hab2 : a ^ 2 - b ^ 2 = 1 := by
        have := (mul_eq_zero.mp hdiff).resolve_right (sub_ne_zero.mpr hw)
        linarith
      have hb : b = 0 := by
        rcases mul_eq_zero.mp hab with ha | hb
        · rw [ha] at hab2; nlinarith [sq_nonneg b]
        · exact hb
      exact ⟨by rw [hb] at hab2 ⊢; linarith, fun hb' => absurd hb hb'⟩
  · rintro ⟨hn, hsym⟩
    by_cases hb : b = 0
    · subst hb
      have ha : a ^ 2 = 1 := by linarith
      ext i j
      fin_cases i <;> fin_cases j <;> simp [diagonal, ha]
    · have hw := hsym hb
      ext i j
      fin_cases i <;> fin_cases j <;> simp [diagonal, hw]
      all_goals linear_combination (w 1) * hn

lemma blockDiagonal_mul_transpose_eq_one_iff (M : ι → Matrix (Fin 2) (Fin 2) ℝ) :
    blockDiagonal M * (blockDiagonal M)ᵀ = 1 ↔ ∀ i, M i * (M i)ᵀ = 1 := by
  rw [blockDiagonal_transpose, ← blockDiagonal_mul, ← blockDiagonal_one,
    blockDiagonal_injective.eq_iff, funext_iff]
  rfl

lemma gainConj_eq (g : Fin 2 × ι → ℝ) (a b : ι → ℝ) :
    gainConj g a b = blockDiagonal fun i => diagonal (fun k => (g (k, i))⁻¹) *
      (scaledRotation (a i) (b i))ᵀ * diagonal (fun k => g (k, i)) := by
  have hd : ∀ f : Fin 2 × ι → ℝ,
      diagonal f = blockDiagonal fun i => diagonal fun k => f (k, i) :=
    fun f => by rw [blockDiagonal_diagonal]
  rw [gainConj, hd g, hd (fun p => (g p)⁻¹), blockDiagonal_transpose, ← blockDiagonal_mul,
    ← blockDiagonal_mul]

/-- When the conjugated rotation is orthogonal: plane by plane, a unit rotation that is the
identity or a half-turn unless the gain is pair-symmetric there. -/
lemma gainConj_orthogonal_iff {g : Fin 2 × ι → ℝ} (hg : ∀ p, g p ≠ 0) (a b : ι → ℝ) :
    gainConj g a b * (gainConj g a b)ᵀ = 1 ↔
      ∀ i, a i ^ 2 + b i ^ 2 = 1 ∧ (b i ≠ 0 → PairSymmetric g i) := by
  rw [gainConj_eq, blockDiagonal_mul_transpose_eq_one_iff]
  refine forall_congr' fun i => ?_
  rw [conj_orthogonal_iff (diag_inv_mul fun k => hg (k, i)) (diag_mul_inv fun k => hg (k, i))
      (diagonal_transpose _) (diagonal_transpose _), diagonal_mul_diagonal,
    scaledRotation_preserves_diagonal_iff (a i) (b i) (mul_self_pos.mpr (hg (0, i)))]
  simp only [PairSymmetric, sq]

lemma scaledRotation_transpose_mul_self (a b : ℝ) :
    (scaledRotation a b)ᵀ * scaledRotation a b = (a ^ 2 + b ^ 2) • 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [scaledRotation, Matrix.mul_apply, Fin.sum_univ_two] <;> ring

lemma planeRotation_transpose_mul_self {a b : ι → ℝ} (h : ∀ i, a i ^ 2 + b i ^ 2 = 1) :
    (blockDiagonal fun i => scaledRotation (a i) (b i))ᵀ *
      (blockDiagonal fun i => scaledRotation (a i) (b i)) = 1 := by
  rw [blockDiagonal_transpose, ← blockDiagonal_mul, ← blockDiagonal_one]
  congr 1
  funext i
  rw [scaledRotation_transpose_mul_self, h i, one_smul]
  rfl

variable (θ : ι → ℝ)

lemma conj_rope_eq {gq gk : Fin 2 × ι → ℝ} (hq : ∀ p, gq p ≠ 0) (hk : ∀ p, gk p ≠ 0)
    {A B : Matrix (Fin 2 × ι) (Fin 2 × ι) ℝ} {δ : ℝ}
    (h : Aᵀ * qkKernel gq gk θ δ * B = qkKernel gq gk θ δ) :
    (diagonal (fun p => (gq p)⁻¹) * Aᵀ * diagonal gq) * rope θ δ *
      (diagonal gk * B * diagonal (fun p => (gk p)⁻¹)) = rope θ δ := by
  have hδ := h
  simp only [qkKernel] at hδ
  calc _ = diagonal (fun p => (gq p)⁻¹) * (Aᵀ * (diagonal gq * rope θ δ * diagonal gk) * B) *
          diagonal (fun p => (gk p)⁻¹) := by simp only [Matrix.mul_assoc]
    _ = diagonal (fun p => (gq p)⁻¹) * (diagonal gq * rope θ δ * diagonal gk) *
          diagonal (fun p => (gk p)⁻¹) := by rw [hδ]
    _ = (diagonal (fun p => (gq p)⁻¹) * diagonal gq) * rope θ δ *
          (diagonal gk * diagonal (fun p => (gk p)⁻¹)) := by simp only [Matrix.mul_assoc]
    _ = rope θ δ := by rw [diag_inv_mul hq, diag_mul_inv hk, Matrix.one_mul, Matrix.mul_one]

/-- Offsets `0` and `1` suffice: `0` makes `Y` the inverse of `X`, and `1` puts `X` in the plane
commutant (`commute_rope_one_iff`). -/
lemma conj_isPlaneScaledRotation (hinj : Function.Injective θ)
    (hθ : ∀ i, 0 < θ i ∧ θ i < Real.pi) {X Y : Matrix (Fin 2 × ι) (Fin 2 × ι) ℝ}
    (h0 : X * rope θ 0 * Y = rope θ 0) (h1 : X * rope θ 1 * Y = rope θ 1) :
    IsPlaneScaledRotation X ∧ X * Y = 1 := by
  have hXY : X * Y = 1 := by simpa [rope_zero] using h0
  have hYX : Y * X = 1 := mul_eq_one_comm.mp hXY
  have hsin : ∀ i, Real.sin (θ i) ≠ 0 :=
    fun i => (Real.sin_pos_of_pos_of_lt_pi (hθ i).1 (hθ i).2).ne'
  refine ⟨(commute_rope_one_iff θ (frequency_cos_injective θ hinj hθ) hsin X).mp ?_, hXY⟩
  change X * rope θ 1 = rope θ 1 * X
  calc X * rope θ 1 = X * rope θ 1 * (Y * X) := by rw [hYX, Matrix.mul_one]
    _ = (X * rope θ 1 * Y) * X := by simp only [Matrix.mul_assoc]
    _ = rope θ 1 * X := by rw [h1]

lemma gainConj_kernel {gq gk : Fin 2 × ι → ℝ} (hq : ∀ p, gq p ≠ 0) (hk : ∀ p, gk p ≠ 0)
    {a b : ι → ℝ} (hab : ∀ i, a i ^ 2 + b i ^ 2 = 1) (δ : ℝ) :
    (gainConj gq a b)ᵀ * qkKernel gq gk θ δ * gainConj gk a b = qkKernel gq gk θ δ := by
  set X := blockDiagonal fun i => scaledRotation (a i) (b i) with hXdef
  have hXo : Xᵀ * X = 1 := planeRotation_transpose_mul_self hab
  have hXX : X * Xᵀ = 1 := mul_eq_one_comm.mp hXo
  have hcomm : X * rope θ δ = rope θ δ * X :=
    (planeScaledRotation_commutes_all θ X ⟨a, b, rfl⟩ δ).eq
  have ht : (gainConj gq a b)ᵀ = diagonal gq * X * diagonal (fun p => (gq p)⁻¹) := by
    rw [gainConj, transpose_mul, transpose_mul, transpose_transpose, diagonal_transpose,
      diagonal_transpose, Matrix.mul_assoc]
  rw [ht, gainConj, qkKernel]
  calc diagonal gq * X * diagonal (fun p => (gq p)⁻¹) * (diagonal gq * rope θ δ * diagonal gk) *
        (diagonal (fun p => (gk p)⁻¹) * Xᵀ * diagonal gk)
      = diagonal gq * X * (diagonal (fun p => (gq p)⁻¹) * diagonal gq) * rope θ δ *
          (diagonal gk * diagonal (fun p => (gk p)⁻¹)) * Xᵀ * diagonal gk := by
        simp only [Matrix.mul_assoc]
    _ = diagonal gq * (X * rope θ δ) * Xᵀ * diagonal gk := by
        rw [diag_inv_mul hq, diag_mul_inv hk]
        simp only [Matrix.mul_one, Matrix.mul_assoc]
    _ = diagonal gq * rope θ δ * (X * Xᵀ) * diagonal gk := by
        rw [hcomm]
        simp only [Matrix.mul_assoc]
    _ = diagonal gq * rope θ δ * diagonal gk := by rw [hXX, Matrix.mul_one]

/-- **Two offsets determine the gauge.** For `ε > 0`, nonzero gains and distinct RoPE angles in
`(0, π)`, if `(A, B)` preserves every score at offsets `0` and `1` alone, then on each frequency
plane `A` and `B` are one rotation `(a i, b i)` conjugated into the query and key gain frames, and
the rotation is the identity or a half-turn (`b i = 0`) unless both gains are pair-symmetric on
that plane. -/
theorem qknorm_gauge_of_offsets_zero_one (hinj : Function.Injective θ)
    (hθ : ∀ i, 0 < θ i ∧ θ i < Real.pi) {gq gk : Fin 2 × ι → ℝ} (hq : ∀ p, gq p ≠ 0)
    (hk : ∀ p, gk p ≠ 0) {ε : ℝ} (hε : 0 < ε) {A B : Matrix (Fin 2 × ι) (Fin 2 × ι) ℝ}
    (h0 : ∀ u v, normScore ε (qkKernel gq gk θ 0) (A *ᵥ u) (B *ᵥ v) =
        normScore ε (qkKernel gq gk θ 0) u v)
    (h1 : ∀ u v, normScore ε (qkKernel gq gk θ 1) (A *ᵥ u) (B *ᵥ v) =
        normScore ε (qkKernel gq gk θ 1) u v) :
    ∃ a b : ι → ℝ, (∀ i, a i ^ 2 + b i ^ 2 = 1) ∧
      (∀ i, b i ≠ 0 → PairSymmetric gq i ∧ PairSymmetric gk i) ∧
      A = gainConj gq a b ∧ B = gainConj gk a b := by
  have hdet : (qkKernel gq gk θ 0).det ≠ 0 := by
    rw [qkKernel, rope_zero, Matrix.mul_one, diagonal_mul_diagonal, det_diagonal]
    exact Finset.prod_ne_zero_iff.mpr fun p _ => mul_ne_zero (hq p) (hk p)
  obtain ⟨hAo, hBo⟩ := orthogonal_of_score_invariant hε hdet h0
  have hA : Aᵀ * A = 1 := (mem_orthogonalGroup_iff' _ ℝ).mp hAo
  have hB : Bᵀ * B = 1 := (mem_orthogonalGroup_iff' _ ℝ).mp hBo
  have hK0 : Aᵀ * qkKernel gq gk θ 0 * B = qkKernel gq gk θ 0 :=
    normScore_injective hε fun u v => by rw [← normScore_orthogonal hA hB]; exact h0 u v
  have hK1 : Aᵀ * qkKernel gq gk θ 1 * B = qkKernel gq gk θ 1 :=
    normScore_injective hε fun u v => by rw [← normScore_orthogonal hA hB]; exact h1 u v
  obtain ⟨hX, hXY⟩ := conj_isPlaneScaledRotation θ hinj hθ (conj_rope_eq θ hq hk hK0)
    (conj_rope_eq θ hq hk hK1)
  obtain ⟨a, b, hab⟩ := hX
  rw [hab] at hXY
  set X := blockDiagonal fun i => scaledRotation (a i) (b i) with hXdef
  have hAt : Aᵀ = diagonal gq * X * diagonal (fun p => (gq p)⁻¹) := by
    calc Aᵀ = (diagonal gq * diagonal (fun p => (gq p)⁻¹)) * Aᵀ *
          (diagonal gq * diagonal (fun p => (gq p)⁻¹)) := by
            rw [diag_mul_inv hq, Matrix.one_mul, Matrix.mul_one]
      _ = diagonal gq * (diagonal (fun p => (gq p)⁻¹) * Aᵀ * diagonal gq) *
          diagonal (fun p => (gq p)⁻¹) := by simp only [Matrix.mul_assoc]
      _ = diagonal gq * X * diagonal (fun p => (gq p)⁻¹) := by rw [hab]
  have hAeq : A = gainConj gq a b := by
    rw [← transpose_transpose A, hAt, transpose_mul, transpose_mul, diagonal_transpose,
      diagonal_transpose, gainConj, Matrix.mul_assoc]
  have hAblk := (gainConj_orthogonal_iff hq a b).mp
    (by rw [← hAeq]; exact (mem_orthogonalGroup_iff _ ℝ).mp hAo)
  have hXo : Xᵀ * X = 1 := planeRotation_transpose_mul_self fun i => (hAblk i).1
  have hY : diagonal gk * B * diagonal (fun p => (gk p)⁻¹) = Xᵀ := by
    calc diagonal gk * B * diagonal (fun p => (gk p)⁻¹)
        = (Xᵀ * X) * (diagonal gk * B * diagonal (fun p => (gk p)⁻¹)) := by
          rw [hXo, Matrix.one_mul]
      _ = Xᵀ * (X * (diagonal gk * B * diagonal (fun p => (gk p)⁻¹))) := by
          rw [Matrix.mul_assoc]
      _ = Xᵀ := by rw [hXY, Matrix.mul_one]
  have hBeq : B = gainConj gk a b := by
    calc B = (diagonal (fun p => (gk p)⁻¹) * diagonal gk) * B *
          (diagonal (fun p => (gk p)⁻¹) * diagonal gk) := by
            rw [diag_inv_mul hk, Matrix.one_mul, Matrix.mul_one]
      _ = diagonal (fun p => (gk p)⁻¹) * (diagonal gk * B * diagonal (fun p => (gk p)⁻¹)) *
          diagonal gk := by simp only [Matrix.mul_assoc]
      _ = gainConj gk a b := by rw [hY, gainConj]
  have hBblk := (gainConj_orthogonal_iff hk a b).mp
    (by rw [← hBeq]; exact (mem_orthogonalGroup_iff _ ℝ).mp hBo)
  exact ⟨a, b, fun i => (hAblk i).1, fun i hb => ⟨(hAblk i).2 hb, (hBblk i).2 hb⟩,
    hAeq, hBeq⟩

/-- Every pair of the classified form preserves every score at every real offset. -/
theorem gainConj_score_invariant {gq gk : Fin 2 × ι → ℝ} (hq : ∀ p, gq p ≠ 0)
    (hk : ∀ p, gk p ≠ 0) {a b : ι → ℝ} (hab : ∀ i, a i ^ 2 + b i ^ 2 = 1)
    (hsym : ∀ i, b i ≠ 0 → PairSymmetric gq i ∧ PairSymmetric gk i) (ε δ : ℝ)
    (u v : Fin 2 × ι → ℝ) :
    normScore ε (qkKernel gq gk θ δ) (gainConj gq a b *ᵥ u) (gainConj gk a b *ᵥ v) =
      normScore ε (qkKernel gq gk θ δ) u v := by
  have hA : (gainConj gq a b)ᵀ * gainConj gq a b = 1 :=
    mul_eq_one_comm.mp ((gainConj_orthogonal_iff hq a b).mpr fun i =>
      ⟨hab i, fun hb => (hsym i hb).1⟩)
  have hB : (gainConj gk a b)ᵀ * gainConj gk a b = 1 :=
    mul_eq_one_comm.mp ((gainConj_orthogonal_iff hk a b).mpr fun i =>
      ⟨hab i, fun hb => (hsym i hb).2⟩)
  rw [normScore_orthogonal hA hB, gainConj_kernel θ hq hk hab]

/-- **The Qwen3 QK-norm gauge, over integer offsets** (token positions). For `ε > 0`, nonzero
gains and distinct RoPE angles in `(0, π)`, `(A, B)` preserves every score at every integer offset
iff it has the form of `qknorm_gauge_of_offsets_zero_one`. -/
theorem qknorm_gauge_int_iff (hinj : Function.Injective θ) (hθ : ∀ i, 0 < θ i ∧ θ i < Real.pi)
    {gq gk : Fin 2 × ι → ℝ} (hq : ∀ p, gq p ≠ 0) (hk : ∀ p, gk p ≠ 0) {ε : ℝ} (hε : 0 < ε)
    (A B : Matrix (Fin 2 × ι) (Fin 2 × ι) ℝ) :
    (∀ (δ : ℤ) u v, normScore ε (qkKernel gq gk θ δ) (A *ᵥ u) (B *ᵥ v) =
        normScore ε (qkKernel gq gk θ δ) u v) ↔
      ∃ a b : ι → ℝ, (∀ i, a i ^ 2 + b i ^ 2 = 1) ∧
        (∀ i, b i ≠ 0 → PairSymmetric gq i ∧ PairSymmetric gk i) ∧
        A = gainConj gq a b ∧ B = gainConj gk a b := by
  constructor
  · intro h
    refine qknorm_gauge_of_offsets_zero_one θ hinj hθ hq hk hε (fun u v => ?_) (fun u v => ?_)
    · simpa using h 0 u v
    · simpa using h 1 u v
  · rintro ⟨a, b, hab, hsym, rfl, rfl⟩ δ u v
    exact gainConj_score_invariant θ hq hk hab hsym ε δ u v

/-- **The Qwen3 QK-norm gauge, over real offsets.** Same classification; see
`qknorm_gauge_int_iff` and `qknorm_gauge_of_offsets_zero_one`. -/
theorem qknorm_gauge_iff (hinj : Function.Injective θ) (hθ : ∀ i, 0 < θ i ∧ θ i < Real.pi)
    {gq gk : Fin 2 × ι → ℝ} (hq : ∀ p, gq p ≠ 0) (hk : ∀ p, gk p ≠ 0) {ε : ℝ} (hε : 0 < ε)
    (A B : Matrix (Fin 2 × ι) (Fin 2 × ι) ℝ) :
    (∀ δ u v, normScore ε (qkKernel gq gk θ δ) (A *ᵥ u) (B *ᵥ v) =
        normScore ε (qkKernel gq gk θ δ) u v) ↔
      ∃ a b : ι → ℝ, (∀ i, a i ^ 2 + b i ^ 2 = 1) ∧
        (∀ i, b i ≠ 0 → PairSymmetric gq i ∧ PairSymmetric gk i) ∧
        A = gainConj gq a b ∧ B = gainConj gk a b := by
  constructor
  · intro h
    exact qknorm_gauge_of_offsets_zero_one θ hinj hθ hq hk hε (h 0) (h 1)
  · rintro ⟨a, b, hab, hsym, rfl, rfl⟩ δ u v
    exact gainConj_score_invariant θ hq hk hab hsym ε δ u v

lemma scaledRotation_zero_right (a : ℝ) : scaledRotation a 0 = a • 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [scaledRotation]

lemma gainConj_zero_right {g : Fin 2 × ι → ℝ} (hg : ∀ p, g p ≠ 0) (a : ι → ℝ) :
    gainConj g a (fun _ => 0) = blockDiagonal fun i => a i • (1 : Matrix (Fin 2) (Fin 2) ℝ) := by
  rw [gainConj_eq]
  congr 1
  funext i
  rw [scaledRotation_zero_right, transpose_smul, transpose_one, Matrix.mul_smul, Matrix.mul_one,
    Matrix.smul_mul, diag_inv_mul fun k => hg (k, i)]

/-- **Generic gains leave only signs.** If no plane has pair-symmetric gains on both the query and
the key side, the gauge is exactly one sign per plane, the same on both sides. -/
theorem qknorm_gauge_sign_iff (hinj : Function.Injective θ) (hθ : ∀ i, 0 < θ i ∧ θ i < Real.pi)
    {gq gk : Fin 2 × ι → ℝ} (hq : ∀ p, gq p ≠ 0) (hk : ∀ p, gk p ≠ 0)
    (hgen : ∀ i, ¬ (PairSymmetric gq i ∧ PairSymmetric gk i)) {ε : ℝ} (hε : 0 < ε)
    (A B : Matrix (Fin 2 × ι) (Fin 2 × ι) ℝ) :
    (∀ (δ : ℤ) u v, normScore ε (qkKernel gq gk θ δ) (A *ᵥ u) (B *ᵥ v) =
        normScore ε (qkKernel gq gk θ δ) u v) ↔
      ∃ s : ι → ℝ, (∀ i, s i = 1 ∨ s i = -1) ∧
        A = blockDiagonal (fun i => s i • (1 : Matrix (Fin 2) (Fin 2) ℝ)) ∧ B = A := by
  rw [qknorm_gauge_int_iff θ hinj hθ hq hk hε]
  constructor
  · rintro ⟨a, b, hab, hsym, rfl, rfl⟩
    have hb : b = fun _ => 0 := funext fun i => by_contra fun hb => hgen i (hsym i hb)
    subst hb
    refine ⟨a, fun i => sq_eq_one_iff.mp (by simpa using hab i), gainConj_zero_right hq a, ?_⟩
    rw [gainConj_zero_right hq, gainConj_zero_right hk]
  · rintro ⟨s, hs, rfl, rfl⟩
    refine ⟨s, fun _ => 0, fun i => ?_, fun i hb => absurd rfl hb, ?_, ?_⟩
    · rcases hs i with h | h <;> rw [h] <;> norm_num
    · rw [gainConj_zero_right hq]
    · rw [gainConj_zero_right hk]

/-- The classification at the plain RoPE frequencies `base ^ (-j/n)` over integer offsets
(Qwen3: `base = 10⁶`, `n = 64` planes). -/
theorem qwen3_qknorm_gauge_iff (base : ℝ) (hbase : 1 < base) {N : ℕ} (hN : 0 < N)
    {gq gk : Fin 2 × Fin N → ℝ} (hq : ∀ p, gq p ≠ 0) (hk : ∀ p, gk p ≠ 0) {ε : ℝ} (hε : 0 < ε)
    (A B : Matrix (Fin 2 × Fin N) (Fin 2 × Fin N) ℝ) :
    (∀ (δ : ℤ) u v,
        normScore ε (qkKernel gq gk (plainFrequency base N) δ) (A *ᵥ u) (B *ᵥ v) =
        normScore ε (qkKernel gq gk (plainFrequency base N) δ) u v) ↔
      ∃ a b : Fin N → ℝ, (∀ i, a i ^ 2 + b i ^ 2 = 1) ∧
        (∀ i, b i ≠ 0 → PairSymmetric gq i ∧ PairSymmetric gk i) ∧
        A = gainConj gq a b ∧ B = gainConj gk a b :=
  qknorm_gauge_int_iff (plainFrequency base N) (plainFrequency_injective base N hbase hN)
    (plainFrequency_mem_angle_range base N hbase hN) hq hk hε A B

end Gauge

/-! ## Witnesses on one frequency plane -/

section Witness

/-- Pair-symmetric gains `(1, 1)` on both sides. -/
def witnessGainSym : Fin 2 × Unit → ℝ := fun _ => 1

/-- Query gains `(1, 2)`: not pair-symmetric. -/
def witnessGainAsym : Fin 2 × Unit → ℝ := fun p => if p.1 = 0 then 1 else 2

/-- The quarter-turn `(a, b) = (0, 1)` conjugated into the gain frame `g`. -/
def witnessQuarter (g : Fin 2 × Unit → ℝ) : Matrix (Fin 2 × Unit) (Fin 2 × Unit) ℝ :=
  gainConj g (fun _ => 0) (fun _ => 1)

lemma witness_angles : (∀ i : Unit, 0 < (fun _ : Unit => (1 : ℝ)) i ∧
    (fun _ : Unit => (1 : ℝ)) i < Real.pi) :=
  fun _ => ⟨by norm_num, by linarith [Real.pi_gt_three]⟩

/-- **Witness: the rotation branch is inhabited.** With pair-symmetric gains, the quarter-turn,
which is neither the identity nor a half-turn, preserves every score. -/
theorem witness_quarter_turn_symmetric {ε : ℝ} (hε : 0 < ε) :
    ∀ δ u v, normScore ε (qkKernel witnessGainSym witnessGainSym (fun _ => 1) δ)
        (witnessQuarter witnessGainSym *ᵥ u) (witnessQuarter witnessGainSym *ᵥ v) =
      normScore ε (qkKernel witnessGainSym witnessGainSym (fun _ => 1) δ) u v := by
  have hg : ∀ p, witnessGainSym p ≠ 0 := fun _ => one_ne_zero
  refine (qknorm_gauge_iff (fun _ => 1) (fun _ _ _ => rfl) witness_angles hg hg hε _ _).mpr
    ⟨fun _ => 0, fun _ => 1, fun _ => by norm_num, fun _ _ => ⟨rfl, rfl⟩, rfl, rfl⟩

/-- **Witness: the gain condition is not vacuous.** With query gains `(1, 2)` the same quarter-turn
is not a symmetry: it fails to be orthogonal, which the converse requires. -/
theorem witness_quarter_turn_asymmetric {ε : ℝ} (hε : 0 < ε) :
    ¬ ∀ δ u v, normScore ε (qkKernel witnessGainAsym witnessGainSym (fun _ => 1) δ)
        (witnessQuarter witnessGainAsym *ᵥ u) (witnessQuarter witnessGainSym *ᵥ v) =
      normScore ε (qkKernel witnessGainAsym witnessGainSym (fun _ => 1) δ) u v := by
  intro h
  have hq : ∀ p, witnessGainAsym p ≠ 0 := fun p => by
    unfold witnessGainAsym; split_ifs <;> norm_num
  have hk : ∀ p, witnessGainSym p ≠ 0 := fun _ => one_ne_zero
  have hdet : (qkKernel witnessGainAsym witnessGainSym (fun _ => 1) 0).det ≠ 0 := by
    rw [qkKernel, rope_zero, Matrix.mul_one, diagonal_mul_diagonal, det_diagonal]
    exact Finset.prod_ne_zero_iff.mpr fun p _ => mul_ne_zero (hq p) (hk p)
  have hAo := (orthogonal_of_score_invariant hε hdet (h 0)).1
  have hblk := ((gainConj_orthogonal_iff hq _ _).mp ((mem_orthogonalGroup_iff _ ℝ).mp hAo) ()).2
    one_ne_zero
  simp [PairSymmetric, witnessGainAsym] at hblk
  norm_num at hblk

end Witness

end

end WeightRelations
