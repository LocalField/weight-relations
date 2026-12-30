import Mathlib
import WeightRelations.Augmented

/-! General finite-plane RoPE commutant, in half-split coordinates. -/

namespace WeightRelations

open Matrix

noncomputable section

def rotation (t : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![Real.cos t, -Real.sin t; Real.sin t, Real.cos t]

def scaledRotation (a b : ℝ) : Matrix (Fin 2) (Fin 2) ℝ := !![a, -b; b, a]

def rope {ι : Type*} [DecidableEq ι] (θ : ι → ℝ) (δ : ℝ) :
    Matrix (Fin 2 × ι) (Fin 2 × ι) ℝ :=
  blockDiagonal fun i => rotation (δ * θ i)

def IsPlaneScaledRotation {ι : Type*} [DecidableEq ι]
    (A : Matrix (Fin 2 × ι) (Fin 2 × ι) ℝ) : Prop :=
  ∃ a b : ι → ℝ, A = blockDiagonal fun i => scaledRotation (a i) (b i)

lemma rotation_mul_transpose (t : ℝ) : rotation t * (rotation t)ᵀ = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [rotation, Matrix.mul_apply, Fin.sum_univ_two] <;>
    nlinarith [Real.sin_sq_add_cos_sq t]

lemma rotation_transpose_mul (t : ℝ) : (rotation t)ᵀ * rotation t = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [rotation, Matrix.mul_apply, Fin.sum_univ_two] <;>
    nlinarith [Real.sin_sq_add_cos_sq t]

lemma scaledRotation_commute_rotation (a b t : ℝ) :
    Commute (scaledRotation a b) (rotation t) := by
  change scaledRotation a b * rotation t = rotation t * scaledRotation a b
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [rotation, scaledRotation, Matrix.mul_apply, Fin.sum_univ_two] <;> ring

lemma commute_rotation_iff (B : Matrix (Fin 2) (Fin 2) ℝ) (t : ℝ)
    (hsin : Real.sin t ≠ 0) :
    Commute B (rotation t) ↔ ∃ a b, B = scaledRotation a b := by
  constructor
  · intro h
    have h00 := congrArg (fun M : Matrix (Fin 2) (Fin 2) ℝ => M 0 0) h.eq
    have h01 := congrArg (fun M : Matrix (Fin 2) (Fin 2) ℝ => M 0 1) h.eq
    simp [rotation, Matrix.mul_apply, Fin.sum_univ_two] at h00 h01
    have hb : B 0 1 = -B 1 0 := by
      have hz : (B 0 1 + B 1 0) * Real.sin t = 0 := by nlinarith [h00]
      have := (mul_eq_zero.mp hz).resolve_right hsin
      linarith
    have ha : B 1 1 = B 0 0 := by
      have hz : (B 1 1 - B 0 0) * Real.sin t = 0 := by nlinarith [h01]
      have := (mul_eq_zero.mp hz).resolve_right hsin
      linarith
    refine ⟨B 0 0, B 1 0, ?_⟩
    ext i j
    fin_cases i <;> fin_cases j <;> simp [scaledRotation, hb, ha]
  · rintro ⟨a, b, rfl⟩
    exact scaledRotation_commute_rotation a b t

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

lemma rope_mul_transpose (θ : ι → ℝ) (δ : ℝ) : rope θ δ * (rope θ δ)ᵀ = 1 := by
  rw [rope, blockDiagonal_transpose, ← blockDiagonal_mul]
  simp only [rotation_mul_transpose]
  exact blockDiagonal_one

lemma rope_transpose_mul (θ : ι → ℝ) (δ : ℝ) : (rope θ δ)ᵀ * rope θ δ = 1 := by
  rw [rope, blockDiagonal_transpose, ← blockDiagonal_mul]
  simp only [rotation_transpose_mul]
  exact blockDiagonal_one

lemma commute_rope_transpose (θ : ι → ℝ) (δ : ℝ)
    (A : Matrix (Fin 2 × ι) (Fin 2 × ι) ℝ) (h : Commute A (rope θ δ)) :
    Commute A (rope θ δ)ᵀ := by
  change A * (rope θ δ)ᵀ = (rope θ δ)ᵀ * A
  calc
    A * (rope θ δ)ᵀ = ((rope θ δ)ᵀ * rope θ δ) * A * (rope θ δ)ᵀ := by
      rw [rope_transpose_mul, one_mul]
    _ = (rope θ δ)ᵀ * (rope θ δ * A) * (rope θ δ)ᵀ := by simp only [mul_assoc]
    _ = (rope θ δ)ᵀ * (A * rope θ δ) * (rope θ δ)ᵀ := by rw [h.eq]
    _ = (rope θ δ)ᵀ * A * (rope θ δ * (rope θ δ)ᵀ) := by simp only [mul_assoc]
    _ = (rope θ δ)ᵀ * A := by rw [rope_mul_transpose, mul_one]

omit [Fintype ι] in
lemma rope_add_transpose (θ : ι → ℝ) (δ : ℝ) :
    rope θ δ + (rope θ δ)ᵀ = diagonal (fun p : Fin 2 × ι => 2 * Real.cos (δ * θ p.2)) := by
  have hplane (i : ι) : rotation (δ * θ i) + (rotation (δ * θ i))ᵀ =
      diagonal (fun _ : Fin 2 => 2 * Real.cos (δ * θ i)) := by
    ext a b
    fin_cases a <;> fin_cases b <;> simp [rotation, diagonal] <;> ring
  calc
    rope θ δ + (rope θ δ)ᵀ =
        blockDiagonal (fun i => rotation (δ * θ i) + (rotation (δ * θ i))ᵀ) := by
      unfold rope
      rw [blockDiagonal_transpose, ← blockDiagonal_add]
      rfl
    _ = blockDiagonal (fun i => diagonal (fun _ : Fin 2 => 2 * Real.cos (δ * θ i))) := by
      simp_rw [hplane]
    _ = _ := blockDiagonal_diagonal _

lemma cross_plane_zero (θ : ι → ℝ)
    (hcos : Function.Injective (fun i => Real.cos (θ i)))
    (A : Matrix (Fin 2 × ι) (Fin 2 × ι) ℝ) (h : Commute A (rope θ 1))
    (p q : Fin 2 × ι) (hpq : p.2 ≠ q.2) : A p q = 0 := by
  have ht := commute_rope_transpose θ 1 A h
  have hadd : A * (rope θ 1 + (rope θ 1)ᵀ) =
      (rope θ 1 + (rope θ 1)ᵀ) * A := by
    rw [mul_add, add_mul, h.eq, ht.eq]
  rw [rope_add_transpose] at hadd
  have he := congrArg (fun M : Matrix (Fin 2 × ι) (Fin 2 × ι) ℝ => M p q) hadd
  simp only [mul_diagonal, diagonal_mul, one_mul] at he
  have hz : A p q * (Real.cos (θ q.2) - Real.cos (θ p.2)) = 0 := by nlinarith [he]
  rcases mul_eq_zero.mp hz with hzero | hsame
  · exact hzero
  · exact False.elim (hpq (hcos (sub_eq_zero.mp hsame).symm))

omit [Fintype ι] in
lemma eq_blockDiagonal_of_cross_plane_zero
    (A : Matrix (Fin 2 × ι) (Fin 2 × ι) ℝ)
    (h : ∀ p q : Fin 2 × ι, p.2 ≠ q.2 → A p q = 0) :
    A = blockDiagonal (fun i => fun a b => A (a, i) (b, i)) := by
  ext ⟨a, i⟩ ⟨b, j⟩
  refine Eq.trans ?_ (blockDiagonal_apply _ (a, i) (b, j)).symm
  by_cases hij : i = j
  · subst j
    exact (if_pos rfl).symm
  · exact (h (a, i) (b, j) hij).trans (if_neg hij).symm

theorem commute_rope_one_iff (θ : ι → ℝ)
    (hcos : Function.Injective (fun i => Real.cos (θ i)))
    (hsin : ∀ i, Real.sin (θ i) ≠ 0)
    (A : Matrix (Fin 2 × ι) (Fin 2 × ι) ℝ) :
    Commute A (rope θ 1) ↔ IsPlaneScaledRotation A := by
  constructor
  · intro h
    let B : ι → Matrix (Fin 2) (Fin 2) ℝ := fun i a b => A (a, i) (b, i)
    have hA : A = blockDiagonal B :=
      eq_blockDiagonal_of_cross_plane_zero A (cross_plane_zero θ hcos A h)
    have hblocks : ∀ i, Commute (B i) (rotation (θ i)) := by
      intro i
      have hm := h.eq
      rw [hA, rope, ← blockDiagonal_mul, ← blockDiagonal_mul] at hm
      have hi : B i * rotation (1 * θ i) = rotation (1 * θ i) * B i :=
        congrFun (blockDiagonal_injective hm) i
      rw [one_mul] at hi
      exact hi
    choose a b hab using fun i => (commute_rotation_iff (B i) (θ i) (hsin i)).mp (hblocks i)
    refine ⟨a, b, ?_⟩
    rw [hA]
    congr 1
    funext i
    exact hab i
  · rintro ⟨a, b, rfl⟩
    change blockDiagonal (fun i => scaledRotation (a i) (b i)) *
        blockDiagonal (fun i => rotation (1 * θ i)) =
      blockDiagonal (fun i => rotation (1 * θ i)) *
        blockDiagonal (fun i => scaledRotation (a i) (b i))
    rw [← blockDiagonal_mul, ← blockDiagonal_mul]
    congr 1
    funext i
    exact (scaledRotation_commute_rotation (a i) (b i) (1 * θ i)).eq

theorem planeScaledRotation_commutes_all (θ : ι → ℝ)
    (A : Matrix (Fin 2 × ι) (Fin 2 × ι) ℝ) (h : IsPlaneScaledRotation A) :
    ∀ δ : ℝ, Commute A (rope θ δ) := by
  rintro δ
  rcases h with ⟨a, b, rfl⟩
  change blockDiagonal (fun i => scaledRotation (a i) (b i)) *
      blockDiagonal (fun i => rotation (δ * θ i)) =
    blockDiagonal (fun i => rotation (δ * θ i)) *
      blockDiagonal (fun i => scaledRotation (a i) (b i))
  rw [← blockDiagonal_mul, ← blockDiagonal_mul]
  congr 1
  funext i
  exact (scaledRotation_commute_rotation (a i) (b i) (δ * θ i)).eq

theorem commutes_all_rope_iff (θ : ι → ℝ)
    (hcos : Function.Injective (fun i => Real.cos (θ i)))
    (hsin : ∀ i, Real.sin (θ i) ≠ 0)
    (A : Matrix (Fin 2 × ι) (Fin 2 × ι) ℝ) :
    (∀ δ : ℝ, Commute A (rope θ δ)) ↔ IsPlaneScaledRotation A := by
  constructor
  · intro h
    exact (commute_rope_one_iff θ hcos hsin A).mp (h 1)
  · exact planeScaledRotation_commutes_all θ A

omit [Fintype ι] [DecidableEq ι] in
lemma frequency_cos_injective (θ : ι → ℝ) (hinj : Function.Injective θ)
    (hθ : ∀ i, 0 < θ i ∧ θ i < Real.pi) :
    Function.Injective (fun i => Real.cos (θ i)) := by
  intro i j hij
  apply hinj
  exact Real.injOn_cos ⟨(hθ i).1.le, (hθ i).2.le⟩
    ⟨(hθ j).1.le, (hθ j).2.le⟩ hij

theorem commutes_all_rope_iff_of_angles (θ : ι → ℝ)
    (hinj : Function.Injective θ) (hθ : ∀ i, 0 < θ i ∧ θ i < Real.pi)
    (A : Matrix (Fin 2 × ι) (Fin 2 × ι) ℝ) :
    (∀ δ : ℝ, Commute A (rope θ δ)) ↔ IsPlaneScaledRotation A := by
  apply commutes_all_rope_iff θ (frequency_cos_injective θ hinj hθ)
  intro i
  exact (Real.sin_pos_of_pos_of_lt_pi (hθ i).1 (hθ i).2).ne'

lemma scaledRotation_transpose (a b : ℝ) :
    (scaledRotation a b)ᵀ = scaledRotation a (-b) := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [scaledRotation]

omit [Fintype ι] in
lemma planeScaledRotation_transpose
    (A : Matrix (Fin 2 × ι) (Fin 2 × ι) ℝ) (h : IsPlaneScaledRotation A) :
    IsPlaneScaledRotation Aᵀ := by
  rcases h with ⟨a, b, rfl⟩
  refine ⟨a, fun i => -b i, ?_⟩
  simp only [blockDiagonal_transpose, scaledRotation_transpose]

omit [Fintype ι] in
theorem planeScaledRotation_transpose_iff
    (A : Matrix (Fin 2 × ι) (Fin 2 × ι) ℝ) :
    IsPlaneScaledRotation Aᵀ ↔ IsPlaneScaledRotation A := by
  constructor
  · intro h
    simpa only [transpose_transpose] using planeScaledRotation_transpose Aᵀ h
  · exact planeScaledRotation_transpose A

/-- The invertible paired gauge preserves the entire RoPE operator family
exactly for plane-wise nondegenerate scaled rotations. Invertibility is
carried by the matrix unit; the centralizer theorem itself allows zero blocks. -/
theorem preserves_rope_family_iff (θ : ι → ℝ)
    (hinj : Function.Injective θ) (hθ : ∀ i, 0 < θ i ∧ θ i < Real.pi)
    (A : (Matrix (Fin 2 × ι) (Fin 2 × ι) ℝ)ˣ) :
    (∀ δ : ℝ, (A : Matrix (Fin 2 × ι) (Fin 2 × ι) ℝ)ᵀ * rope θ δ *
      (↑(A⁻¹) : Matrix (Fin 2 × ι) (Fin 2 × ι) ℝ)ᵀ = rope θ δ) ↔
      IsPlaneScaledRotation (A : Matrix (Fin 2 × ι) (Fin 2 × ι) ℝ) := by
  constructor
  · intro h
    have hc : ∀ δ : ℝ, Commute (A : Matrix (Fin 2 × ι) (Fin 2 × ι) ℝ)ᵀ (rope θ δ) := by
      intro δ
      exact (paired_conjugation_eq_iff_commute A (rope θ δ)).mp (h δ)
    have hs := (commutes_all_rope_iff_of_angles θ hinj hθ _).mp hc
    exact (planeScaledRotation_transpose_iff _).mp hs
  · intro h δ
    apply (paired_conjugation_eq_iff_commute A (rope θ δ)).mpr
    exact planeScaledRotation_commutes_all θ _ (planeScaledRotation_transpose _ h) δ

/-- The general RoPE gauge theorem applies to affine reading matrices by
adding one constant coordinate. Neither factor needs a rank hypothesis. -/
theorem augmented_rope_kernel_invariant {c e : Type*} (θ : ι → ℝ)
    (A : (Matrix (Fin 2 × ι) (Fin 2 × ι) ℝ)ˣ)
    (hA : IsPlaneScaledRotation (A : Matrix (Fin 2 × ι) (Fin 2 × ι) ℝ))
    (Q : Matrix (Fin 2 × ι) c ℝ) (K : Matrix (Fin 2 × ι) e ℝ)
    (bq bk : Fin 2 × ι → ℝ) (δ : ℝ) :
    (augment ((A : Matrix (Fin 2 × ι) (Fin 2 × ι) ℝ) * Q)
      ((A : Matrix (Fin 2 × ι) (Fin 2 × ι) ℝ).mulVec bq))ᵀ * rope θ δ *
      augment ((↑(A⁻¹) : Matrix (Fin 2 × ι) (Fin 2 × ι) ℝ)ᵀ * K)
        ((↑(A⁻¹) : Matrix (Fin 2 × ι) (Fin 2 × ι) ℝ)ᵀ.mulVec bk) =
      (augment Q bq)ᵀ * rope θ δ * augment K bk := by
  exact augmented_kernel_invariant A (rope θ δ)
    (planeScaledRotation_commutes_all θ _ (planeScaledRotation_transpose _ hA) δ)
    Q K bq bk

end
end WeightRelations
