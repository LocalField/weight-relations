import Mathlib

/-!
Affine projections and paired factor transformations.

The extra `none` column contains the bias.  These statements are over exact
real matrices, independent of any floating-point checkpoint calculation.
-/

open Matrix

namespace WeightRelations

variable {r d c e : Type*}

/-- Add one constant-coordinate column to an affine reading matrix. -/
def augment (Q : Matrix r d ℝ) (b : r → ℝ) : Matrix r (Option d) ℝ :=
  fun i j => match j with
  | none => b i
  | some j => Q i j

@[simp] theorem augment_none (Q : Matrix r d ℝ) (b : r → ℝ) (i : r) :
    augment Q b i none = b i := rfl

@[simp] theorem augment_some (Q : Matrix r d ℝ) (b : r → ℝ) (i : r) (j : d) :
    augment Q b i (some j) = Q i j := rfl

variable [Fintype r]

/-- A factor transformation acts on its bias by the same matrix. -/
theorem mul_augment (A : Matrix r r ℝ) (Q : Matrix r d ℝ) (b : r → ℝ) :
    A * augment Q b = augment (A * Q) (A.mulVec b) := by
  ext i j
  cases j with
  | none => simp [Matrix.mul_apply, Matrix.mulVec, dotProduct, augment]
  | some j => simp [Matrix.mul_apply, augment]

variable [DecidableEq r]

theorem transpose_unit_mul_inv (A : (Matrix r r ℝ)ˣ) :
    (A : Matrix r r ℝ)ᵀ * (↑(A⁻¹) : Matrix r r ℝ)ᵀ = 1 := by
  rw [← Matrix.transpose_mul]
  simp

theorem transpose_unit_inv_mul (A : (Matrix r r ℝ)ˣ) :
    (↑(A⁻¹) : Matrix r r ℝ)ᵀ * (A : Matrix r r ℝ)ᵀ = 1 := by
  rw [← Matrix.transpose_mul]
  simp

/-- Paired inverse-transpose conjugation preserves an operator exactly when
the transposed factor transformation commutes with it. -/
theorem paired_conjugation_eq_iff_commute (A : (Matrix r r ℝ)ˣ)
    (R : Matrix r r ℝ) :
    (A : Matrix r r ℝ)ᵀ * R * (↑(A⁻¹) : Matrix r r ℝ)ᵀ = R ↔
      Commute (A : Matrix r r ℝ)ᵀ R := by
  constructor
  · intro h
    have h' := congrArg (fun M : Matrix r r ℝ => M * (A : Matrix r r ℝ)ᵀ) h
    simp only [Matrix.mul_assoc, transpose_unit_inv_mul, Matrix.mul_one] at h'
    exact h'
  · intro h
    rw [h.eq, Matrix.mul_assoc, transpose_unit_mul_inv, Matrix.mul_one]

/-- The kernel identity is independent of the factors' column dimensions or
rank.  No converse claim for a particular rank-deficient pair is made. -/
theorem paired_kernel_invariant (A : (Matrix r r ℝ)ˣ) (R : Matrix r r ℝ)
    (h : Commute (A : Matrix r r ℝ)ᵀ R)
    (Q : Matrix r c ℝ) (K : Matrix r e ℝ) :
    ((A : Matrix r r ℝ) * Q)ᵀ * R *
        ((↑(A⁻¹) : Matrix r r ℝ)ᵀ * K) = Qᵀ * R * K := by
  rw [Matrix.transpose_mul]
  have hc := (paired_conjugation_eq_iff_commute A R).2 h
  calc
    Qᵀ * (A : Matrix r r ℝ)ᵀ * R * ((↑(A⁻¹) : Matrix r r ℝ)ᵀ * K) =
        Qᵀ * ((A : Matrix r r ℝ)ᵀ * R * (↑(A⁻¹) : Matrix r r ℝ)ᵀ) * K := by
          simp only [Matrix.mul_assoc]
    _ = Qᵀ * R * K := by rw [hc]

/-- Invariance includes both affine biases, transformed together with their
reading matrices. -/
theorem augmented_kernel_invariant (A : (Matrix r r ℝ)ˣ) (R : Matrix r r ℝ)
    (h : Commute (A : Matrix r r ℝ)ᵀ R)
    (Q : Matrix r c ℝ) (K : Matrix r e ℝ) (bq bk : r → ℝ) :
    (augment ((A : Matrix r r ℝ) * Q) ((A : Matrix r r ℝ).mulVec bq))ᵀ * R *
      augment ((↑(A⁻¹) : Matrix r r ℝ)ᵀ * K)
        ((↑(A⁻¹) : Matrix r r ℝ)ᵀ.mulVec bk) =
      (augment Q bq)ᵀ * R * augment K bk := by
  rw [← mul_augment, ← mul_augment]
  exact paired_kernel_invariant A R h (augment Q bq) (augment K bk)

end WeightRelations
