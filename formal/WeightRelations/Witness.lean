import WeightRelations.Rope
import WeightRelations.Augmented

/-! An exact affine witness: preserving the zero-offset product does not
preserve a positional kernel. The content space has one coordinate, with
one additional coordinate carrying the bias. -/

noncomputable section

namespace WeightRelations

open Matrix

/-- An invertible anisotropic scaling, outside the rotation commutant. -/
def witnessA : (Matrix (Fin 2) (Fin 2) ℝ)ˣ where
  val := !![2, 0; 0, 1]
  inv := !![(1 / 2 : ℝ), 0; 0, 1]
  val_inv := by
    ext i j
    fin_cases i <;> fin_cases j <;> norm_num [Matrix.mul_apply, Fin.sum_univ_two]
  inv_val := by
    ext i j
    fin_cases i <;> fin_cases j <;> norm_num [Matrix.mul_apply, Fin.sum_univ_two]

theorem witness_delta_zero :
    (witnessA : Matrix (Fin 2) (Fin 2) ℝ)ᵀ * rotation 0 *
      (↑(witnessA⁻¹) : Matrix (Fin 2) (Fin 2) ℝ)ᵀ = rotation 0 := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    norm_num [witnessA, rotation, Matrix.mul_apply, Fin.sum_univ_two]

theorem witness_delta_one :
    (witnessA : Matrix (Fin 2) (Fin 2) ℝ)ᵀ * rotation 1 *
      (↑(witnessA⁻¹) : Matrix (Fin 2) (Fin 2) ℝ)ᵀ ≠ rotation 1 := by
  intro h
  have h01 := congrArg (fun M : Matrix (Fin 2) (Fin 2) ℝ => M 0 1) h
  norm_num [witnessA, rotation, Matrix.mul_apply, Fin.sum_univ_two] at h01
  have hs : 0 < Real.sin 1 :=
    Real.sin_pos_of_pos_of_lt_pi (by norm_num) (by linarith [Real.pi_gt_three])
  nlinarith

/-- The content reading has one input coordinate. -/
def witnessReading : Matrix (Fin 2) Unit ℝ := fun i _ => ![1, 0] i

/-- The second output coordinate is a genuine nonzero bias. -/
def witnessBias : Fin 2 → ℝ := ![0, 1]

def witnessAugmented : Matrix (Fin 2) (Option Unit) ℝ :=
  augment witnessReading witnessBias

/-- The affine factors, with their biases transformed too, preserve Δ = 0. -/
theorem witness_augmented_delta_zero :
    (augment ((witnessA : Matrix (Fin 2) (Fin 2) ℝ) * witnessReading)
        ((witnessA : Matrix (Fin 2) (Fin 2) ℝ).mulVec witnessBias))ᵀ * rotation 0 *
      augment ((↑(witnessA⁻¹) : Matrix (Fin 2) (Fin 2) ℝ)ᵀ * witnessReading)
        ((↑(witnessA⁻¹) : Matrix (Fin 2) (Fin 2) ℝ)ᵀ.mulVec witnessBias) =
      witnessAugmentedᵀ * rotation 0 * witnessAugmented := by
  rw [← mul_augment, ← mul_augment, Matrix.transpose_mul]
  change witnessAugmentedᵀ * (witnessA : Matrix (Fin 2) (Fin 2) ℝ)ᵀ * rotation 0 *
      ((↑(witnessA⁻¹) : Matrix (Fin 2) (Fin 2) ℝ)ᵀ * witnessAugmented) = _
  calc
    _ = witnessAugmentedᵀ *
        ((witnessA : Matrix (Fin 2) (Fin 2) ℝ)ᵀ * rotation 0 *
          (↑(witnessA⁻¹) : Matrix (Fin 2) (Fin 2) ℝ)ᵀ) * witnessAugmented := by
            simp only [Matrix.mul_assoc]
    _ = _ := by rw [witness_delta_zero]

/-- The same affine paired transformation changes the Δ = 1 kernel. -/
theorem witness_augmented_delta_one :
    (augment ((witnessA : Matrix (Fin 2) (Fin 2) ℝ) * witnessReading)
        ((witnessA : Matrix (Fin 2) (Fin 2) ℝ).mulVec witnessBias))ᵀ * rotation 1 *
      augment ((↑(witnessA⁻¹) : Matrix (Fin 2) (Fin 2) ℝ)ᵀ * witnessReading)
        ((↑(witnessA⁻¹) : Matrix (Fin 2) (Fin 2) ℝ)ᵀ.mulVec witnessBias) ≠
      witnessAugmentedᵀ * rotation 1 * witnessAugmented := by
  intro h
  rw [← mul_augment, ← mul_augment, Matrix.transpose_mul] at h
  have hsn := congrArg (fun M : Matrix (Option Unit) (Option Unit) ℝ => M (some ()) none) h
  norm_num [witnessAugmented, witnessReading, witnessBias, augment, witnessA, rotation,
    Matrix.mul_apply, Fin.sum_univ_two] at hsn
  have hs : 0 < Real.sin 1 :=
    Real.sin_pos_of_pos_of_lt_pi (by norm_num) (by linarith [Real.pi_gt_three])
  nlinarith

end WeightRelations
