import WeightRelations.Rope

/-!
The exact mathematical frequencies of plain Qwen2 satisfy the hypotheses of
the general finite-plane theorem.  For head dimension `2 * n`, their exponent
`-2*j/(2*n)` equals `-j/n`.  These theorems concern real powers, rather than
rounding properties of a particular floating-point frequency cache.
-/

namespace WeightRelations

open Matrix

noncomputable section

/-- Plain RoPE frequency for plane `j` in a head with `n` planes. -/
def plainFrequency (base : ℝ) (n : ℕ) (j : Fin n) : ℝ :=
  base ^ (-(j.val : ℝ) / (n : ℝ))

theorem plainFrequency_pos (base : ℝ) (n : ℕ) (hbase : 1 < base) (j : Fin n) :
    0 < plainFrequency base n j := by
  exact Real.rpow_pos_of_pos (by linarith) _

theorem plainFrequency_le_one (base : ℝ) (n : ℕ) (hbase : 1 < base)
    (hn : 0 < n) (j : Fin n) : plainFrequency base n j ≤ 1 := by
  apply Real.rpow_le_one_of_one_le_of_nonpos hbase.le
  exact div_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr (Nat.cast_nonneg _))
    (Nat.cast_pos.mpr hn).le

theorem plainFrequency_mem_angle_range (base : ℝ) (n : ℕ) (hbase : 1 < base)
    (hn : 0 < n) (j : Fin n) :
    0 < plainFrequency base n j ∧ plainFrequency base n j < Real.pi := by
  refine ⟨plainFrequency_pos base n hbase j, ?_⟩
  have hpi : (1 : ℝ) < Real.pi := by linarith [Real.pi_gt_three]
  exact lt_of_le_of_lt (plainFrequency_le_one base n hbase hn j) hpi

theorem plainFrequency_injective (base : ℝ) (n : ℕ) (hbase : 1 < base)
    (hn : 0 < n) : Function.Injective (plainFrequency base n) := by
  intro i j hij
  have hexp : -(i.val : ℝ) / (n : ℝ) = -(j.val : ℝ) / (n : ℝ) :=
    (Real.strictMono_rpow_of_base_gt_one hbase).injective hij
  have hnreal : (n : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hn)
  have hneg : -(i.val : ℝ) = -(j.val : ℝ) := by
    exact (div_left_inj' hnreal).mp hexp
  have hval : (i.val : ℝ) = (j.val : ℝ) := by linarith
  apply Fin.ext
  exact_mod_cast hval

/-- Plain Qwen2 frequencies yield the general even-head-dimension commutant,
with no dimension-two or dimension-four restriction. -/
theorem plain_frequency_commutant_iff (base : ℝ) (n : ℕ) (hbase : 1 < base)
    (hn : 0 < n) (A : Matrix (Fin 2 × Fin n) (Fin 2 × Fin n) ℝ) :
    (∀ δ : ℝ, Commute A (rope (plainFrequency base n) δ)) ↔ IsPlaneScaledRotation A := by
  exact commutes_all_rope_iff_of_angles (plainFrequency base n)
    (plainFrequency_injective base n hbase hn)
    (plainFrequency_mem_angle_range base n hbase hn) A

/-- The paired inverse-transpose gauge classification also applies to all
plain Qwen2 head sizes under the same exact-real frequency formula. -/
theorem plain_frequency_preserves_family_iff (base : ℝ) (n : ℕ) (hbase : 1 < base)
    (hn : 0 < n) (A : (Matrix (Fin 2 × Fin n) (Fin 2 × Fin n) ℝ)ˣ) :
    (∀ δ : ℝ, (A : Matrix (Fin 2 × Fin n) (Fin 2 × Fin n) ℝ)ᵀ *
      rope (plainFrequency base n) δ *
      (↑(A⁻¹) : Matrix (Fin 2 × Fin n) (Fin 2 × Fin n) ℝ)ᵀ =
      rope (plainFrequency base n) δ) ↔
      IsPlaneScaledRotation (A : Matrix (Fin 2 × Fin n) (Fin 2 × Fin n) ℝ) := by
  exact preserves_rope_family_iff (plainFrequency base n)
    (plainFrequency_injective base n hbase hn)
    (plainFrequency_mem_angle_range base n hbase hn) A

end
end WeightRelations
