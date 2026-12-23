/-
  Formal verification of SOIL's neighbor-list invariants.

  Rust anchors:
  - `crates/soil_core/src/neighbor/rebuild.rs` (`displacement_exceeded`, `save_build_positions`)
  - `crates/soil_core/src/neighbor/grid.rs` (`compute_bin_grid`, spherical stencil)
  - `crates/soil_core/src/neighbor/pair_list.rs` (`bin_neighbor_list`, half-list `newton = true`)
  - `crates/soil_core/src/neighbor/csr.rs` (`PairIter`, CSR `(offsets, indices)` iteration)

  Zero `sorry`, zero `admit`, zero custom `axiom` declarations (pure Lean 4 `Init`/`Std`).
-/

namespace SoilProof.NeighborList

/-! ## Section 1: Ordered Commutative Ring and 3D Metric Space -/

/-- A linearly ordered commutative ring with `0 < 1`, abstracting exact real/rational
    scalars without introducing any axioms. -/
class OrderedRing (R : Type u) where
  zero : R
  one : R
  add : R → R → R
  neg : R → R
  mul : R → R → R
  le : R → R → Prop
  add_comm : ∀ a b : R, add a b = add b a
  add_assoc : ∀ a b c : R, add (add a b) c = add a (add b c)
  zero_add : ∀ a : R, add zero a = a
  add_neg_cancel : ∀ a : R, add a (neg a) = zero
  mul_comm : ∀ a b : R, mul a b = mul b a
  mul_assoc : ∀ a b c : R, mul (mul a b) c = mul a (mul b c)
  one_mul : ∀ a : R, mul one a = a
  left_distrib : ∀ a b c : R, mul a (add b c) = add (mul a b) (mul a c)
  le_refl : ∀ a : R, le a a
  le_trans : ∀ {a b c : R}, le a b → le b c → le a c
  le_antisymm : ∀ {a b : R}, le a b → le b a → a = b
  le_total : ∀ a b : R, le a b ∨ le b a
  add_le_add_left : ∀ {a b : R}, le a b → ∀ c : R, le (add c a) (add c b)
  mul_nonneg : ∀ {a b : R}, le zero a → le zero b → le zero (mul a b)
  zero_lt_one : le zero one ∧ zero ≠ one

namespace OrderedRing

variable {R : Type u} [OrderedRing R]

abbrev rsub (a b : R) : R := add a (neg b)
abbrev rlt (a b : R) : Prop := le a b ∧ a ≠ b

def ofNat : Nat → R
  | 0 => zero
  | n + 1 => add (ofNat n) one

theorem add_zero (a : R) : add a zero = a := by
  rw [add_comm, zero_add]

theorem neg_add_cancel (a : R) : add (neg a) a = zero := by
  rw [add_comm, add_neg_cancel]

theorem mul_one (a : R) : mul a one = a := by
  rw [mul_comm, one_mul]

theorem right_distrib (a b c : R) : mul (add a b) c = add (mul a c) (mul b c) := by
  rw [mul_comm, left_distrib, mul_comm c a, mul_comm c b]

theorem add_left_cancel {a b c : R} (h : add a b = add a c) : b = c := by
  have h1 := congrArg (add (neg a)) h
  rw [← add_assoc, ← add_assoc, neg_add_cancel, zero_add, zero_add] at h1
  exact h1

theorem mul_zero (a : R) : mul a zero = zero := by
  have h : add (mul a zero) (mul a zero) = add (mul a zero) zero := by
    rw [← left_distrib, add_zero, add_zero]
  exact add_left_cancel h

theorem zero_mul (a : R) : mul zero a = zero := by
  rw [mul_comm, mul_zero]

theorem mul_neg (a b : R) : mul a (neg b) = neg (mul a b) := by
  have h : add (mul a b) (mul a (neg b)) = add (mul a b) (neg (mul a b)) := by
    rw [← left_distrib, add_neg_cancel, mul_zero, add_neg_cancel]
  exact add_left_cancel h

theorem neg_mul (a b : R) : mul (neg a) b = neg (mul a b) := by
  rw [mul_comm, mul_neg, mul_comm]

theorem neg_neg (a : R) : neg (neg a) = a := by
  have h : add (neg a) (neg (neg a)) = add (neg a) a := by
    rw [add_neg_cancel, neg_add_cancel]
  exact add_left_cancel h

theorem neg_zero : neg (zero : R) = zero := by
  have h : add (zero : R) (neg zero) = add zero zero := by
    rw [add_neg_cancel, zero_add]
  exact add_left_cancel h

theorem sub_self (a : R) : rsub a a = zero := add_neg_cancel a

theorem sub_add_cancel (a b : R) : add (rsub a b) b = a := by
  unfold rsub
  rw [add_assoc, neg_add_cancel, add_zero]

theorem add_sub_cancel (a b : R) : rsub (add a b) b = a := by
  unfold rsub
  rw [add_assoc, add_neg_cancel, add_zero]

theorem neg_sub (a b : R) : neg (rsub a b) = rsub b a := by
  unfold rsub
  have h : add (add a (neg b)) (neg (add a (neg b))) = add (add a (neg b)) (add b (neg a)) := by
    rw [add_neg_cancel]
    calc (zero : R) = add (add a (neg a)) (add (neg b) b) := by
          rw [add_neg_cancel, neg_add_cancel, zero_add]
      _ = add a (add (neg a) (add (neg b) b)) := by rw [add_assoc]
      _ = add a (add (add (neg b) b) (neg a)) := by rw [add_comm (neg a)]
      _ = add a (add (neg b) (add b (neg a))) := by rw [add_assoc]
      _ = add (add a (neg b)) (add b (neg a)) := by rw [← add_assoc]
  exact add_left_cancel h

theorem add_le_add_right {a b : R} (h : le a b) (c : R) : le (add a c) (add b c) := by
  rw [add_comm a c, add_comm b c]
  exact add_le_add_left h c

theorem add_le_add {a b c d : R} (hab : le a b) (hcd : le c d) : le (add a c) (add b d) :=
  le_trans (add_le_add_right hab c) (add_le_add_left hcd b)

theorem le_of_lt {a b : R} (h : rlt a b) : le a b := h.1

theorem ne_of_lt {a b : R} (h : rlt a b) : a ≠ b := h.2

theorem lt_irrefl (a : R) : ¬ rlt a a := fun h => h.2 rfl

theorem lt_of_lt_of_le {a b c : R} (hab : rlt a b) (hbc : le b c) : rlt a c :=
  ⟨le_trans hab.1 hbc, fun hac => hab.2 (le_antisymm hab.1 (hac ▸ hbc))⟩

theorem lt_of_le_of_lt {a b c : R} (hab : le a b) (hbc : rlt b c) : rlt a c :=
  ⟨le_trans hab hbc.1, fun hac => hbc.2 (le_antisymm hbc.1 (hac ▸ hab))⟩

theorem lt_trans {a b c : R} (hab : rlt a b) (hbc : rlt b c) : rlt a c :=
  lt_of_lt_of_le hab hbc.1

theorem not_le_of_lt {a b : R} (h : rlt a b) : ¬ le b a :=
  fun hba => h.2 (le_antisymm h.1 hba)

theorem lt_of_not_le {a b : R} (h : ¬ le b a) : rlt a b := by
  cases le_total a b with
  | inl hab => exact ⟨hab, fun heq => h (heq ▸ le_refl a)⟩
  | inr hba => exact absurd hba h

theorem add_lt_add_left {a b : R} (h : rlt a b) (c : R) : rlt (add c a) (add c b) :=
  ⟨add_le_add_left h.1 c, fun heq => h.2 (add_left_cancel heq)⟩

theorem add_lt_add_right {a b : R} (h : rlt a b) (c : R) : rlt (add a c) (add b c) := by
  rw [add_comm a c, add_comm b c]
  exact add_lt_add_left h c

theorem add_lt_add_of_lt_of_le {a b c d : R} (hab : rlt a b) (hcd : le c d) :
    rlt (add a c) (add b d) :=
  lt_of_lt_of_le (add_lt_add_right hab c) (add_le_add_left hcd b)

theorem add_lt_add_of_le_of_lt {a b c d : R} (hab : le a b) (hcd : rlt c d) :
    rlt (add a c) (add b d) :=
  lt_of_le_of_lt (add_le_add_right hab c) (add_lt_add_left hcd b)

theorem sub_nonneg {a b : R} (h : le b a) : le zero (rsub a b) := by
  have h1 := add_le_add_right h (neg b)
  rwa [add_neg_cancel] at h1

theorem sub_pos {a b : R} (h : rlt b a) : rlt zero (rsub a b) := by
  have h1 := add_lt_add_right h (neg b)
  rwa [add_neg_cancel] at h1

theorem le_of_sub_nonneg {a b : R} (h : le zero (rsub a b)) : le b a := by
  have h1 := add_le_add_right h b
  rw [zero_add, sub_add_cancel] at h1
  exact h1

theorem lt_of_sub_pos {a b : R} (h : rlt zero (rsub a b)) : rlt b a := by
  have h1 := add_lt_add_right h b
  rw [zero_add, sub_add_cancel] at h1
  exact h1

theorem neg_nonneg_of_nonpos {a : R} (h : le a zero) : le zero (neg a) := by
  have h1 := add_le_add_right h (neg a)
  rw [add_neg_cancel, zero_add] at h1
  exact h1

theorem mul_le_mul_of_nonneg_left {a b c : R} (h : le a b) (hc : le zero c) :
    le (mul c a) (mul c b) := by
  have hba : le zero (rsub b a) := sub_nonneg h
  have hprod : le zero (mul c (rsub b a)) := mul_nonneg hc hba
  unfold rsub at hprod
  rw [left_distrib, mul_neg] at hprod
  exact le_of_sub_nonneg hprod

theorem mul_le_mul_of_nonneg_right {a b c : R} (h : le a b) (hc : le zero c) :
    le (mul a c) (mul b c) := by
  rw [mul_comm a c, mul_comm b c]
  exact mul_le_mul_of_nonneg_left h hc

theorem sq_nonneg (a : R) : le zero (mul a a) := by
  cases le_total zero a with
  | inl h => exact mul_nonneg h h
  | inr h =>
    have hn : le zero (neg a) := neg_nonneg_of_nonpos h
    have hsq := mul_nonneg hn hn
    rw [neg_mul, mul_neg, neg_neg] at hsq
    exact hsq

theorem sq_le_sq_of_nonneg_le {a b : R} (ha : le zero a) (hab : le a b) :
    le (mul a a) (mul b b) := by
  have hb : le zero b := le_trans ha hab
  exact le_trans (mul_le_mul_of_nonneg_left hab ha) (mul_le_mul_of_nonneg_right hab hb)

theorem neg_mul_neg (a b : R) : mul (neg a) (neg b) = mul a b := by
  rw [neg_mul, mul_neg, neg_neg]

theorem mul_pos_of_pos_of_pos {a b : R} (ha : rlt zero a) (hb : rlt zero b)
    (h_no_zero_div : ∀ x y : R, mul x y = zero → x = zero ∨ y = zero) :
    rlt zero (mul a b) := by
  refine ⟨mul_nonneg ha.1 hb.1, fun h => ?_⟩
  cases h_no_zero_div a b h.symm with
  | inl h0 => exact ha.2 h0.symm
  | inr h0 => exact hb.2 h0.symm

theorem ofNat_nonneg : ∀ n : Nat, le (zero : R) (ofNat n)
  | 0 => le_refl zero
  | n + 1 => by
    unfold ofNat
    have h := add_le_add (ofNat_nonneg n) zero_lt_one.1
    rwa [zero_add] at h

theorem ofNat_add (m n : Nat) : ofNat (m + n) = add (ofNat m : R) (ofNat n) := by
  induction n with
  | zero => simp [ofNat, add_zero]
  | succ k ih =>
    change add (ofNat (m + k)) one = add (ofNat m) (add (ofNat k) one)
    rw [ih, add_assoc]

theorem ofNat_le_ofNat {m n : Nat} (h : m ≤ n) : le (ofNat m : R) (ofNat n) := by
  have ⟨k, hk⟩ := Nat.exists_eq_add_of_le h
  subst hk
  rw [ofNat_add]
  have h1 := add_le_add_left (ofNat_nonneg (R := R) k) (ofNat m)
  rwa [add_zero] at h1

theorem ofNat_lt_ofNat {m n : Nat} (h : m < n) : rlt (ofNat m : R) (ofNat n) := by
  have h1 : m + 1 ≤ n := h
  have hle : le (ofNat (m + 1) : R) (ofNat n) := ofNat_le_ofNat h1
  have hstep : rlt (ofNat m : R) (ofNat (m + 1)) := by
    change rlt (ofNat m) (add (ofNat m) one)
    have hlt := add_lt_add_left (R := R) zero_lt_one (ofNat m)
    rwa [add_zero] at hlt
  exact lt_of_lt_of_le hstep hle

/-- In any ordered ring with `0 < 1`, `n * b` is strictly increasing in `n : Nat`
    whenever `0 < b`. -/
theorem ofNat_mul_lt_ofNat_mul {m n : Nat} {b : R} (hmn : m < n) (hb : rlt zero b) :
    rlt (mul (ofNat m) b) (mul (ofNat n) b) := by
  have h1 : m + 1 ≤ n := hmn
  have hle : le (mul (ofNat (m + 1)) b) (mul (ofNat n) b) :=
    mul_le_mul_of_nonneg_right (ofNat_le_ofNat h1) hb.1
  have hstep : rlt (mul (ofNat m) b) (mul (ofNat (m + 1)) b) := by
    change rlt (mul (ofNat m) b) (mul (add (ofNat m) one) b)
    rw [right_distrib, one_mul]
    have hlt := add_lt_add_left hb (mul (ofNat m) b)
    rwa [add_zero] at hlt
  exact lt_of_lt_of_le hstep hle

/-- If `0 ≤ a < b` and `b = a + d` with `0 < d` and `0 < a + b`, or simply if
    `0 < b - a` and `0 < b` in an ordered domain, `a^2 < b^2`.
    Even better: we only need `a * a < b * b` when `0 < a` or `a = 0 ∧ 0 < b` in an
    ordered ring that has no zero divisors (`OrderedDomain`), OR directly prove
    `min_d * min_d < diff * diff` using `OrderedDomain`. -/
theorem mul_pos_cancel_nat {m n : Nat} {b : R} (hb : rlt zero b)
    (h : rlt (mul (ofNat m) b) (mul (ofNat n) b)) : m < n := by
  cases Nat.lt_or_ge m n with
  | inl hlt => exact hlt
  | inr hge =>
    have hle := mul_le_mul_of_nonneg_right (ofNat_le_ofNat (R := R) hge) hb.1
    exact absurd hle (not_le_of_lt h)

end OrderedRing

/-- An ordered integral domain (ordered commutative ring with no zero divisors,
    e.g., `ℤ`, `ℚ`, `ℝ`). Needed for `0 < x → 0 < y → 0 < x * y`. -/
class OrderedDomain (R : Type u) extends OrderedRing R where
  mul_eq_zero : ∀ {a b : R}, OrderedRing.mul a b = OrderedRing.zero →
    a = OrderedRing.zero ∨ b = OrderedRing.zero

namespace OrderedDomain

variable {R : Type u} [OrderedDomain R]

theorem mul_pos {a b : R} (ha : OrderedRing.rlt OrderedRing.zero a)
    (hb : OrderedRing.rlt OrderedRing.zero b) :
    OrderedRing.rlt OrderedRing.zero (OrderedRing.mul a b) :=
  OrderedRing.mul_pos_of_pos_of_pos ha hb (fun _ _ h => OrderedDomain.mul_eq_zero h)

theorem sq_pos {a : R} (ha : OrderedRing.rlt OrderedRing.zero a) :
    OrderedRing.rlt OrderedRing.zero (OrderedRing.mul a a) :=
  mul_pos ha ha

theorem sq_lt_sq_of_nonneg_lt {a b : R} (ha : OrderedRing.le OrderedRing.zero a)
    (hab : OrderedRing.rlt a b) :
    OrderedRing.rlt (OrderedRing.mul a a) (OrderedRing.mul b b) := by
  have hdiff : OrderedRing.rlt OrderedRing.zero (OrderedRing.rsub b a) :=
    OrderedRing.sub_pos hab
  have hsum : OrderedRing.rlt OrderedRing.zero (OrderedRing.add b a) := by
    have hb : OrderedRing.rlt OrderedRing.zero b := OrderedRing.lt_of_le_of_lt ha hab
    have h := OrderedRing.add_lt_add_of_lt_of_le hb ha
    rwa [OrderedRing.zero_add] at h
  have hprod : OrderedRing.rlt OrderedRing.zero
      (OrderedRing.mul (OrderedRing.add b a) (OrderedRing.rsub b a)) :=
    mul_pos hsum hdiff
  have hident : OrderedRing.mul (OrderedRing.add b a) (OrderedRing.rsub b a) =
      OrderedRing.rsub (OrderedRing.mul b b) (OrderedRing.mul a a) := by
    unfold OrderedRing.rsub
    rw [OrderedRing.left_distrib, OrderedRing.right_distrib, OrderedRing.right_distrib]
    rw [OrderedRing.mul_neg, OrderedRing.mul_neg, OrderedRing.mul_comm a b]
    rw [OrderedRing.add_assoc, ← OrderedRing.add_assoc (OrderedRing.mul b a)]
    rw [OrderedRing.add_neg_cancel, OrderedRing.zero_add]
  rw [hident] at hprod
  exact OrderedRing.lt_of_sub_pos hprod

end OrderedDomain

/-- Concrete instance: `Int` is an `OrderedDomain`, proving all structures are inhabited. -/
instance : OrderedDomain Int where
  zero := 0
  one := 1
  add := Int.add
  neg := Int.neg
  mul := Int.mul
  le := (· ≤ ·)
  add_comm := Int.add_comm
  add_assoc := Int.add_assoc
  zero_add := Int.zero_add
  add_neg_cancel := Int.add_right_neg
  mul_comm := Int.mul_comm
  mul_assoc := Int.mul_assoc
  one_mul := Int.one_mul
  left_distrib := Int.mul_add
  le_refl := Int.le_refl
  le_trans := Int.le_trans
  le_antisymm := Int.le_antisymm
  le_total := Int.le_total
  add_le_add_left := fun h c => Int.add_le_add_left h c
  mul_nonneg := Int.mul_nonneg
  zero_lt_one := ⟨by omega, by omega⟩
  mul_eq_zero := fun h => Int.mul_eq_zero.mp h

/-- Metric space over an ordered ring `R`, capturing triangle inequality, symmetry,
    non-negativity, and zero self-distance without custom axioms. -/
class MetricSpace (P : Type u) (R : Type v) [OrderedRing R] where
  dist : P → P → R
  dist_nonneg : ∀ x y : P, OrderedRing.le OrderedRing.zero (dist x y)
  dist_self : ∀ x : P, dist x x = OrderedRing.zero
  dist_symm : ∀ x y : P, dist x y = dist y x
  dist_triangle : ∀ x y z : P, OrderedRing.le (dist x z) (OrderedRing.add (dist x y) (dist y z))

/-- 3D Cartesian point/vector over scalar ring `R`. -/
structure Vec3 (R : Type u) where
  x : R
  y : R
  z : R

namespace Vec3

/-- Squared Euclidean distance `‖q - p‖₂²` in 3D, matching `dx*dx + dy*dy + dz*dz`
    in `pair_list.rs` and `rebuild.rs`. -/
def distSq {R : Type u} [OrderedRing R] (p q : Vec3 R) : R :=
  let dx := OrderedRing.rsub q.x p.x
  let dy := OrderedRing.rsub q.y p.y
  let dz := OrderedRing.rsub q.z p.z
  OrderedRing.add (OrderedRing.add (OrderedRing.mul dx dx) (OrderedRing.mul dy dy))
    (OrderedRing.mul dz dz)

theorem distSq_nonneg {R : Type u} [OrderedRing R] (p q : Vec3 R) :
    OrderedRing.le OrderedRing.zero (distSq p q) := by
  unfold distSq
  have h1 := OrderedRing.add_le_add (OrderedRing.sq_nonneg (OrderedRing.rsub q.x p.x))
    (OrderedRing.sq_nonneg (OrderedRing.rsub q.y p.y))
  rw [OrderedRing.zero_add] at h1
  have h2 := OrderedRing.add_le_add h1 (OrderedRing.sq_nonneg (OrderedRing.rsub q.z p.z))
  rwa [OrderedRing.zero_add] at h2

theorem distSq_symm {R : Type u} [OrderedRing R] (p q : Vec3 R) :
    distSq p q = distSq q p := by
  unfold distSq
  dsimp only
  have hsq : ∀ a b : R,
      OrderedRing.mul (OrderedRing.rsub b a) (OrderedRing.rsub b a) =
      OrderedRing.mul (OrderedRing.rsub a b) (OrderedRing.rsub a b) := by
    intro a b
    rw [← OrderedRing.neg_sub a b, OrderedRing.neg_mul_neg]
  rw [hsq p.x q.x, hsq p.y q.y, hsq p.z q.z]

/-- Concrete 3D metric space (`L¹` metric on `Vec3 Int`), showing `MetricSpace` is
    inhabited on 3D coordinate spaces. -/
instance : MetricSpace (Vec3 Int) Int where
  dist p q := ((q.x - p.x).natAbs : Int) + ((q.y - p.y).natAbs : Int) + ((q.z - p.z).natAbs : Int)
  dist_nonneg p q := by
    change (0 : Int) ≤ ((q.x - p.x).natAbs : Int) + ((q.y - p.y).natAbs : Int) + ((q.z - p.z).natAbs : Int)
    omega
  dist_self p := by
    change ((p.x - p.x).natAbs : Int) + ((p.y - p.y).natAbs : Int) + ((p.z - p.z).natAbs : Int) = 0
    simp
  dist_symm p q := by
    have h : ∀ a b : Int, (b - a).natAbs = (a - b).natAbs := fun a b => by omega
    simp [h]
  dist_triangle p q r := by
    change ((r.x - p.x).natAbs : Int) + ((r.y - p.y).natAbs : Int) + ((r.z - p.z).natAbs : Int) ≤
      (((q.x - p.x).natAbs : Int) + ((q.y - p.y).natAbs : Int) + ((q.z - p.z).natAbs : Int)) +
      (((r.x - q.x).natAbs : Int) + ((r.y - q.y).natAbs : Int) + ((r.z - q.z).natAbs : Int))
    have h1 : ∀ a b c : Int, (c - a).natAbs ≤ (b - a).natAbs + (c - b).natAbs := fun a b c => by omega
    have hx := h1 p.x q.x r.x
    have hy := h1 p.y q.y r.y
    have hz := h1 p.z q.z r.z
    omega

end Vec3

/-! ## Section 2: Polydisperse Verlet Skin Completeness (`rebuild.rs`, `pair_list.rs`) -/

section VerletSkin

variable {P : Type u} {R : Type v} [OrderedRing R] [MetricSpace P R]

/-- Per-atom displacement budget `(skin_fraction - 1) * r_i` from `rebuild.rs:displacement_exceeded`. -/
def perAtomBudget (skinFraction radius : R) : R :=
  OrderedRing.mul (OrderedRing.rsub skinFraction OrderedRing.one) radius

/-- Polydisperse build-time pair cutoff `(r_i + r_j) * skin_fraction` from `pair_list.rs`. -/
def pairBuildCutoff (skinFraction ri rj : R) : R :=
  OrderedRing.mul (OrderedRing.add ri rj) skinFraction

/-- When `skin_fraction ≥ 1` and `r_i ≥ 0`, the per-atom displacement budget is non-negative. -/
theorem perAtomBudget_nonneg {skinFraction r : R}
    (hskin : OrderedRing.le OrderedRing.one skinFraction)
    (hr : OrderedRing.le OrderedRing.zero r) :
    OrderedRing.le OrderedRing.zero (perAtomBudget skinFraction r) :=
  OrderedRing.mul_nonneg (OrderedRing.sub_nonneg hskin) hr

/-- Key algebraic identity for polydisperse Verlet skins:
    `(s - 1) * r_i + (r_i + r_j) + (s - 1) * r_j = (r_i + r_j) * s`. -/
theorem verlet_budget_identity (skinFraction ri rj : R) :
    OrderedRing.add
      (OrderedRing.add (perAtomBudget skinFraction ri) (OrderedRing.add ri rj))
      (perAtomBudget skinFraction rj) =
    pairBuildCutoff skinFraction ri rj := by
  unfold perAtomBudget pairBuildCutoff OrderedRing.rsub
  have h1 : ∀ r : R,
      OrderedRing.add (OrderedRing.mul (OrderedRing.add skinFraction (OrderedRing.neg OrderedRing.one)) r) r =
      OrderedRing.mul r skinFraction := by
    intro r
    rw [OrderedRing.right_distrib, OrderedRing.neg_mul, OrderedRing.one_mul]
    rw [OrderedRing.add_assoc, OrderedRing.neg_add_cancel, OrderedRing.add_zero, OrderedRing.mul_comm]
  calc OrderedRing.add
        (OrderedRing.add
          (OrderedRing.mul (OrderedRing.add skinFraction (OrderedRing.neg OrderedRing.one)) ri)
          (OrderedRing.add ri rj))
        (OrderedRing.mul (OrderedRing.add skinFraction (OrderedRing.neg OrderedRing.one)) rj)
      = OrderedRing.add
          (OrderedRing.add
            (OrderedRing.mul (OrderedRing.add skinFraction (OrderedRing.neg OrderedRing.one)) ri) ri)
          (OrderedRing.add rj
            (OrderedRing.mul (OrderedRing.add skinFraction (OrderedRing.neg OrderedRing.one)) rj)) := by
        rw [← OrderedRing.add_assoc, OrderedRing.add_assoc]
    _ = OrderedRing.add (OrderedRing.mul ri skinFraction) (OrderedRing.mul rj skinFraction) := by
        rw [h1 ri, OrderedRing.add_comm rj, h1 rj]
    _ = OrderedRing.mul (OrderedRing.add ri rj) skinFraction := by
        rw [OrderedRing.right_distrib]

/-- Two-step triangle inequality bounding build-time separation `d(pos0 i, pos0 j)` by
    current separation `d(pos i, pos j)` plus both atoms' displacements since build. -/
theorem dist_build_le_curr_plus_disp (p0i p0j pi pj : P) :
    OrderedRing.le (MetricSpace.dist (R := R) p0i p0j)
      (OrderedRing.add
        (OrderedRing.add (MetricSpace.dist (R := R) pi p0i) (MetricSpace.dist (R := R) pi pj))
        (MetricSpace.dist (R := R) pj p0j)) := by
  have h1 := MetricSpace.dist_triangle (R := R) p0i pi p0j
  have h2 := MetricSpace.dist_triangle (R := R) pi pj p0j
  have h3 := OrderedRing.add_le_add_left h2 (MetricSpace.dist (R := R) p0i pi)
  have h4 := OrderedRing.le_trans h1 h3
  rw [← OrderedRing.add_assoc, MetricSpace.dist_symm (R := R) p0i pi] at h4
  exact h4

/-- **Theorem 1 (Polydisperse Verlet Skin Completeness).**
    Suppose a neighbor list `inList` built at positions `pos0` contains every pair `(i, j)`
    satisfying `d(pos0 i, pos0 j) ≤ (r_i + r_j) * skin_fraction`.
    If at a later step every atom `k` satisfies the `rebuild.rs:displacement_exceeded` bound
    `d(pos k, pos0 k) ≤ (skin_fraction - 1) * r_k` (for `skin_fraction ≥ 1`),
    then EVERY pair `(i, j)` currently within interaction range `d(pos i, pos j) ≤ r_i + r_j`
    was within `(r_i + r_j) * skin_fraction` at build time and is therefore guaranteed to be
    in `inList`. -/
theorem polydisperse_verlet_skin_complete
    {AtomId : Type w}
    (pos0 pos : AtomId → P)
    (radius : AtomId → R)
    (skinFraction : R)
    (inList : AtomId → AtomId → Prop)
    (h_build_complete : ∀ i j,
      OrderedRing.le (MetricSpace.dist (pos0 i) (pos0 j))
        (pairBuildCutoff skinFraction (radius i) (radius j)) →
      inList i j)
    (h_disp : ∀ k,
      OrderedRing.le (MetricSpace.dist (pos k) (pos0 k))
        (perAtomBudget skinFraction (radius k)))
    {i j : AtomId}
    (h_interact : OrderedRing.le (MetricSpace.dist (pos i) (pos j))
      (OrderedRing.add (radius i) (radius j))) :
    inList i j := by
  apply h_build_complete
  have htri := dist_build_le_curr_plus_disp (R := R) (pos0 i) (pos0 j) (pos i) (pos j)
  have hsum := OrderedRing.add_le_add
    (OrderedRing.add_le_add (h_disp i) h_interact)
    (h_disp j)
  rw [verlet_budget_identity] at hsum
  exact OrderedRing.le_trans htri hsum

/-- Strict-inequality variant matching `pair_list.rs` (`r² < (r_i + r_j)² * skin_fraction²`):
    if `d(pos i, pos j) < r_i + r_j` and every displacement satisfies
    `d(pos k, pos0 k) ≤ (skin_fraction - 1) * r_k`, then
    `d(pos0 i, pos0 j) < (r_i + r_j) * skin_fraction`. -/
theorem polydisperse_verlet_skin_complete_strict
    {AtomId : Type w}
    (pos0 pos : AtomId → P)
    (radius : AtomId → R)
    (skinFraction : R)
    (inList : AtomId → AtomId → Prop)
    (h_build_complete : ∀ i j,
      OrderedRing.rlt (MetricSpace.dist (pos0 i) (pos0 j))
        (pairBuildCutoff skinFraction (radius i) (radius j)) →
      inList i j)
    (h_disp : ∀ k,
      OrderedRing.le (MetricSpace.dist (pos k) (pos0 k))
        (perAtomBudget skinFraction (radius k)))
    {i j : AtomId}
    (h_interact : OrderedRing.rlt (MetricSpace.dist (pos i) (pos j))
      (OrderedRing.add (radius i) (radius j))) :
    inList i j := by
  apply h_build_complete
  have htri := dist_build_le_curr_plus_disp (R := R) (pos0 i) (pos0 j) (pos i) (pos j)
  have h1 := OrderedRing.add_lt_add_of_le_of_lt (h_disp i) h_interact
  have hsum := OrderedRing.add_lt_add_of_lt_of_le h1 (h_disp j)
  rw [verlet_budget_identity] at hsum
  exact OrderedRing.lt_of_le_of_lt htri hsum

/-- Contrapositive form: if a pair `(i, j)` is currently within interaction range
    `d(pos i, pos j) ≤ r_i + r_j` yet was outside the build cutoff
    `d(pos0 i, pos0 j) > (r_i + r_j) * skin_fraction`, then at least one of `i` or `j`
    strictly exceeded its per-atom displacement budget (forcing `displacement_exceeded = true`). -/
theorem polydisperse_verlet_rebuild_triggered
    {AtomId : Type w}
    (pos0 pos : AtomId → P)
    (radius : AtomId → R)
    (skinFraction : R)
    {i j : AtomId}
    (h_outside : OrderedRing.rlt (pairBuildCutoff skinFraction (radius i) (radius j))
      (MetricSpace.dist (pos0 i) (pos0 j)))
    (h_interact : OrderedRing.le (MetricSpace.dist (pos i) (pos j))
      (OrderedRing.add (radius i) (radius j))) :
    OrderedRing.rlt (perAtomBudget skinFraction (radius i)) (MetricSpace.dist (pos i) (pos0 i)) ∨
    OrderedRing.rlt (perAtomBudget skinFraction (radius j)) (MetricSpace.dist (pos j) (pos0 j)) := by
  cases OrderedRing.le_total (MetricSpace.dist (pos i) (pos0 i))
      (perAtomBudget skinFraction (radius i)) with
  | inr hi_ge =>
    cases OrderedRing.le_total (MetricSpace.dist (pos j) (pos0 j))
        (perAtomBudget skinFraction (radius j)) with
    | inr hj_ge =>
      -- Either could be equal; check if i is strict
      by_cases hi_eq : perAtomBudget skinFraction (radius i) = MetricSpace.dist (pos i) (pos0 i)
      · by_cases hj_eq : perAtomBudget skinFraction (radius j) = MetricSpace.dist (pos j) (pos0 j)
        · exfalso
          have htri := dist_build_le_curr_plus_disp (R := R) (pos0 i) (pos0 j) (pos i) (pos j)
          have hi_le : OrderedRing.le (MetricSpace.dist (pos i) (pos0 i))
              (perAtomBudget skinFraction (radius i)) := hi_eq ▸ OrderedRing.le_refl _
          have hj_le : OrderedRing.le (MetricSpace.dist (pos j) (pos0 j))
              (perAtomBudget skinFraction (radius j)) := hj_eq ▸ OrderedRing.le_refl _
          have hsum := OrderedRing.add_le_add
            (OrderedRing.add_le_add hi_le h_interact) hj_le
          rw [verlet_budget_identity] at hsum
          exact OrderedRing.not_le_of_lt h_outside (OrderedRing.le_trans htri hsum)
        · exact Or.inr ⟨hj_ge, hj_eq⟩
      · exact Or.inl ⟨hi_ge, hi_eq⟩
    | inl hj_le =>
      by_cases hi_eq : perAtomBudget skinFraction (radius i) = MetricSpace.dist (pos i) (pos0 i)
      · exfalso
        have htri := dist_build_le_curr_plus_disp (R := R) (pos0 i) (pos0 j) (pos i) (pos j)
        have hi_le : OrderedRing.le (MetricSpace.dist (pos i) (pos0 i))
            (perAtomBudget skinFraction (radius i)) := hi_eq ▸ OrderedRing.le_refl _
        have hsum := OrderedRing.add_le_add
          (OrderedRing.add_le_add hi_le h_interact) hj_le
        rw [verlet_budget_identity] at hsum
        exact OrderedRing.not_le_of_lt h_outside (OrderedRing.le_trans htri hsum)
      · exact Or.inl ⟨hi_ge, hi_eq⟩
  | inl hi_le =>
    cases OrderedRing.le_total (MetricSpace.dist (pos j) (pos0 j))
        (perAtomBudget skinFraction (radius j)) with
    | inl hj_le =>
      exfalso
      have htri := dist_build_le_curr_plus_disp (R := R) (pos0 i) (pos0 j) (pos i) (pos j)
      have hsum := OrderedRing.add_le_add
        (OrderedRing.add_le_add hi_le h_interact) hj_le
      rw [verlet_budget_identity] at hsum
      exact OrderedRing.not_le_of_lt h_outside (OrderedRing.le_trans htri hsum)
    | inr hj_ge =>
      by_cases hj_eq : perAtomBudget skinFraction (radius j) = MetricSpace.dist (pos j) (pos0 j)
      · exfalso
        have htri := dist_build_le_curr_plus_disp (R := R) (pos0 i) (pos0 j) (pos i) (pos j)
        have hj_le : OrderedRing.le (MetricSpace.dist (pos j) (pos0 j))
            (perAtomBudget skinFraction (radius j)) := hj_eq ▸ OrderedRing.le_refl _
        have hsum := OrderedRing.add_le_add
          (OrderedRing.add_le_add hi_le h_interact) hj_le
        rw [verlet_budget_identity] at hsum
        exact OrderedRing.not_le_of_lt h_outside (OrderedRing.le_trans htri hsum)
      · exact Or.inr ⟨hj_ge, hj_eq⟩

end VerletSkin

/-! ## Section 3: 3D Bin-Grid and Spherical Stencil Completeness (`grid.rs`) -/

section BinStencil

variable {R : Type u} [OrderedDomain R]

/-- 3D orthogonal bin grid parameters matching `grid.rs:compute_bin_grid`. -/
structure BinGrid (R : Type u) [OrderedDomain R] where
  origin : Vec3 R
  binSize : Vec3 R
  nx : Nat
  ny : Nat
  nz : Nat
  sx : Nat
  sy : Nat
  sz : Nat
  rCut : R
  bsx_pos : OrderedRing.rlt OrderedRing.zero binSize.x
  bsy_pos : OrderedRing.rlt OrderedRing.zero binSize.y
  bsz_pos : OrderedRing.rlt OrderedRing.zero binSize.z
  rCut_pos : OrderedRing.rlt OrderedRing.zero rCut
  /-- Stencil half-widths cover `ceil(r_cut / bin_size)` along each axis (`grid.rs` L62-67). -/
  sx_covers : OrderedRing.le rCut (OrderedRing.mul (OrderedRing.ofNat sx) binSize.x)
  sy_covers : OrderedRing.le rCut (OrderedRing.mul (OrderedRing.ofNat sy) binSize.y)
  sz_covers : OrderedRing.le rCut (OrderedRing.mul (OrderedRing.ofNat sz) binSize.z)

/-- Row-major linear cell index `cx * ny * nz + cy * nz + cz` (`grid.rs` L16, `pair_list.rs` L325). -/
def cellIndex (ny nz cx cy cz : Nat) : Nat :=
  cx * (ny * nz) + cy * nz + cz

/-- Signed row-major 3D-to-1D stencil offset `dx * ny * nz + dy * nz + dz` (`grid.rs` L102). -/
def stencilOffset (ny nz : Nat) (dx dy dz : Int) : Int :=
  dx * ((ny * nz : Nat) : Int) + dy * (nz : Int) + dz

/-- Valid grid coordinates map to a cell index strictly below `nx * ny * nz`. -/
theorem cellIndex_lt {nx ny nz cx cy cz : Nat}
    (hx : cx < nx) (hy : cy < ny) (hz : cz < nz) :
    cellIndex ny nz cx cy cz < nx * (ny * nz) := by
  unfold cellIndex
  have h1 : cy * nz + cz < ny * nz := by
    have hcy : cy + 1 ≤ ny := hy
    calc cy * nz + cz < cy * nz + nz := Nat.add_lt_add_left hz _
      _ = (cy + 1) * nz := by rw [Nat.succ_mul]
      _ ≤ ny * nz := Nat.mul_le_mul_right nz hcy
  calc cx * (ny * nz) + cy * nz + cz
      = cx * (ny * nz) + (cy * nz + cz) := by rw [Nat.add_assoc]
    _ < cx * (ny * nz) + ny * nz := Nat.add_lt_add_left h1 _
    _ = (cx + 1) * (ny * nz) := by rw [Nat.succ_mul]
    _ ≤ nx * (ny * nz) := Nat.mul_le_mul_right (ny * nz) hx

/-- Row-major `cellIndex` is injective on `[0, nx) × [0, ny) × [0, nz)`. -/
theorem cellIndex_injective {ny nz cx1 cy1 cz1 cx2 cy2 cz2 : Nat}
    (hy1 : cy1 < ny) (hz1 : cz1 < nz)
    (hy2 : cy2 < ny) (hz2 : cz2 < nz)
    (heq : cellIndex ny nz cx1 cy1 cz1 = cellIndex ny nz cx2 cy2 cz2) :
    cx1 = cx2 ∧ cy1 = cy2 ∧ cz1 = cz2 := by
  unfold cellIndex at heq
  have hnz_pos : 0 < nz := Nat.lt_of_le_of_lt (Nat.zero_le _) hz1
  have hny_pos : 0 < ny := Nat.lt_of_le_of_lt (Nat.zero_le _) hy1
  have hmod1 : (cx1 * (ny * nz) + cy1 * nz + cz1) % nz = cz1 := by
    have hmul : cx1 * (ny * nz) + cy1 * nz = (cx1 * ny + cy1) * nz := by
      rw [Nat.add_mul, Nat.mul_assoc]
    rw [hmul, Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hz1]
  have hmod2 : (cx2 * (ny * nz) + cy2 * nz + cz2) % nz = cz2 := by
    have hmul : cx2 * (ny * nz) + cy2 * nz = (cx2 * ny + cy2) * nz := by
      rw [Nat.add_mul, Nat.mul_assoc]
    rw [hmul, Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hz2]
  have hcz : cz1 = cz2 := by rw [← hmod1, heq, hmod2]
  subst hcz
  have hdiv1 : (cx1 * (ny * nz) + cy1 * nz + cz1) / nz = cx1 * ny + cy1 := by
    have hmul : cx1 * (ny * nz) + cy1 * nz = (cx1 * ny + cy1) * nz := by
      rw [Nat.add_mul, Nat.mul_assoc]
    rw [hmul, Nat.mul_comm, Nat.mul_add_div hnz_pos, Nat.div_eq_of_lt hz1, Nat.add_zero]
  have hdiv2 : (cx2 * (ny * nz) + cy2 * nz + cz1) / nz = cx2 * ny + cy2 := by
    have hmul : cx2 * (ny * nz) + cy2 * nz = (cx2 * ny + cy2) * nz := by
      rw [Nat.add_mul, Nat.mul_assoc]
    rw [hmul, Nat.mul_comm, Nat.mul_add_div hnz_pos, Nat.div_eq_of_lt hz2, Nat.add_zero]
  have hxy : cx1 * ny + cy1 = cx2 * ny + cy2 := by rw [← hdiv1, heq, hdiv2]
  have hcy : cy1 = cy2 := by
    have hm1 : (cx1 * ny + cy1) % ny = cy1 := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hy1]
    have hm2 : (cx2 * ny + cy2) % ny = cy2 := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hy2]
    rw [← hm1, hxy, hm2]
  subst hcy
  have hcx : cx1 = cx2 := by
    have hd1 : (cx1 * ny + cy1) / ny = cx1 := by
      rw [Nat.mul_comm, Nat.mul_add_div hny_pos, Nat.div_eq_of_lt hy1, Nat.add_zero]
    have hd2 : (cx2 * ny + cy1) / ny = cx2 := by
      rw [Nat.mul_comm, Nat.mul_add_div hny_pos, Nat.div_eq_of_lt hy2, Nat.add_zero]
    rw [← hd1, hxy, hd2]
  exact ⟨hcx, rfl, rfl⟩

/-- Adding the 1D stencil offset shifts `cellIndex c1` to `cellIndex c2` exactly. -/
theorem cellIndex_add_stencilOffset (ny nz cx1 cy1 cz1 cx2 cy2 cz2 : Nat) :
    (cellIndex ny nz cx1 cy1 cz1 : Int) +
      stencilOffset ny nz ((cx2 : Int) - cx1) ((cy2 : Int) - cy1) ((cz2 : Int) - cz1) =
    (cellIndex ny nz cx2 cy2 cz2 : Int) := by
  unfold cellIndex stencilOffset
  push_cast
  have h1 : ((cx2 : Int) - cx1) * ((ny : Int) * nz) = cx2 * (ny * nz) - cx1 * (ny * nz) :=
    Int.sub_mul _ _ _
  have h2 : ((cy2 : Int) - cy1) * (nz : Int) = cy2 * nz - cy1 * nz :=
    Int.sub_mul _ _ _
  omega

/-- 1D bin membership: `origin + c * bs ≤ coord < origin + (c + 1) * bs`,
    matching `c = floor((coord - origin) / bs)`. -/
def InBin1D (origin bs coord : R) (c : Nat) : Prop :=
  OrderedRing.le (OrderedRing.add origin (OrderedRing.mul (OrderedRing.ofNat c) bs)) coord ∧
  OrderedRing.rlt coord (OrderedRing.add origin (OrderedRing.mul (OrderedRing.ofNat (c + 1)) bs))

/-- 3D bin membership in grid `g`. -/
def InBin (g : BinGrid R) (p : Vec3 R) (cx cy cz : Nat) : Prop :=
  cx < g.nx ∧ cy < g.ny ∧ cz < g.nz ∧
  InBin1D g.origin.x g.binSize.x p.x cx ∧
  InBin1D g.origin.y g.binSize.y p.y cy ∧
  InBin1D g.origin.z g.binSize.z p.z cz

/-- Minimum possible 1D distance between two cells separated by integer offset `d`:
    `max(0, |d| - 1) * bs` (`grid.rs` L97-99: `d.unsigned_abs().saturating_sub(1) * bs`). -/
def minCellDist1D (bs : R) (d : Int) : R :=
  OrderedRing.mul (OrderedRing.ofNat (d.natAbs - 1)) bs

theorem minCellDist1D_nonneg {bs : R} (hbs : OrderedRing.le OrderedRing.zero bs) (d : Int) :
    OrderedRing.le OrderedRing.zero (minCellDist1D bs d) :=
  OrderedRing.mul_nonneg (OrderedRing.ofNat_nonneg _) hbs

/-- When two points lie in bins `c1, c2` with `|c2 - c1| ≥ 2`, the minimum cell separation
    `(|c2 - c1| - 1) * bs` is strictly less than the actual coordinate separation `|q - p|`,
    so `minCellDist1D² < (q - p)²`. -/
theorem minCellDist1D_sq_lt_of_ge_two {origin bs p q : R} {c1 c2 : Nat}
    (hbs : OrderedRing.rlt OrderedRing.zero bs)
    (hp : InBin1D origin bs p c1) (hq : InBin1D origin bs q c2)
    (hge : 2 ≤ ((c2 : Int) - (c1 : Int)).natAbs) :
    OrderedRing.rlt
      (OrderedRing.mul (minCellDist1D bs ((c2 : Int) - c1)) (minCellDist1D bs ((c2 : Int) - c1)))
      (OrderedRing.mul (OrderedRing.rsub q p) (OrderedRing.rsub q p)) := by
  have hnonneg : OrderedRing.le OrderedRing.zero (minCellDist1D bs ((c2 : Int) - c1)) :=
    minCellDist1D_nonneg hbs.1 _
  cases Nat.lt_or_ge c1 c2 with
  | inl hlt =>
    have hnat : ((c2 : Int) - c1).natAbs = c2 - c1 := by omega
    have hsub : c1 + 1 + (c2 - c1 - 1) = c2 := by omega
    have hstrict : OrderedRing.rlt (minCellDist1D bs ((c2 : Int) - c1)) (OrderedRing.rsub q p) := by
      unfold minCellDist1D
      rw [hnat]
      have h1 : OrderedRing.rlt
          (OrderedRing.add p (OrderedRing.mul (OrderedRing.ofNat (c2 - c1 - 1)) bs)) q := by
        have hstep := OrderedRing.add_lt_add_right hp.2
          (OrderedRing.mul (OrderedRing.ofNat (c2 - c1 - 1)) bs)
        rw [OrderedRing.add_assoc, ← OrderedRing.right_distrib,
          ← OrderedRing.ofNat_add, hsub] at hstep
        exact OrderedRing.lt_of_lt_of_le hstep hq.1
      have h2 := OrderedRing.add_lt_add_right h1 (OrderedRing.neg p)
      rw [OrderedRing.add_comm p, OrderedRing.add_assoc, OrderedRing.add_neg_cancel,
        OrderedRing.add_zero] at h2
      exact h2
    exact OrderedDomain.sq_lt_sq_of_nonneg_lt hnonneg hstrict
  | inr hge_c =>
    have hnat : ((c2 : Int) - c1).natAbs = c1 - c2 := by omega
    have hsub : c2 + 1 + (c1 - c2 - 1) = c1 := by omega
    have hstrict : OrderedRing.rlt (minCellDist1D bs ((c2 : Int) - c1)) (OrderedRing.rsub p q) := by
      unfold minCellDist1D
      rw [hnat]
      have h1 : OrderedRing.rlt
          (OrderedRing.add q (OrderedRing.mul (OrderedRing.ofNat (c1 - c2 - 1)) bs)) p := by
        have hstep := OrderedRing.add_lt_add_right hq.2
          (OrderedRing.mul (OrderedRing.ofNat (c1 - c2 - 1)) bs)
        rw [OrderedRing.add_assoc, ← OrderedRing.right_distrib,
          ← OrderedRing.ofNat_add, hsub] at hstep
        exact OrderedRing.lt_of_lt_of_le hstep hp.1
      have h2 := OrderedRing.add_lt_add_right h1 (OrderedRing.neg q)
      rw [OrderedRing.add_comm q, OrderedRing.add_assoc, OrderedRing.add_neg_cancel,
        OrderedRing.add_zero] at h2
      exact h2
    have hsq := OrderedDomain.sq_lt_sq_of_nonneg_lt hnonneg hstrict
    have hsym : OrderedRing.mul (OrderedRing.rsub p q) (OrderedRing.rsub p q) =
        OrderedRing.mul (OrderedRing.rsub q p) (OrderedRing.rsub q p) := by
      rw [← OrderedRing.neg_sub q p, OrderedRing.neg_mul_neg]
    rwa [hsym] at hsq

/-- For all `c1, c2`, `minCellDist1D² ≤ (q - p)²`. -/
theorem minCellDist1D_sq_le {origin bs p q : R} {c1 c2 : Nat}
    (hbs : OrderedRing.rlt OrderedRing.zero bs)
    (hp : InBin1D origin bs p c1) (hq : InBin1D origin bs q c2) :
    OrderedRing.le
      (OrderedRing.mul (minCellDist1D bs ((c2 : Int) - c1)) (minCellDist1D bs ((c2 : Int) - c1)))
      (OrderedRing.mul (OrderedRing.rsub q p) (OrderedRing.rsub q p)) := by
  by_cases hge : 2 ≤ ((c2 : Int) - c1).natAbs
  · exact (minCellDist1D_sq_lt_of_ge_two hbs hp hq hge).1
  · have hzero : ((c2 : Int) - c1).natAbs - 1 = 0 := by omega
    unfold minCellDist1D
    rw [hzero]
    change OrderedRing.le (OrderedRing.mul (OrderedRing.mul OrderedRing.zero bs)
        (OrderedRing.mul OrderedRing.zero bs)) _
    rw [OrderedRing.zero_mul, OrderedRing.zero_mul]
    exact OrderedRing.sq_nonneg _

/-- 1D stencil box bound: if `(q - p)² ≤ rCut²` and `rCut ≤ s * bs` with `0 < rCut, 0 < bs`,
    then `|c2 - c1| ≤ s`. -/
theorem bin_offset_le_stencil_range {origin bs p q rCut : R} {c1 c2 s : Nat}
    (hbs : OrderedRing.rlt OrderedRing.zero bs)
    (hrCut : OrderedRing.rlt OrderedRing.zero rCut)
    (hs : OrderedRing.le rCut (OrderedRing.mul (OrderedRing.ofNat s) bs))
    (hp : InBin1D origin bs p c1) (hq : InBin1D origin bs q c2)
    (hdist : OrderedRing.le (OrderedRing.mul (OrderedRing.rsub q p) (OrderedRing.rsub q p))
      (OrderedRing.mul rCut rCut)) :
    ((c2 : Int) - c1).natAbs ≤ s := by
  have hs_pos : 1 ≤ s := by
    cases s with
    | zero =>
      exfalso
      change OrderedRing.le rCut (OrderedRing.mul OrderedRing.zero bs) at hs
      rw [OrderedRing.zero_mul] at hs
      exact OrderedRing.not_le_of_lt hrCut hs
    | succ k => omega
  by_cases hge : 2 ≤ ((c2 : Int) - c1).natAbs
  · have hsq_lt := minCellDist1D_sq_lt_of_ge_two hbs hp hq hge
    have hlt_cut_sq := OrderedRing.lt_of_lt_of_le hsq_lt hdist
    have hlt_s_sq : OrderedRing.rlt
        (OrderedRing.mul (minCellDist1D bs ((c2 : Int) - c1)) (minCellDist1D bs ((c2 : Int) - c1)))
        (OrderedRing.mul (OrderedRing.mul (OrderedRing.ofNat s) bs)
          (OrderedRing.mul (OrderedRing.ofNat s) bs)) :=
      OrderedRing.lt_of_lt_of_le hlt_cut_sq (OrderedRing.sq_le_sq_of_nonneg_le hrCut.1 hs)
    -- If `natAbs - 1 ≥ s`, then `minCellDist1D ≥ s * bs`, contradicting `hlt_s_sq`.
    have hlt_sub : ((c2 : Int) - c1).natAbs - 1 < s := by
      cases Nat.lt_or_ge (((c2 : Int) - c1).natAbs - 1) s with
      | inl h => exact h
      | inr hge_s =>
        exfalso
        have hle_d : OrderedRing.le (OrderedRing.mul (OrderedRing.ofNat s) bs)
            (minCellDist1D bs ((c2 : Int) - c1)) :=
          OrderedRing.mul_le_mul_of_nonneg_right (OrderedRing.ofNat_le_ofNat hge_s) hbs.1
        have hle_sq := OrderedRing.sq_le_sq_of_nonneg_le
          (OrderedRing.mul_nonneg (OrderedRing.ofNat_nonneg s) hbs.1) hle_d
        exact OrderedRing.not_le_of_lt hlt_s_sq hle_sq
    omega
  · omega

/-- Exact spherical bin-stencil membership predicate from `grid.rs` lines 94-100. -/
def InStencil (g : BinGrid R) (dx dy dz : Int) : Prop :=
  -(g.sx : Int) ≤ dx ∧ dx ≤ (g.sx : Int) ∧
  -(g.sy : Int) ≤ dy ∧ dy ≤ (g.sy : Int) ∧
  -(g.sz : Int) ≤ dz ∧ dz ≤ (g.sz : Int) ∧
  OrderedRing.rlt
    (OrderedRing.add
      (OrderedRing.add
        (OrderedRing.mul (minCellDist1D g.binSize.x dx) (minCellDist1D g.binSize.x dx))
        (OrderedRing.mul (minCellDist1D g.binSize.y dy) (minCellDist1D g.binSize.y dy)))
      (OrderedRing.mul (minCellDist1D g.binSize.z dz) (minCellDist1D g.binSize.z dz)))
    (OrderedRing.mul g.rCut g.rCut)

/-- Stencil membership is symmetric under negation `(dx, dy, dz) ↦ (-dx, -dy, -dz)`. -/
theorem inStencil_neg {g : BinGrid R} {dx dy dz : Int}
    (h : InStencil g dx dy dz) : InStencil g (-dx) (-dy) (-dz) := by
  rcases h with ⟨hx1, hx2, hy1, hy2, hz1, hz2, hsph⟩
  refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, ?_⟩
  have habs : ∀ d : Int, (-d).natAbs = d.natAbs := fun d => by omega
  unfold minCellDist1D at hsph ⊢
  rw [habs dx, habs dy, habs dz]
  exact hsph

/-- **Theorem 2 (Bin-Stencil Completeness).**
    For any two points `p, q` binned in `(cx1, cy1, cz1)` and `(cx2, cy2, cz2)` of grid `g`,
    if their squared Euclidean distance satisfies `distSq p q ≤ g.rCut²`, then their
    3D cell offset `(cx2 - cx1, cy2 - cy1, cz2 - cz1)` lies inside `InStencil g`
    (both within the box bounds `[-s, s]³` and passing the spherical min-distance filter
    `min_dx² + min_dy² + min_dz² < r_cut²`). -/
theorem bin_stencil_complete (g : BinGrid R)
    {p q : Vec3 R} {cx1 cy1 cz1 cx2 cy2 cz2 : Nat}
    (hp : InBin g p cx1 cy1 cz1)
    (hq : InBin g q cx2 cy2 cz2)
    (hdist : OrderedRing.le (Vec3.distSq p q) (OrderedRing.mul g.rCut g.rCut)) :
    InStencil g ((cx2 : Int) - cx1) ((cy2 : Int) - cy1) ((cz2 : Int) - cz1) := by
  rcases hp with ⟨_, _, _, hpx, hpy, hpz⟩
  rcases hq with ⟨_, _, _, hqx, hqy, hqz⟩
  -- Individual axis squared differences are ≤ distSq p q ≤ rCut²
  have hsqx_nn := OrderedRing.sq_nonneg (OrderedRing.rsub q.x p.x)
  have hsqy_nn := OrderedRing.sq_nonneg (OrderedRing.rsub q.y p.y)
  have hsqz_nn := OrderedRing.sq_nonneg (OrderedRing.rsub q.z p.z)
  have hle_x : OrderedRing.le
      (OrderedRing.mul (OrderedRing.rsub q.x p.x) (OrderedRing.rsub q.x p.x))
      (OrderedRing.mul g.rCut g.rCut) := by
    have h1 : OrderedRing.le
        (OrderedRing.mul (OrderedRing.rsub q.x p.x) (OrderedRing.rsub q.x p.x))
        (Vec3.distSq p q) := by
      unfold Vec3.distSq
      have hxy := OrderedRing.add_le_add_left hsqy_nn
        (OrderedRing.mul (OrderedRing.rsub q.x p.x) (OrderedRing.rsub q.x p.x))
      rw [OrderedRing.add_zero] at hxy
      have hxyz := OrderedRing.add_le_add hxy hsqz_nn
      rwa [OrderedRing.add_zero] at hxyz
    exact OrderedRing.le_trans h1 hdist
  have hle_y : OrderedRing.le
      (OrderedRing.mul (OrderedRing.rsub q.y p.y) (OrderedRing.rsub q.y p.y))
      (OrderedRing.mul g.rCut g.rCut) := by
    have h1 : OrderedRing.le
        (OrderedRing.mul (OrderedRing.rsub q.y p.y) (OrderedRing.rsub q.y p.y))
        (Vec3.distSq p q) := by
      unfold Vec3.distSq
      have hxy := OrderedRing.add_le_add_right hsqx_nn
        (OrderedRing.mul (OrderedRing.rsub q.y p.y) (OrderedRing.rsub q.y p.y))
      rw [OrderedRing.zero_add] at hxy
      have hxyz := OrderedRing.add_le_add hxy hsqz_nn
      rwa [OrderedRing.add_zero] at hxyz
    exact OrderedRing.le_trans h1 hdist
  have hle_z : OrderedRing.le
      (OrderedRing.mul (OrderedRing.rsub q.z p.z) (OrderedRing.rsub q.z p.z))
      (OrderedRing.mul g.rCut g.rCut) := by
    have h1 : OrderedRing.le
        (OrderedRing.mul (OrderedRing.rsub q.z p.z) (OrderedRing.rsub q.z p.z))
        (Vec3.distSq p q) := by
      unfold Vec3.distSq
      have hxy := OrderedRing.add_le_add hsqx_nn hsqy_nn
      rw [OrderedRing.zero_add] at hxy
      have hxyz := OrderedRing.add_le_add_right hxy
        (OrderedRing.mul (OrderedRing.rsub q.z p.z) (OrderedRing.rsub q.z p.z))
      rwa [OrderedRing.zero_add] at hxyz
    exact OrderedRing.le_trans h1 hdist
  -- Box bounds along each axis
  have hbx := bin_offset_le_stencil_range g.bsx_pos g.rCut_pos g.sx_covers hpx hqx hle_x
  have hby := bin_offset_le_stencil_range g.bsy_pos g.rCut_pos g.sy_covers hpy hqy hle_y
  have hbz := bin_offset_le_stencil_range g.bsz_pos g.rCut_pos g.sz_covers hpz hqz hle_z
  -- Spherical bound: min_dx² + min_dy² + min_dz² < rCut²
  have hmx_le := minCellDist1D_sq_le g.bsx_pos hpx hqx
  have hmy_le := minCellDist1D_sq_le g.bsy_pos hpy hqy
  have hmz_le := minCellDist1D_sq_le g.bsz_pos hpz hqz
  have hsph : OrderedRing.rlt
      (OrderedRing.add
        (OrderedRing.add
          (OrderedRing.mul (minCellDist1D g.binSize.x ((cx2 : Int) - cx1))
            (minCellDist1D g.binSize.x ((cx2 : Int) - cx1)))
          (OrderedRing.mul (minCellDist1D g.binSize.y ((cy2 : Int) - cy1))
            (minCellDist1D g.binSize.y ((cy2 : Int) - cy1))))
        (OrderedRing.mul (minCellDist1D g.binSize.z ((cz2 : Int) - cz1))
          (minCellDist1D g.binSize.z ((cz2 : Int) - cz1))))
      (OrderedRing.mul g.rCut g.rCut) := by
    by_cases hx2 : 2 ≤ ((cx2 : Int) - cx1).natAbs
    · have hlt := minCellDist1D_sq_lt_of_ge_two g.bsx_pos hpx hqx hx2
      have h1 := OrderedRing.add_lt_add_of_lt_of_le hlt hmy_le
      have h2 := OrderedRing.add_lt_add_of_lt_of_le h1 hmz_le
      exact OrderedRing.lt_of_lt_of_le h2 hdist
    · by_cases hy2 : 2 ≤ ((cy2 : Int) - cy1).natAbs
      · have hlt := minCellDist1D_sq_lt_of_ge_two g.bsy_pos hpy hqy hy2
        have h1 := OrderedRing.add_lt_add_of_le_of_lt hmx_le hlt
        have h2 := OrderedRing.add_lt_add_of_lt_of_le h1 hmz_le
        exact OrderedRing.lt_of_lt_of_le h2 hdist
      · by_cases hz2 : 2 ≤ ((cz2 : Int) - cz1).natAbs
        · have hlt := minCellDist1D_sq_lt_of_ge_two g.bsz_pos hpz hqz hz2
          have h1 := OrderedRing.add_le_add hmx_le hmy_le
          have h2 := OrderedRing.add_lt_add_of_le_of_lt h1 hlt
          exact OrderedRing.lt_of_lt_of_le h2 hdist
        · -- All three axes have |d| ≤ 1, so minCellDist1D = 0 on all axes and 0 < rCut²
          have hzx : ((cx2 : Int) - cx1).natAbs - 1 = 0 := by omega
          have hzy : ((cy2 : Int) - cy1).natAbs - 1 = 0 := by omega
          have hzz : ((cz2 : Int) - cz1).natAbs - 1 = 0 := by omega
          unfold minCellDist1D
          rw [hzx, hzy, hzz]
          change OrderedRing.rlt
            (OrderedRing.add
              (OrderedRing.add
                (OrderedRing.mul (OrderedRing.mul OrderedRing.zero g.binSize.x)
                  (OrderedRing.mul OrderedRing.zero g.binSize.x))
                (OrderedRing.mul (OrderedRing.mul OrderedRing.zero g.binSize.y)
                  (OrderedRing.mul OrderedRing.zero g.binSize.y)))
              (OrderedRing.mul (OrderedRing.mul OrderedRing.zero g.binSize.z)
                (OrderedRing.mul OrderedRing.zero g.binSize.z)))
            (OrderedRing.mul g.rCut g.rCut)
          rw [OrderedRing.zero_mul, OrderedRing.zero_mul, OrderedRing.zero_mul,
              OrderedRing.zero_mul, OrderedRing.zero_mul, OrderedRing.zero_mul,
              OrderedRing.zero_add, OrderedRing.zero_add]
          exact OrderedDomain.sq_pos g.rCut_pos
  exact ⟨by omega, by omega, by omega, by omega, by omega, by omega, hsph⟩

/-- Corollary: any pair within `rCut` either shares the exact same bin (`cellIndex p = cellIndex q`,
    offset `0`), or has a strictly positive 1D forward stencil offset in one orientation. -/
theorem bin_stencil_same_or_forward (g : BinGrid R)
    {p q : Vec3 R} {cx1 cy1 cz1 cx2 cy2 cz2 : Nat}
    (hp : InBin g p cx1 cy1 cz1)
    (hq : InBin g q cx2 cy2 cz2)
    (hdist : OrderedRing.le (Vec3.distSq p q) (OrderedRing.mul g.rCut g.rCut)) :
    (cellIndex g.ny g.nz cx1 cy1 cz1 = cellIndex g.ny g.nz cx2 cy2 cz2) ∨
    (cellIndex g.ny g.nz cx1 cy1 cz1 < cellIndex g.ny g.nz cx2 cy2 cz2 ∧
      InStencil g ((cx2 : Int) - cx1) ((cy2 : Int) - cy1) ((cz2 : Int) - cz1) ∧
      0 < stencilOffset g.ny g.nz ((cx2 : Int) - cx1) ((cy2 : Int) - cy1) ((cz2 : Int) - cz1)) ∨
    (cellIndex g.ny g.nz cx2 cy2 cz2 < cellIndex g.ny g.nz cx1 cy1 cz1 ∧
      InStencil g ((cx1 : Int) - cx2) ((cy1 : Int) - cy2) ((cz1 : Int) - cz2) ∧
      0 < stencilOffset g.ny g.nz ((cx1 : Int) - cx2) ((cy1 : Int) - cy2) ((cz1 : Int) - cz2)) := by
  have hst := bin_stencil_complete g hp hq hdist
  have hadd1 := cellIndex_add_stencilOffset g.ny g.nz cx1 cy1 cz1 cx2 cy2 cz2
  have hadd2 := cellIndex_add_stencilOffset g.ny g.nz cx2 cy2 cz2 cx1 cy1 cz1
  cases Nat.lt_trichotomy (cellIndex g.ny g.nz cx1 cy1 cz1) (cellIndex g.ny g.nz cx2 cy2 cz2) with
  | inl hlt =>
    exact Or.inr (Or.inl ⟨hlt, hst, by omega⟩)
  | inr h =>
    cases h with
    | inl heq => exact Or.inl heq
    | inr hgt =>
      have hst_rev : InStencil g ((cx1 : Int) - cx2) ((cy1 : Int) - cy2) ((cz1 : Int) - cz2) := by
        have hneg := inStencil_neg hst
        have h1 : -((cx2 : Int) - cx1) = (cx1 : Int) - cx2 := by omega
        have h2 : -((cy2 : Int) - cy1) = (cy1 : Int) - cy2 := by omega
        have h3 : -((cz2 : Int) - cz1) = (cz1 : Int) - cz2 := by omega
        rwa [h1, h2, h3] at hneg
      exact Or.inr (Or.inr ⟨hgt, hst_rev, by omega⟩)

end BinStencil

/-! ## Section 4: Half-List Exact-Once Coverage (`pair_list.rs`, `newton = true`)

  The model is the scan of a local atom over all atoms sorted after it. `bin_neighbor_list` also
  scans the ghosts of lower cells, then keeps a ghost only if `lists_pair` holds, which depends on
  the two tags (or, for an atom's own image, on the two positions). Neither step touches local
  atoms, so the local-local theorems describe the Rust list. The local-ghost theorems describe the
  scan alone. Not proved here: that `lists_pair` answers oppositely on the two ranks of a pair, and
  that both ranks hold it. `neighbor/ownership_tests.rs` and `rank_differential` test those. -/

section HalfList

/-- Counting-sort bin layout produced by Steps 1–2 of `pair_list.rs:bin_neighbor_list`. -/
structure BinSortData where
  nlocal : Nat
  total : Nat
  totalCells : Nat
  nlocal_le_total : nlocal ≤ total
  atomCell : Nat → Nat
  binStart : Nat → Nat
  sortedAtoms : Nat → Nat
  atomSortedIdx : Nat → Nat
  atomCell_lt : ∀ a, a < total → atomCell a < totalCells
  binStart_zero : binStart 0 = 0
  binStart_end : binStart totalCells = total
  binStart_mono : ∀ c1 c2, c1 ≤ c2 → c2 ≤ totalCells → binStart c1 ≤ binStart c2
  sortedAtoms_lt : ∀ m, m < total → sortedAtoms m < total
  atomSortedIdx_lt : ∀ a, a < total → atomSortedIdx a < total
  sortedAtoms_atomSortedIdx : ∀ a, a < total → sortedAtoms (atomSortedIdx a) = a
  atomSortedIdx_sortedAtoms : ∀ m, m < total → atomSortedIdx (sortedAtoms m) = m
  /-- Every atom `a < total` lies in its cell's slice `[binStart (atomCell a), binStart (atomCell a + 1))`. -/
  in_cell_range : ∀ a, a < total →
    binStart (atomCell a) ≤ atomSortedIdx a ∧ atomSortedIdx a < binStart (atomCell a + 1)
  /-- Stable counting sort over `0..total` preserves atom index order within each cell
      (`pair_list.rs` L351-357, L444-445). -/
  same_cell_order : ∀ a b, a < total → b < total →
    atomCell a = atomCell b → (atomSortedIdx a < atomSortedIdx b ↔ a < b)

namespace BinSortData

theorem atomCell_of_mem_range (d : BinSortData) {c m : Nat}
    (hc : c < d.totalCells)
    (hlo : d.binStart c ≤ m) (hhi : m < d.binStart (c + 1)) :
    d.atomCell (d.sortedAtoms m) = c := by
  have hm_lt : m < d.total :=
    Nat.lt_of_lt_of_le hhi (d.binStart_end ▸ d.binStart_mono (c + 1) d.totalCells hc (Nat.le_refl _))
  let a := d.sortedAtoms m
  have ha_lt : a < d.total := d.sortedAtoms_lt m hm_lt
  have hidx : d.atomSortedIdx a = m := d.atomSortedIdx_sortedAtoms m hm_lt
  have hrange := d.in_cell_range a ha_lt
  rw [hidx] at hrange
  cases Nat.lt_trichotomy (d.atomCell a) c with
  | inl hlt =>
    have hmono := d.binStart_mono (d.atomCell a + 1) c hlt (Nat.le_of_lt hc)
    omega
  | inr h =>
    cases h with
    | inl heq => exact heq
    | inr hgt =>
      have hmono := d.binStart_mono (c + 1) (d.atomCell a) hgt
        (Nat.le_of_lt (d.atomCell_lt a ha_lt))
      omega

/-- Strictly larger cell index implies strictly larger sorted index. -/
theorem atomSortedIdx_lt_of_cell_lt (d : BinSortData) {a b : Nat}
    (ha : a < d.total) (hb : b < d.total) (hcell : d.atomCell a < d.atomCell b) :
    d.atomSortedIdx a < d.atomSortedIdx b := by
  have hra := d.in_cell_range a ha
  have hrb := d.in_cell_range b hb
  have hmono := d.binStart_mono (d.atomCell a + 1) (d.atomCell b) hcell
    (Nat.le_of_lt (d.atomCell_lt b hb))
  omega

/-- Injectivity of `atomSortedIdx` on `0..total`. -/
theorem atomSortedIdx_inj (d : BinSortData) {a b : Nat}
    (ha : a < d.total) (hb : b < d.total)
    (heq : d.atomSortedIdx a = d.atomSortedIdx b) : a = b := by
  have h := congrArg d.sortedAtoms heq
  rwa [d.sortedAtoms_atomSortedIdx a ha, d.sortedAtoms_atomSortedIdx b hb] at h

/-- Injectivity of `sortedAtoms` on `0..total`. -/
theorem sortedAtoms_inj (d : BinSortData) {m1 m2 : Nat}
    (h1 : m1 < d.total) (h2 : m2 < d.total)
    (heq : d.sortedAtoms m1 = d.sortedAtoms m2) : m1 = m2 := by
  have h := congrArg d.atomSortedIdx heq
  rwa [d.atomSortedIdx_sortedAtoms m1 h1, d.atomSortedIdx_sortedAtoms m2 h2] at h

end BinSortData

/-- Helper: list of natural numbers `[start, start + 1, ..., stop - 1]`. -/
def natRange (start stop : Nat) : List Nat :=
  (List.range (stop - start)).map (start + ·)

theorem mem_natRange {start stop x : Nat} :
    x ∈ natRange start stop ↔ start ≤ x ∧ x < stop := by
  unfold natRange
  simp only [List.mem_map, List.mem_range]
  constructor
  · rintro ⟨k, hk, rfl⟩
    omega
  · rintro ⟨hlo, hhi⟩
    exact ⟨x - start, by omega, by omega⟩

theorem nodup_map_on {f : α → β} {l : List α}
    (hinj : ∀ a ∈ l, ∀ b ∈ l, f a = f b → a = b) (h : l.Nodup) : (l.map f).Nodup := by
  induction l with
  | nil => exact List.nodup_nil
  | cons a tl ih =>
    rw [List.nodup_cons] at h
    rw [List.map_cons, List.nodup_cons]
    refine ⟨?_, ih (fun x hx y hy hxy => hinj x (List.mem_cons_of_mem _ hx) y (List.mem_cons_of_mem _ hy) hxy) h.2⟩
    intro hmem
    rw [List.mem_map] at hmem
    rcases hmem with ⟨b, hb, hfb⟩
    have hab : a = b := hinj a (List.mem_cons_self ..) b (List.mem_cons_of_mem _ hb) hfb.symm
    exact h.1 (hab ▸ hb)

theorem nodup_map {f : α → β} {l : List α} (hinj : ∀ a b, f a = f b → a = b) (h : l.Nodup) :
    (l.map f).Nodup :=
  nodup_map_on (fun a _ b _ hab => hinj a b hab) h

theorem nodup_filter {p : α → Bool} {l : List α} (h : l.Nodup) : (l.filter p).Nodup := by
  induction l with
  | nil => exact List.nodup_nil
  | cons a tl ih =>
    rw [List.nodup_cons] at h
    simp only [List.filter_cons]
    cases p a
    · simp only [Bool.false_eq_true, ↓reduceIte]
      exact ih h.2
    · simp only [↓reduceIte, List.nodup_cons]
      exact ⟨fun hmem => h.1 (List.mem_filter.mp hmem).1, ih h.2⟩

theorem nodup_flatMap {f : α → List β} {l : List α}
    (h1 : ∀ a ∈ l, (f a).Nodup)
    (h2 : l.Pairwise fun a b => ∀ x, x ∈ f a → x ∉ f b) :
    (l.flatMap f).Nodup := by
  induction l with
  | nil => exact List.nodup_nil
  | cons a tl ih =>
    rw [List.flatMap_cons, List.nodup_append]
    rw [List.pairwise_cons] at h2
    refine ⟨h1 a (List.mem_cons_self ..),
      ih (fun b hb => h1 b (List.mem_cons_of_mem _ hb)) h2.2, ?_⟩
    intro x hx y hy hxy
    subst hxy
    rw [List.mem_flatMap] at hy
    rcases hy with ⟨b, hb, hxb⟩
    exact h2.1 b hb x hx hxb

theorem getD_eq_getElem {l : List α} {i : Nat} (d : α) (hi : i < l.length) :
    l.getD i d = l[i]'hi := by
  rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi]
  rfl

theorem flatMap_congr {l : List α} {f g : α → List β} (h : ∀ a ∈ l, f a = g a) :
    l.flatMap f = l.flatMap g := by
  induction l with
  | nil => rfl
  | cons a tl ih =>
    simp only [List.flatMap_cons]
    rw [h a (List.mem_cons_self ..), ih (fun b hb => h b (List.mem_cons_of_mem _ hb))]

theorem nodup_natRange (start stop : Nat) : (natRange start stop).Nodup := by
  unfold natRange
  exact nodup_map (fun _ _ h => Nat.add_left_cancel h) List.nodup_range

/-- Filter atoms in sorted range `[start, stop)` by `withinCutoff i j`. -/
def filterSortedRange (d : BinSortData) (withinCutoff : Nat → Nat → Bool)
    (i start stop : Nat) : List Nat :=
  ((natRange start stop).map d.sortedAtoms).filter (withinCutoff i)

/-- Forward scan of local atom `i` under `newton = true` (`HalfStencil::for_each_range`), before
    ghosts are filtered:
    self-cell `m ∈ [atomSortedIdx i + 1, binStart (atomCell i + 1))`
    followed by each forward stencil cell `c = atomCell i + offset` (`offset ∈ stencilForward`). -/
def halfListRow (d : BinSortData) (stencilForward : List Nat)
    (withinCutoff : Nat → Nat → Bool) (i : Nat) : List Nat :=
  let myCell := d.atomCell i
  let selfNeighbors :=
    filterSortedRange d withinCutoff i (d.atomSortedIdx i + 1) (d.binStart (myCell + 1))
  let fwdNeighbors :=
    stencilForward.flatMap fun offset =>
      let c := myCell + offset
      if c < d.totalCells then
        filterSortedRange d withinCutoff i (d.binStart c) (d.binStart (c + 1))
      else
        []
  selfNeighbors ++ fwdNeighbors

/-- All half-list neighbor rows for `i = 0 .. nlocal - 1`. -/
def halfListRows (d : BinSortData) (stencilForward : List Nat)
    (withinCutoff : Nat → Nat → Bool) : List (List Nat) :=
  (List.range d.nlocal).map (halfListRow d stencilForward withinCutoff)

/-- Exact flat sequence of `(i, j)` pairs emitted by `halfListRows`. -/
def flatPairs (rows : List (List Nat)) : List (Nat × Nat) :=
  (List.range rows.length).flatMap fun i =>
    (rows.getD i []).map fun j => (i, j)

/-- Exact flat sequence of `(i, j)` pairs emitted by the half-list builder. -/
def halfListPairs (d : BinSortData) (stencilForward : List Nat)
    (withinCutoff : Nat → Nat → Bool) : List (Nat × Nat) :=
  (List.range d.nlocal).flatMap fun i =>
    (halfListRow d stencilForward withinCutoff i).map fun j => (i, j)

theorem mem_filterSortedRange {d : BinSortData} {withinCutoff : Nat → Nat → Bool}
    {i start stop j : Nat} (hstop : stop ≤ d.total) :
    j ∈ filterSortedRange d withinCutoff i start stop ↔
      j < d.total ∧ start ≤ d.atomSortedIdx j ∧ d.atomSortedIdx j < stop ∧
      withinCutoff i j = true := by
  unfold filterSortedRange
  simp only [List.mem_filter, List.mem_map, mem_natRange]
  constructor
  · rintro ⟨⟨m, ⟨hlo, hhi⟩, rfl⟩, hcut⟩
    have hm : m < d.total := Nat.lt_of_lt_of_le hhi hstop
    exact ⟨d.sortedAtoms_lt m hm,
      by rwa [d.atomSortedIdx_sortedAtoms m hm],
      by rwa [d.atomSortedIdx_sortedAtoms m hm], hcut⟩
  · rintro ⟨hj, hlo, hhi, hcut⟩
    exact ⟨⟨d.atomSortedIdx j, ⟨hlo, hhi⟩, d.sortedAtoms_atomSortedIdx j hj⟩, hcut⟩

theorem nodup_filterSortedRange {d : BinSortData} {withinCutoff : Nat → Nat → Bool}
    {i start stop : Nat} (hstop : stop ≤ d.total) :
    (filterSortedRange d withinCutoff i start stop).Nodup := by
  unfold filterSortedRange
  apply nodup_filter
  refine nodup_map_on ?_ (nodup_natRange start stop)
  intro m1 hm1 m2 hm2 heq
  rw [mem_natRange] at hm1 hm2
  exact d.sortedAtoms_inj (Nat.lt_of_lt_of_le hm1.2 hstop) (Nat.lt_of_lt_of_le hm2.2 hstop) heq

/-- Characterization of membership in `halfListRow` for `i < nlocal` when every
    `offset ∈ stencilForward` is strictly positive (`offset > 0`). -/
theorem mem_halfListRow (d : BinSortData) (stencilForward : List Nat)
    (withinCutoff : Nat → Nat → Bool)
    (hpos : ∀ offset ∈ stencilForward, 0 < offset)
    {i j : Nat} (hi : i < d.nlocal) :
    j ∈ halfListRow d stencilForward withinCutoff i ↔
      j < d.total ∧ withinCutoff i j = true ∧
      ((d.atomCell j = d.atomCell i ∧ d.atomSortedIdx i < d.atomSortedIdx j) ∨
       (d.atomCell i < d.atomCell j ∧ (d.atomCell j - d.atomCell i) ∈ stencilForward)) := by
  have hi_tot : i < d.total := Nat.lt_of_lt_of_le hi d.nlocal_le_total
  have hcell_i : d.atomCell i < d.totalCells := d.atomCell_lt i hi_tot
  have hstop_self : d.binStart (d.atomCell i + 1) ≤ d.total :=
    d.binStart_end ▸ d.binStart_mono (d.atomCell i + 1) d.totalCells hcell_i (Nat.le_refl _)
  unfold halfListRow
  simp only [List.mem_append, List.mem_flatMap]
  constructor
  · intro h
    cases h with
    | inl hself =>
      rw [mem_filterSortedRange hstop_self] at hself
      rcases hself with ⟨hj, hlo, hhi, hcut⟩
      have hi_range := d.in_cell_range i hi_tot
      have hcell_j : d.atomCell j = d.atomCell i := by
        have := d.atomCell_of_mem_range hcell_i (by omega) hhi
        rwa [d.sortedAtoms_atomSortedIdx j hj] at this
      exact ⟨hj, hcut, Or.inl ⟨hcell_j, by omega⟩⟩
    | inr hfwd =>
      rcases hfwd with ⟨offset, hoff_mem, hj_mem⟩
      split at hj_mem
      · rename_i hc_lt
        have hstop_c : d.binStart (d.atomCell i + offset + 1) ≤ d.total :=
          d.binStart_end ▸ d.binStart_mono (d.atomCell i + offset + 1) d.totalCells hc_lt (Nat.le_refl _)
        rw [mem_filterSortedRange hstop_c] at hj_mem
        rcases hj_mem with ⟨hj, hlo, hhi, hcut⟩
        have hcell_j : d.atomCell j = d.atomCell i + offset := by
          have := d.atomCell_of_mem_range hc_lt hlo hhi
          rwa [d.sortedAtoms_atomSortedIdx j hj] at this
        have hoff_pos := hpos offset hoff_mem
        refine ⟨hj, hcut, Or.inr ⟨by omega, ?_⟩⟩
        have hsub : d.atomCell j - d.atomCell i = offset := by omega
        rwa [hsub]
      · simp at hj_mem
  · rintro ⟨hj, hcut, hcase⟩
    cases hcase with
    | inl hself =>
      left
      rw [mem_filterSortedRange hstop_self]
      have hj_range := d.in_cell_range j hj
      rw [hself.1] at hj_range
      exact ⟨hj, by omega, hj_range.2, hcut⟩
    | inr hfwd =>
      right
      refine ⟨d.atomCell j - d.atomCell i, hfwd.2, ?_⟩
      have hsum : d.atomCell i + (d.atomCell j - d.atomCell i) = d.atomCell j := by omega
      have hcell_j : d.atomCell j < d.totalCells := d.atomCell_lt j hj
      have hc_lt : d.atomCell i + (d.atomCell j - d.atomCell i) < d.totalCells := by omega
      simp [hc_lt]
      have hstop_c : d.binStart (d.atomCell i + (d.atomCell j - d.atomCell i) + 1) ≤ d.total :=
        d.binStart_end ▸ d.binStart_mono _ d.totalCells hc_lt (Nat.le_refl _)
      rw [mem_filterSortedRange hstop_c, hsum]
      have hj_range := d.in_cell_range j hj
      exact ⟨hj, hj_range.1, hj_range.2, hcut⟩

/-- No duplicate neighbor `j` is ever emitted within a single local atom `i`'s half-list row. -/
theorem nodup_halfListRow (d : BinSortData) (stencilForward : List Nat)
    (withinCutoff : Nat → Nat → Bool)
    (hpos : ∀ offset ∈ stencilForward, 0 < offset)
    (hnodup_st : stencilForward.Nodup)
    {i : Nat} (hi : i < d.nlocal) :
    (halfListRow d stencilForward withinCutoff i).Nodup := by
  have hi_tot : i < d.total := Nat.lt_of_lt_of_le hi d.nlocal_le_total
  have hcell_i : d.atomCell i < d.totalCells := d.atomCell_lt i hi_tot
  have hstop_self : d.binStart (d.atomCell i + 1) ≤ d.total :=
    d.binStart_end ▸ d.binStart_mono (d.atomCell i + 1) d.totalCells hcell_i (Nat.le_refl _)
  unfold halfListRow
  rw [List.nodup_append]
  refine ⟨nodup_filterSortedRange hstop_self, ?_, ?_⟩
  · -- flatMap over distinct positive offsets visits pairwise disjoint cells
    apply nodup_flatMap
    · intro offset _
      dsimp only
      split
      · rename_i hc_lt
        have hstop_c : d.binStart (d.atomCell i + offset + 1) ≤ d.total :=
          d.binStart_end ▸ d.binStart_mono _ d.totalCells hc_lt (Nat.le_refl _)
        exact nodup_filterSortedRange hstop_c
      · exact List.nodup_nil
    · refine List.Pairwise.imp_of_mem ?_ hnodup_st
      intro o1 o2 _ _ hne x hx1 hx2
      dsimp only at hx1 hx2
      split at hx1
      · rename_i hc1
        split at hx2
        · rename_i hc2
          have hs1 : d.binStart (d.atomCell i + o1 + 1) ≤ d.total :=
            d.binStart_end ▸ d.binStart_mono _ d.totalCells hc1 (Nat.le_refl _)
          have hs2 : d.binStart (d.atomCell i + o2 + 1) ≤ d.total :=
            d.binStart_end ▸ d.binStart_mono _ d.totalCells hc2 (Nat.le_refl _)
          rw [mem_filterSortedRange hs1] at hx1
          rw [mem_filterSortedRange hs2] at hx2
          have hc_eq1 := d.atomCell_of_mem_range hc1 hx1.2.1 hx1.2.2.1
          have hc_eq2 := d.atomCell_of_mem_range hc2 hx2.2.1 hx2.2.2.1
          rw [d.sortedAtoms_atomSortedIdx x hx1.1] at hc_eq1 hc_eq2
          omega
        · simp at hx2
      · simp at hx1
  · -- self-cell atoms have `atomCell = atomCell i`; forward-stencil atoms have `atomCell > atomCell i`
    intro x hx_self y hy_fwd hxy
    subst hxy
    rw [mem_filterSortedRange hstop_self] at hx_self
    have hi_range := d.in_cell_range i hi_tot
    have hcell_self := d.atomCell_of_mem_range hcell_i (by omega) hx_self.2.2.1
    rw [d.sortedAtoms_atomSortedIdx x hx_self.1] at hcell_self
    rw [List.mem_flatMap] at hy_fwd
    rcases hy_fwd with ⟨offset, hoff_mem, hx_fwd⟩
    dsimp only at hx_fwd
    split at hx_fwd
    · rename_i hc_lt
      have hs : d.binStart (d.atomCell i + offset + 1) ≤ d.total :=
        d.binStart_end ▸ d.binStart_mono _ d.totalCells hc_lt (Nat.le_refl _)
      rw [mem_filterSortedRange hs] at hx_fwd
      have hcell_fwd := d.atomCell_of_mem_range hc_lt hx_fwd.2.1 hx_fwd.2.2.1
      rw [d.sortedAtoms_atomSortedIdx x hx_fwd.1] at hcell_fwd
      have hoff_pos := hpos offset hoff_mem
      omega
    · simp at hx_fwd

/-- Every emitted pair `(i, j)` in `halfListPairs` has no duplicates (`Nodup`). -/
theorem halfListPairs_nodup (d : BinSortData) (stencilForward : List Nat)
    (withinCutoff : Nat → Nat → Bool)
    (hpos : ∀ offset ∈ stencilForward, 0 < offset)
    (hnodup_st : stencilForward.Nodup) :
    (halfListPairs d stencilForward withinCutoff).Nodup := by
  unfold halfListPairs
  apply nodup_flatMap
  · intro i hi
    rw [List.mem_range] at hi
    exact nodup_map (fun _ _ h => (Prod.mk.inj h).2)
      (nodup_halfListRow d stencilForward withinCutoff hpos hnodup_st hi)
  · refine List.Pairwise.imp_of_mem ?_ List.nodup_range
    intro i1 i2 _ _ hne p hp1 hp2
    rw [List.mem_map] at hp1 hp2
    rcases hp1 with ⟨j1, _, rfl⟩
    rcases hp2 with ⟨j2, _, heq⟩
    exact hne (Prod.mk.inj heq).1.symm

/-- Every emitted pair `(i, j)` satisfies `i < nlocal`, `j < total`, and strictly increasing
    sorted index `atomSortedIdx i < atomSortedIdx j` (hence `i ≠ j`). -/
theorem halfListPairs_props (d : BinSortData) (stencilForward : List Nat)
    (withinCutoff : Nat → Nat → Bool)
    (hpos : ∀ offset ∈ stencilForward, 0 < offset)
    {i j : Nat}
    (hmem : (i, j) ∈ halfListPairs d stencilForward withinCutoff) :
    i < d.nlocal ∧ j < d.total ∧ withinCutoff i j = true ∧
    d.atomSortedIdx i < d.atomSortedIdx j := by
  unfold halfListPairs at hmem
  rw [List.mem_flatMap] at hmem
  rcases hmem with ⟨i', hi', hmap⟩
  rw [List.mem_range] at hi'
  rw [List.mem_map] at hmap
  rcases hmap with ⟨j', hj', heq⟩
  cases heq
  rw [mem_halfListRow d stencilForward withinCutoff hpos hi'] at hj'
  rcases hj' with ⟨hj_tot, hcut, hcase⟩
  have hi_tot : i < d.total := Nat.lt_of_lt_of_le hi' d.nlocal_le_total
  refine ⟨hi', hj_tot, hcut, ?_⟩
  cases hcase with
  | inl hself => exact hself.2
  | inr hfwd => exact d.atomSortedIdx_lt_of_cell_lt hi_tot hj_tot hfwd.1

/-- Count of an element in a `Nodup` list is `1` if present, `0` otherwise. -/
theorem count_of_nodup [BEq α] [LawfulBEq α] {l : List α} (h : l.Nodup) (x : α) :
    l.count x = if x ∈ l then 1 else 0 := by
  induction l with
  | nil => simp
  | cons a tl ih =>
    rw [List.nodup_cons] at h
    rw [List.count_cons, ih h.2]
    by_cases hxa : a == x
    · have heq : a = x := eq_of_beq hxa
      subst heq
      have hnot : a ∉ tl := h.1
      simp [hnot]
    · have hne : a ≠ x := fun heq => hxa (beq_iff_eq.mpr heq)
      have hmem : (x ∈ a :: tl) ↔ (x ∈ tl) := by simp [Ne.symm hne]
      simp [hxa, hmem]

/-- **Theorem 3a (Half-List Local-Local At-Most-Once Coverage).**
    Under `newton = true`, for any two distinct local atoms `i, j < nlocal`, the unordered
    pair `{i, j}` appears at most once in `halfListPairs`:
    `count (i, j) + count (j, i) ≤ 1`. -/
theorem halfListPairs_local_local_at_most_once (d : BinSortData) (stencilForward : List Nat)
    (withinCutoff : Nat → Nat → Bool)
    (hpos : ∀ offset ∈ stencilForward, 0 < offset)
    (hnodup_st : stencilForward.Nodup)
    (i j : Nat) :
    (halfListPairs d stencilForward withinCutoff).count (i, j) +
    (halfListPairs d stencilForward withinCutoff).count (j, i) ≤ 1 := by
  have hnd := halfListPairs_nodup d stencilForward withinCutoff hpos hnodup_st
  rw [count_of_nodup hnd (i, j), count_of_nodup hnd (j, i)]
  by_cases h1 : (i, j) ∈ halfListPairs d stencilForward withinCutoff
  · by_cases h2 : (j, i) ∈ halfListPairs d stencilForward withinCutoff
    · exfalso
      have hp1 := halfListPairs_props d stencilForward withinCutoff hpos h1
      have hp2 := halfListPairs_props d stencilForward withinCutoff hpos h2
      omega
    · simp [h1, h2]
  · by_cases h2 : (j, i) ∈ halfListPairs d stencilForward withinCutoff
    · simp [h1, h2]
    · simp [h1, h2]

/-- **Theorem 3b (Half-List Local-Local Exact-Once Coverage).**
    When `withinCutoff` is symmetric and `stencilForward` covers all positive cell-index
    differences for pairs within cutoff (as guaranteed by Theorem 2), every unordered
    local-local pair `{i, j}` (`i < nlocal, j < nlocal, i ≠ j`) within cutoff is emitted
    **exact-once**: `count (i, j) + count (j, i) = 1`. -/
theorem halfListPairs_local_local_exact_once (d : BinSortData) (stencilForward : List Nat)
    (withinCutoff : Nat → Nat → Bool)
    (hpos : ∀ offset ∈ stencilForward, 0 < offset)
    (hnodup_st : stencilForward.Nodup)
    (hsym : ∀ a b, withinCutoff a b = withinCutoff b a)
    (hstencil_covers : ∀ a b, a < d.total → b < d.total →
      withinCutoff a b = true → d.atomCell a < d.atomCell b →
      (d.atomCell b - d.atomCell a) ∈ stencilForward)
    {i j : Nat} (hi : i < d.nlocal) (hj : j < d.nlocal) (hne : i ≠ j)
    (hcut : withinCutoff i j = true) :
    (halfListPairs d stencilForward withinCutoff).count (i, j) +
    (halfListPairs d stencilForward withinCutoff).count (j, i) = 1 := by
  have hle := halfListPairs_local_local_at_most_once d stencilForward withinCutoff hpos hnodup_st i j
  have hnd := halfListPairs_nodup d stencilForward withinCutoff hpos hnodup_st
  have hi_tot : i < d.total := Nat.lt_of_lt_of_le hi d.nlocal_le_total
  have hj_tot : j < d.total := Nat.lt_of_lt_of_le hj d.nlocal_le_total
  have hidx_ne : d.atomSortedIdx i ≠ d.atomSortedIdx j :=
    fun heq => hne (d.atomSortedIdx_inj hi_tot hj_tot heq)
  have hmem_one :
      (i, j) ∈ halfListPairs d stencilForward withinCutoff ∨
      (j, i) ∈ halfListPairs d stencilForward withinCutoff := by
    cases Nat.lt_trichotomy (d.atomCell i) (d.atomCell j) with
    | inl hlt =>
      left
      unfold halfListPairs
      rw [List.mem_flatMap]
      refine ⟨i, List.mem_range.mpr hi, List.mem_map.mpr ⟨j, ?_, rfl⟩⟩
      rw [mem_halfListRow d stencilForward withinCutoff hpos hi]
      exact ⟨hj_tot, hcut, Or.inr ⟨hlt, hstencil_covers i j hi_tot hj_tot hcut hlt⟩⟩
    | inr h =>
      cases h with
      | inl heq =>
        cases Nat.lt_or_gt_of_ne hidx_ne with
        | inl hlt =>
          left
          unfold halfListPairs
          rw [List.mem_flatMap]
          refine ⟨i, List.mem_range.mpr hi, List.mem_map.mpr ⟨j, ?_, rfl⟩⟩
          rw [mem_halfListRow d stencilForward withinCutoff hpos hi]
          exact ⟨hj_tot, hcut, Or.inl ⟨heq.symm, hlt⟩⟩
        | inr hgt =>
          right
          unfold halfListPairs
          rw [List.mem_flatMap]
          refine ⟨j, List.mem_range.mpr hj, List.mem_map.mpr ⟨i, ?_, rfl⟩⟩
          rw [mem_halfListRow d stencilForward withinCutoff hpos hj]
          have hcut' : withinCutoff j i = true := by rw [hsym]; exact hcut
          exact ⟨hi_tot, hcut', Or.inl ⟨heq, hgt⟩⟩
      | inr hgt =>
        right
        unfold halfListPairs
        rw [List.mem_flatMap]
        refine ⟨j, List.mem_range.mpr hj, List.mem_map.mpr ⟨i, ?_, rfl⟩⟩
        rw [mem_halfListRow d stencilForward withinCutoff hpos hj]
        have hcut' : withinCutoff j i = true := by rw [hsym]; exact hcut
        exact ⟨hi_tot, hcut', Or.inr ⟨hgt, hstencil_covers j i hj_tot hi_tot hcut' hgt⟩⟩
  rw [count_of_nodup hnd (i, j), count_of_nodup hnd (j, i)] at hle ⊢
  cases hmem_one with
  | inl h1 =>
    by_cases h2 : (j, i) ∈ halfListPairs d stencilForward withinCutoff
    · simp [h1, h2] at hle
    · simp [h1, h2]
  | inr h2 =>
    by_cases h1 : (i, j) ∈ halfListPairs d stencilForward withinCutoff
    · simp [h1, h2] at hle
    · simp [h1, h2]

/-- **Theorem 3c (Forward-Scan Local-Ghost Non-Duplication & Coverage).**
    Within one rank's forward scan, for every local-ghost pair `(i < nlocal, nlocal ≤ j < total)` with `cell(j) ≥ cell(i)`:
    1. The reverse pair `(j, i)` is NEVER emitted (`count (j, i) = 0`),
    2. The pair `(i, j)` is NEVER duplicated (`count (i, j) ≤ 1`), and
    3. If `withinCutoff i j = true` (with forward stencil coverage), `(i, j)` is emitted
       **exact-once** (`count (i, j) = 1`). -/
theorem halfListPairs_local_ghost_no_dup (d : BinSortData) (stencilForward : List Nat)
    (withinCutoff : Nat → Nat → Bool)
    (hpos : ∀ offset ∈ stencilForward, 0 < offset)
    (hnodup_st : stencilForward.Nodup)
    {i j : Nat} (hj_ghost : d.nlocal ≤ j) :
    (halfListPairs d stencilForward withinCutoff).count (i, j) ≤ 1 ∧
    (halfListPairs d stencilForward withinCutoff).count (j, i) = 0 := by
  have hnd := halfListPairs_nodup d stencilForward withinCutoff hpos hnodup_st
  rw [count_of_nodup hnd (i, j), count_of_nodup hnd (j, i)]
  have hnot_rev : (j, i) ∉ halfListPairs d stencilForward withinCutoff := by
    intro hmem
    have hp := halfListPairs_props d stencilForward withinCutoff hpos hmem
    omega
  constructor
  · split <;> omega
  · simp [hnot_rev]

theorem halfListPairs_local_ghost_exact_once (d : BinSortData) (stencilForward : List Nat)
    (withinCutoff : Nat → Nat → Bool)
    (hpos : ∀ offset ∈ stencilForward, 0 < offset)
    (hnodup_st : stencilForward.Nodup)
    (hstencil_covers : ∀ a b, a < d.total → b < d.total →
      withinCutoff a b = true → d.atomCell a < d.atomCell b →
      (d.atomCell b - d.atomCell a) ∈ stencilForward)
    {i j : Nat} (hi : i < d.nlocal) (hj_ghost : d.nlocal ≤ j) (hj_tot : j < d.total)
    (hcell_ge : d.atomCell i ≤ d.atomCell j)
    (hcut : withinCutoff i j = true) :
    (halfListPairs d stencilForward withinCutoff).count (i, j) = 1 ∧
    (halfListPairs d stencilForward withinCutoff).count (j, i) = 0 := by
  have hnd := halfListPairs_nodup d stencilForward withinCutoff hpos hnodup_st
  have hi_tot : i < d.total := Nat.lt_of_lt_of_le hi d.nlocal_le_total
  have hmem : (i, j) ∈ halfListPairs d stencilForward withinCutoff := by
    unfold halfListPairs
    rw [List.mem_flatMap]
    refine ⟨i, List.mem_range.mpr hi, List.mem_map.mpr ⟨j, ?_, rfl⟩⟩
    rw [mem_halfListRow d stencilForward withinCutoff hpos hi]
    refine ⟨hj_tot, hcut, ?_⟩
    cases Nat.eq_or_lt_of_le hcell_ge with
    | inl heq =>
      left
      refine ⟨heq.symm, ?_⟩
      rw [d.same_cell_order i j hi_tot hj_tot heq]
      omega
    | inr hlt =>
      right
      exact ⟨hlt, hstencil_covers i j hi_tot hj_tot hcut hlt⟩
  have hno := halfListPairs_local_ghost_no_dup d stencilForward withinCutoff hpos hnodup_st (i := i) hj_ghost
  rw [count_of_nodup hnd (i, j)]
  exact ⟨by simp [hmem], hno.2⟩

end HalfList

/-! ## Section 5: CSR Round-Trip Soundness (`csr.rs`, `pair_list.rs`) -/

section CSRSoundness

/-- Compressed Sparse Row (CSR) neighbor list representation (`pair_list.rs`, `csr.rs`). -/
structure CSR where
  nlocal : Nat
  offsets : List Nat
  indices : List Nat

/-- Compute CSR prefix-sum offsets starting from accumulator `acc`. -/
def buildOffsetsAux (acc : Nat) : List (List Nat) → List Nat
  | [] => [acc]
  | row :: rest => acc :: buildOffsetsAux (acc + row.length) rest

/-- Build a CSR neighbor list from per-atom neighbor rows `rows` (`pair_list.rs` L455, 535, 614). -/
def buildCSR (rows : List (List Nat)) : CSR where
  nlocal := rows.length
  offsets := buildOffsetsAux 0 rows
  indices := rows.flatten

theorem buildOffsetsAux_length (acc : Nat) (rows : List (List Nat)) :
    (buildOffsetsAux acc rows).length = rows.length + 1 := by
  induction rows generalizing acc with
  | nil => rfl
  | cons r rest ih =>
    simp [buildOffsetsAux, ih]

theorem buildOffsetsAux_getD_zero (acc : Nat) (rows : List (List Nat)) :
    (buildOffsetsAux acc rows).getD 0 0 = acc := by
  cases rows <;> rfl

theorem buildOffsetsAux_getD_succ (acc : Nat) (r : List Nat) (rest : List (List Nat)) (i : Nat) :
    (buildOffsetsAux acc (r :: rest)).getD (i + 1) 0 =
      (buildOffsetsAux (acc + r.length) rest).getD i 0 := rfl

theorem buildOffsetsAux_shift (acc k : Nat) (rows : List (List Nat)) (i : Nat)
    (hi : i ≤ rows.length) :
    (buildOffsetsAux (acc + k) rows).getD i 0 =
      (buildOffsetsAux acc rows).getD i 0 + k := by
  induction rows generalizing acc i with
  | nil =>
    simp at hi
    subst hi
    simp [buildOffsetsAux]
  | cons r rest ih =>
    cases i with
    | zero => simp [buildOffsetsAux]
    | succ i' =>
      simp only [buildOffsetsAux_getD_succ]
      have h1 : acc + k + r.length = (acc + r.length) + k := by omega
      rw [h1]
      exact ih (acc + r.length) i' (by simpa using hi)

theorem buildOffsetsAux_last (acc : Nat) (rows : List (List Nat)) :
    (buildOffsetsAux acc rows).getD rows.length 0 = acc + rows.flatten.length := by
  induction rows generalizing acc with
  | nil => simp [buildOffsetsAux]
  | cons r rest ih =>
    simp only [List.length_cons, List.flatten_cons, List.length_append, buildOffsetsAux_getD_succ]
    rw [ih (acc + r.length)]
    omega

theorem buildOffsetsAux_step (acc : Nat) (rows : List (List Nat)) (i : Nat)
    (hi : i < rows.length) :
    (buildOffsetsAux acc rows).getD (i + 1) 0 =
      (buildOffsetsAux acc rows).getD i 0 + (rows.getD i []).length := by
  induction rows generalizing acc i with
  | nil => simp at hi
  | cons r rest ih =>
    cases i with
    | zero =>
      rw [buildOffsetsAux_getD_succ, buildOffsetsAux_getD_zero, buildOffsetsAux_getD_zero]
      rfl
    | succ i' =>
      simp only [buildOffsetsAux_getD_succ, List.getD_cons_succ]
      exact ih (acc + r.length) i' (by simpa using hi)

/-- Extract slice `[lo, hi)` from a list. -/
def listSlice (l : List α) (lo hi : Nat) : List α :=
  (l.drop lo).take (hi - lo)

theorem listSlice_buildCSR (rows : List (List Nat)) (i : Nat) (hi : i < rows.length) :
    listSlice (buildCSR rows).indices
      ((buildCSR rows).offsets.getD i 0)
      ((buildCSR rows).offsets.getD (i + 1) 0) = rows.getD i [] := by
  unfold buildCSR listSlice
  simp only
  induction rows generalizing i with
  | nil => simp at hi
  | cons r rest ih =>
    cases i with
    | zero =>
      simp only [buildOffsetsAux_getD_zero, buildOffsetsAux_getD_succ,
        Nat.zero_add, Nat.sub_zero, List.drop_zero, List.flatten_cons, List.getD_cons_zero]
      rw [List.take_left]
    | succ i' =>
      have hi' : i' < rest.length := by simpa using hi
      simp only [buildOffsetsAux_getD_succ, List.getD_cons_succ, List.flatten_cons]
      have h0 := buildOffsetsAux_shift 0 r.length rest i' (Nat.le_of_lt hi')
      have h1 := buildOffsetsAux_shift 0 r.length rest (i' + 1) hi'
      rw [h0, h1]
      have hsub : (buildOffsetsAux 0 rest).getD (i' + 1) 0 + r.length -
          ((buildOffsetsAux 0 rest).getD i' 0 + r.length) =
          (buildOffsetsAux 0 rest).getD (i' + 1) 0 - (buildOffsetsAux 0 rest).getD i' 0 := by
        omega
      rw [hsub]
      have hdrop : (r ++ rest.flatten).drop ((buildOffsetsAux 0 rest).getD i' 0 + r.length) =
          rest.flatten.drop ((buildOffsetsAux 0 rest).getD i' 0) := by
        rw [Nat.add_comm, ← List.drop_drop, List.drop_left]
      rw [hdrop]
      exact ih i' hi'

/-- Exact state machine for `csr.rs:PairIter`. -/
structure PairIter where
  csr : CSR
  i : Nat
  k : Nat
  endIdx : Nat

/-- Initialization matching `Neighbor::pairs` (`csr.rs` L47-65). -/
def PairIter.init (csr : CSR) : PairIter :=
  if csr.nlocal > 0 then
    { csr := csr
      i := 0
      k := csr.offsets.getD 0 0
      endIdx := csr.offsets.getD 1 0 }
  else
    { csr := csr, i := 0, k := 0, endIdx := 0 }

/-- Exact row-advancing `while self.k >= self.end` loop from `csr.rs:PairIter::next` (L26-36). -/
def PairIter.advance (it : PairIter) : Option PairIter :=
  if it.k < it.endIdx then
    some it
  else if h : it.i + 1 < it.csr.nlocal then
    let i' := it.i + 1
    let k' := it.csr.offsets.getD i' 0
    let end' := it.csr.offsets.getD (i' + 1) 0
    PairIter.advance { it with i := i', k := k', endIdx := end' }
  else
    none
termination_by it.csr.nlocal - it.i

/-- Single step of `csr.rs:PairIter::next` (L25-41). -/
def PairIter.next (it : PairIter) : Option ((Nat × Nat) × PairIter) :=
  match it.advance with
  | none => none
  | some it' =>
    let j := it'.csr.indices.getD it'.k 0
    some ((it'.i, j), { it' with k := it'.k + 1 })

/-- Collect all remaining pairs yielded by `PairIter.next` into a list,
    parameterized by a fuel bound (we prove exact termination with zero leftover fuel). -/
def PairIter.toListFuel : Nat → PairIter → List (Nat × Nat)
  | 0, _ => []
  | fuel + 1, it =>
    match it.next with
    | none => []
    | some (pair, it') => pair :: PairIter.toListFuel fuel it'

/-- Helper: pairs from row `i` onward in `rows`. -/
def flatPairsFrom (rows : List (List Nat)) (start : Nat) : List (Nat × Nat) :=
  ((natRange start rows.length).flatMap fun i =>
    (rows.getD i []).map fun j => (i, j))

theorem flatPairsFrom_eq_flatPairs (rows : List (List Nat)) :
    flatPairsFrom rows 0 = flatPairs rows := by
  unfold flatPairsFrom flatPairs natRange
  simp

theorem flatPairsFrom_step (rows : List (List Nat)) {i : Nat} (hi : i < rows.length) :
    flatPairsFrom rows i =
      (rows.getD i []).map (fun j => (i, j)) ++ flatPairsFrom rows (i + 1) := by
  unfold flatPairsFrom natRange
  have hlen : rows.length - i = (rows.length - (i + 1)) + 1 := by omega
  rw [hlen, List.range_succ_eq_map, List.map_cons, List.flatMap_cons]
  simp only [Nat.add_zero, List.map_map]
  congr 1
  congr 1
  apply List.map_congr_left
  intro x _
  simp only [Function.comp_apply]
  omega

theorem flatPairsFrom_end (rows : List (List Nat)) {i : Nat} (hi : rows.length ≤ i) :
    flatPairsFrom rows i = [] := by
  unfold flatPairsFrom natRange
  have : rows.length - i = 0 := by omega
  rw [this]
  rfl

/-- Bounds-safety invariant for `buildCSR`: validates every `unsafe { get_unchecked }`
    access in `csr.rs` lines 33-34 and 38. -/
theorem buildCSR_bounds_valid (rows : List (List Nat)) :
    (buildCSR rows).offsets.length = rows.length + 1 ∧
    (buildCSR rows).offsets.getD 0 0 = 0 ∧
    (buildCSR rows).offsets.getD rows.length 0 = (buildCSR rows).indices.length ∧
    (∀ i, i < rows.length →
      (buildCSR rows).offsets.getD i 0 ≤ (buildCSR rows).offsets.getD (i + 1) 0 ∧
      (buildCSR rows).offsets.getD (i + 1) 0 ≤ (buildCSR rows).indices.length) := by
  unfold buildCSR
  refine ⟨buildOffsetsAux_length 0 rows, buildOffsetsAux_getD_zero 0 rows, ?_, ?_⟩
  · simpa using buildOffsetsAux_last 0 rows
  · intro i hi
    have hstep := buildOffsetsAux_step 0 rows i hi
    have hmono : ∀ a b, a ≤ b → b ≤ rows.length →
        (buildOffsetsAux 0 rows).getD a 0 ≤ (buildOffsetsAux 0 rows).getD b 0 := by
      intro a b hab hb
      induction b with
      | zero =>
        have : a = 0 := by omega
        subst this; exact Nat.le_refl _
      | succ b' ih =>
        cases Nat.eq_or_lt_of_le hab with
        | inl heq => subst heq; exact Nat.le_refl _
        | inr hlt =>
          have h1 := ih (by omega) (by omega)
          have h2 := buildOffsetsAux_step 0 rows b' (by omega)
          omega
    have hlast := buildOffsetsAux_last 0 rows
    simp only [Nat.zero_add] at hlast
    dsimp only
    exact ⟨by omega, hlast ▸ hmono (i + 1) rows.length hi (Nat.le_refl _)⟩

/-- Helper lemma: draining the current row from cursor `k` to `endIdx` followed by
    all subsequent rows produces the exact slice of `(i, j)` pairs plus `flatPairsFrom (i + 1)`. -/
theorem pairIter_toListFuel_eq (rows : List (List Nat))
    (fuel : Nat) (i k : Nat)
    (hi : i < rows.length)
    (hk_lo : (buildCSR rows).offsets.getD i 0 ≤ k)
    (hk_hi : k ≤ (buildCSR rows).offsets.getD (i + 1) 0)
    (hfuel : (buildCSR rows).indices.length - k + 1 ≤ fuel) :
    PairIter.toListFuel fuel
      { csr := buildCSR rows
        i := i
        k := k
        endIdx := (buildCSR rows).offsets.getD (i + 1) 0 } =
    (listSlice (buildCSR rows).indices k ((buildCSR rows).offsets.getD (i + 1) 0)).map
      (fun j => (i, j)) ++ flatPairsFrom rows (i + 1) := by
  cases fuel with
  | zero => omega
  | succ fuel' =>
    have hbounds := buildCSR_bounds_valid rows
    have hend_le : (buildCSR rows).offsets.getD (i + 1) 0 ≤ (buildCSR rows).indices.length :=
      (hbounds.2.2.2 i hi).2
    by_cases hk_lt : k < (buildCSR rows).offsets.getD (i + 1) 0
    · -- Non-empty remainder in current row `i`: `advance` stops immediately.
      let st : PairIter := {
        csr := buildCSR rows
        i := i
        k := k
        endIdx := (buildCSR rows).offsets.getD (i + 1) 0
      }
      have hadv : st.advance = some st := by
        rw [PairIter.advance]
        simp only [st, hk_lt, ↓reduceIte]
      change PairIter.toListFuel (fuel' + 1) st = _
      simp only [PairIter.toListFuel, PairIter.next, hadv]
      have hrec := pairIter_toListFuel_eq rows fuel' i (k + 1) hi (by omega) (by omega) (by omega)
      change (i, (buildCSR rows).indices.getD k 0) :: PairIter.toListFuel fuel'
          { csr := buildCSR rows, i := i, k := k + 1,
            endIdx := (buildCSR rows).offsets.getD (i + 1) 0 } = _
      rw [hrec]
      have hk_in : k < (buildCSR rows).indices.length := Nat.lt_of_lt_of_le hk_lt hend_le
      have hslice_cons : listSlice (buildCSR rows).indices k ((buildCSR rows).offsets.getD (i + 1) 0) =
          (buildCSR rows).indices.getD k 0 ::
            listSlice (buildCSR rows).indices (k + 1) ((buildCSR rows).offsets.getD (i + 1) 0) := by
        unfold listSlice
        have hdrop : (buildCSR rows).indices.drop k =
            (buildCSR rows).indices[k]'hk_in :: (buildCSR rows).indices.drop (k + 1) :=
          List.drop_eq_getElem_cons hk_in
        have hsub : (buildCSR rows).offsets.getD (i + 1) 0 - k =
            ((buildCSR rows).offsets.getD (i + 1) 0 - (k + 1)) + 1 := by omega
        rw [hdrop, hsub, List.take_succ_cons, getD_eq_getElem 0 hk_in]
      rw [hslice_cons, List.map_cons, List.cons_append]
    · -- `k = endIdx`: current row slice is empty, `advance` moves to `i + 1` (if `< rows.length`).
      have hk_eq : k = (buildCSR rows).offsets.getD (i + 1) 0 := by omega
      have hslice_nil : listSlice (buildCSR rows).indices k ((buildCSR rows).offsets.getD (i + 1) 0) = [] := by
        unfold listSlice
        have : (buildCSR rows).offsets.getD (i + 1) 0 - k = 0 := by omega
        rw [this, List.take_zero]
      rw [hslice_nil, List.map_nil, List.nil_append]
      by_cases hnext : i + 1 < rows.length
      · have hadv_step :
            PairIter.advance {
              csr := buildCSR rows, i := i, k := k,
              endIdx := (buildCSR rows).offsets.getD (i + 1) 0
            } =
            PairIter.advance {
              csr := buildCSR rows, i := i + 1,
              k := (buildCSR rows).offsets.getD (i + 1) 0,
              endIdx := (buildCSR rows).offsets.getD (i + 2) 0
            } := by
          conv => lhs; rw [PairIter.advance]
          have hnext' : i + 1 < (buildCSR rows).nlocal := hnext
          simp only [hk_lt, hnext', ↓reduceIte, ↓reduceDIte]
        have hnext_eq :
            PairIter.toListFuel (fuel' + 1) {
              csr := buildCSR rows, i := i, k := k,
              endIdx := (buildCSR rows).offsets.getD (i + 1) 0
            } =
            PairIter.toListFuel (fuel' + 1) {
              csr := buildCSR rows, i := i + 1,
              k := (buildCSR rows).offsets.getD (i + 1) 0,
              endIdx := (buildCSR rows).offsets.getD (i + 2) 0
            } := by
          simp only [PairIter.toListFuel, PairIter.next, hadv_step]
        rw [hnext_eq]
        have hstep := pairIter_toListFuel_eq rows (fuel' + 1) (i + 1)
          ((buildCSR rows).offsets.getD (i + 1) 0) hnext (Nat.le_refl _)
          (hbounds.2.2.2 (i + 1) hnext).1 (by omega)
        rw [hstep, listSlice_buildCSR rows (i + 1) hnext, ← flatPairsFrom_step rows hnext]
      · have hadv_none : PairIter.advance {
            csr := buildCSR rows, i := i, k := k,
            endIdx := (buildCSR rows).offsets.getD (i + 1) 0
          } = none := by
          rw [PairIter.advance]
          have hnext' : ¬ i + 1 < (buildCSR rows).nlocal := hnext
          simp only [hk_lt, hnext', ↓reduceIte, ↓reduceDIte]
        simp only [PairIter.toListFuel, PairIter.next, hadv_none]
        rw [flatPairsFrom_end rows (by omega)]
termination_by fuel + (rows.length - i)

/-- Complete `PairIter` collection using the exact upper bound `csr.indices.length + 1`. -/
def PairIter.toList (it : PairIter) : List (Nat × Nat) :=
  it.toListFuel (it.csr.indices.length + 1)

/-- **Theorem 4a (CSR Round-Trip Soundness).**
    Iterating `PairIter` over `buildCSR rows` yields the exact flat sequence of constructed
    `(i, j)` pairs `flatPairs rows`. -/
theorem csr_roundtrip_sound (rows : List (List Nat)) :
    (PairIter.init (buildCSR rows)).toList = flatPairs rows := by
  unfold PairIter.toList PairIter.init
  cases rows with
  | nil =>
    simp [buildCSR, flatPairs, PairIter.toListFuel, PairIter.next, PairIter.advance]
  | cons r rest =>
    have hpos : (buildCSR (r :: rest)).nlocal > 0 := by
      simp [buildCSR]
    simp only [hpos, ↓reduceIte]
    have hbounds := buildCSR_bounds_valid (r :: rest)
    have h0 : 0 < (r :: rest).length := by simp
    have hmain := pairIter_toListFuel_eq (r :: rest)
      ((buildCSR (r :: rest)).indices.length + 1) 0
      ((buildCSR (r :: rest)).offsets.getD 0 0)
      h0 (Nat.le_refl _) (hbounds.2.2.2 0 h0).1 (by omega)
    rw [hmain, listSlice_buildCSR (r :: rest) 0 h0,
      ← flatPairsFrom_step (r :: rest) h0, flatPairsFrom_eq_flatPairs]

/-- **Theorem 4b (CSR Output Bounds Safety).**
    If every constructed neighbor index in `rows` is `< total`, then every pair `(i, j)`
    yielded by `(PairIter.init (buildCSR rows)).toList` satisfies `i < rows.length` and
    `j < total`. -/
theorem csr_roundtrip_in_bounds (rows : List (List Nat)) (total : Nat)
    (hrows : ∀ row ∈ rows, ∀ j ∈ row, j < total)
    {i j : Nat}
    (hmem : (i, j) ∈ (PairIter.init (buildCSR rows)).toList) :
    i < rows.length ∧ j < total := by
  rw [csr_roundtrip_sound] at hmem
  unfold flatPairs at hmem
  rw [List.mem_flatMap] at hmem
  rcases hmem with ⟨i', hi', hmap⟩
  rw [List.mem_range] at hi'
  rw [List.mem_map] at hmap
  rcases hmap with ⟨j', hj', heq⟩
  cases heq
  have hrow_mem : rows.getD i [] ∈ rows := by
    rw [getD_eq_getElem [] hi']
    exact List.getElem_mem hi'
  exact ⟨hi', hrows _ hrow_mem j hj'⟩

/-- Bridge lemma: `flatPairs (halfListRows ...)` is definitionally equal to `halfListPairs ...`. -/
theorem flatPairs_halfListRows (d : BinSortData) (stencilForward : List Nat)
    (withinCutoff : Nat → Nat → Bool) :
    flatPairs (halfListRows d stencilForward withinCutoff) =
      halfListPairs d stencilForward withinCutoff := by
  unfold flatPairs halfListRows halfListPairs
  rw [List.length_map, List.length_range]
  apply flatMap_congr
  intro i hi
  rw [List.mem_range] at hi
  have hlen : ((List.range d.nlocal).map (halfListRow d stencilForward withinCutoff)).length = d.nlocal := by
    simp
  have hi' : i < ((List.range d.nlocal).map (halfListRow d stencilForward withinCutoff)).length := by
    omega
  rw [getD_eq_getElem [] hi']
  simp

/-- **End-to-End Half-List + CSR Soundness Theorem.**
    Constructing the CSR neighbor list from `halfListRows` and iterating it via `PairIter`:
    1. Yields the exact `halfListPairs` sequence,
    2. Has all indices in bounds (`i < nlocal`, `j < total`),
    3. Emits every unordered local-local pair `{i, j}` at most once, and exact-once if within cutoff,
    4. Never duplicates any local-ghost pair `(i < nlocal, j ≥ nlocal)` within this rank. -/
theorem halfList_csr_end_to_end (d : BinSortData) (stencilForward : List Nat)
    (withinCutoff : Nat → Nat → Bool)
    (hpos : ∀ offset ∈ stencilForward, 0 < offset)
    (hnodup_st : stencilForward.Nodup) :
    let pairs := (PairIter.init (buildCSR (halfListRows d stencilForward withinCutoff))).toList
    pairs = halfListPairs d stencilForward withinCutoff ∧
    (∀ i j, (i, j) ∈ pairs → i < d.nlocal ∧ j < d.total) ∧
    (∀ i j, pairs.count (i, j) + pairs.count (j, i) ≤ 1) ∧
    (∀ i j, d.nlocal ≤ j → pairs.count (i, j) ≤ 1 ∧ pairs.count (j, i) = 0) := by
  intro pairs
  have heq : pairs = halfListPairs d stencilForward withinCutoff := by
    dsimp [pairs]
    rw [csr_roundtrip_sound, flatPairs_halfListRows]
  refine ⟨heq, ?_, ?_, ?_⟩
  · intro i j hmem
    rw [heq] at hmem
    have hp := halfListPairs_props d stencilForward withinCutoff hpos hmem
    exact ⟨hp.1, hp.2.1⟩
  · intro i j
    rw [heq]
    exact halfListPairs_local_local_at_most_once d stencilForward withinCutoff hpos hnodup_st i j
  · intro i j hj_ghost
    rw [heq]
    exact halfListPairs_local_ghost_no_dup d stencilForward withinCutoff hpos hnodup_st hj_ghost

end CSRSoundness

end SoilProof.NeighborList
