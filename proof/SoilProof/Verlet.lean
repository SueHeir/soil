/-!
# Formal Verification of 3D N-Particle Velocity-Verlet Integration

Machine-checked Lean 4 proofs (pure `Init`/`Std`, zero `sorry`, zero custom axioms)
corresponding to `crates/soil_verlet/src/lib.rs` (`initial_integration`, `final_integration`).

Over an arbitrary commutative ring `R` equipped with `half` (`half + half = 1`), we formalize
the N-particle 3D kick-drift-kick Velocity-Verlet integrator:

```text
  v_half = v + (dt / 2) * a(x)
  x_new  = x + dt * v_half
  v_new  = v_half + (dt / 2) * a(x_new)
```

and prove four exact structural invariants:
1. **Exact time-reversibility** (both negative-timestep `Φ(-dt) ∘ Φ(dt) = id` and
   velocity-reversal involution `R ∘ Φ(dt) ∘ R ∘ Φ(dt) = id`, and their `k`-step iterates).
2. **Exact symplectic 2-form preservation and Liouville volume preservation (`det J = 1`)**:
   the tangent maps of `(kickHalf, drift, kickHalf)` preserve the canonical symplectic 2-form
   `ω(u, w)` on `6N`-dimensional phase space, and every block-shear Jacobian preserves any
   alternating multilinear volume form `Ω` (`det J = 1`), including an explicit `2 × 2`
   determinant instance.
3. **Exact total linear momentum conservation**: for any pairwise force satisfying Newton's
   third law `F_{ij} = -F_{ji}`, `∑_i m_i v_i` is invariant across every step and arbitrary `k` steps.
4. **Exact total angular momentum conservation**: for any central pairwise force satisfying
   Newton's third law and `(x_i - x_j) × F_{ij} = 0`, `∑_i x_i × (m_i v_i)` is invariant across
   every step and arbitrary `k` steps.
-/

namespace SoilProof.Verlet

/-! ## 1. Commutative Ring with `half` -/

/-- Exact commutative ring equipped with an element `half` satisfying `half + half = 1`.
    Models `ℚ`, `ℝ`, or any commutative ring in which `2` is invertible, without requiring
    Mathlib or floating-point axioms. -/
class ScalarRing (R : Type u) extends Zero R, One R, Add R, Neg R, Mul R where
  half : R
  add_assoc : ∀ a b c : R, (a + b) + c = a + (b + c)
  add_comm : ∀ a b : R, a + b = b + a
  zero_add : ∀ a : R, 0 + a = a
  add_neg_cancel : ∀ a : R, a + (-a) = 0
  mul_assoc : ∀ a b c : R, (a * b) * c = a * (b * c)
  mul_comm : ∀ a b : R, a * b = b * a
  one_mul : ∀ a : R, 1 * a = a
  left_distrib : ∀ a b c : R, a * (b + c) = a * b + a * c
  half_add_half : half + half = (1 : R)

section RingLemmas

variable {R : Type u} [ScalarRing R]

instance : Sub R where
  sub a b := a + (-b)

theorem sub_eq_add_neg (a b : R) : a - b = a + (-b) := rfl

theorem add_zero (a : R) : a + 0 = a := by
  rw [ScalarRing.add_comm, ScalarRing.zero_add]

theorem neg_add_cancel (a : R) : -a + a = 0 := by
  rw [ScalarRing.add_comm, ScalarRing.add_neg_cancel]

theorem mul_one (a : R) : a * 1 = a := by
  rw [ScalarRing.mul_comm, ScalarRing.one_mul]

theorem right_distrib (a b c : R) : (a + b) * c = a * c + b * c := by
  rw [ScalarRing.mul_comm, ScalarRing.left_distrib, ScalarRing.mul_comm c a, ScalarRing.mul_comm c b]

theorem add_left_cancel {a b c : R} (h : a + b = a + c) : b = c := by
  have h1 : (-a) + (a + b) = (-a) + (a + c) := congrArg ((-a) + ·) h
  rw [← ScalarRing.add_assoc, ← ScalarRing.add_assoc, neg_add_cancel,
      ScalarRing.zero_add, ScalarRing.zero_add] at h1
  exact h1

theorem add_right_cancel {a b c : R} (h : a + c = b + c) : a = b := by
  rw [ScalarRing.add_comm a c, ScalarRing.add_comm b c] at h
  exact add_left_cancel h

theorem neg_eq_of_add_eq_zero {a b : R} (h : a + b = 0) : -a = b := by
  apply add_left_cancel (a := a)
  rw [ScalarRing.add_neg_cancel, h]

theorem neg_neg (a : R) : -(-a) = a :=
  neg_eq_of_add_eq_zero (neg_add_cancel a)

theorem neg_zero : -(0 : R) = 0 :=
  neg_eq_of_add_eq_zero (ScalarRing.zero_add 0)

theorem neg_add (a b : R) : -(a + b) = -a + (-b) := by
  apply neg_eq_of_add_eq_zero
  rw [ScalarRing.add_assoc, ← ScalarRing.add_assoc b (-a) (-b),
      ScalarRing.add_comm b (-a), ScalarRing.add_assoc (-a) b (-b),
      ScalarRing.add_neg_cancel, add_zero, ScalarRing.add_neg_cancel]

theorem add_left_comm (a b c : R) : a + (b + c) = b + (a + c) := by
  rw [← ScalarRing.add_assoc, ScalarRing.add_comm a b, ScalarRing.add_assoc]

theorem add_right_comm (a b c : R) : (a + b) + c = (a + c) + b := by
  rw [ScalarRing.add_assoc, ScalarRing.add_comm b c, ← ScalarRing.add_assoc]

theorem mul_left_comm (a b c : R) : a * (b * c) = b * (a * c) := by
  rw [← ScalarRing.mul_assoc, ScalarRing.mul_comm a b, ScalarRing.mul_assoc]

theorem mul_right_comm (a b c : R) : (a * b) * c = (a * c) * b := by
  rw [ScalarRing.mul_assoc, ScalarRing.mul_comm b c, ← ScalarRing.mul_assoc]

theorem zero_mul (a : R) : (0 : R) * a = 0 := by
  have h : (0 : R) * a + (0 : R) * a = (0 : R) * a + 0 := by
    rw [← right_distrib, ScalarRing.zero_add, add_zero]
  exact add_left_cancel h

theorem mul_zero (a : R) : a * (0 : R) = 0 := by
  rw [ScalarRing.mul_comm, zero_mul]

theorem neg_mul (a b : R) : (-a) * b = -(a * b) := by
  symm
  apply neg_eq_of_add_eq_zero
  rw [← right_distrib, ScalarRing.add_neg_cancel, zero_mul]

theorem mul_neg (a b : R) : a * (-b) = -(a * b) := by
  rw [ScalarRing.mul_comm, neg_mul, ScalarRing.mul_comm]

theorem neg_mul_neg (a b : R) : (-a) * (-b) = a * b := by
  rw [neg_mul, mul_neg, neg_neg]

theorem mul_sub (a b c : R) : a * (b - c) = a * b - a * c := by
  rw [sub_eq_add_neg, ScalarRing.left_distrib, mul_neg, sub_eq_add_neg]

theorem sub_mul (a b c : R) : (a - b) * c = a * c - b * c := by
  rw [sub_eq_add_neg, right_distrib, neg_mul, sub_eq_add_neg]

theorem sub_self (a : R) : a - a = 0 := ScalarRing.add_neg_cancel a

theorem add_sub_cancel (a b : R) : a + b - b = a := by
  rw [sub_eq_add_neg, ScalarRing.add_assoc, ScalarRing.add_neg_cancel, add_zero]

theorem sub_add_cancel (a b : R) : a - b + b = a := by
  rw [sub_eq_add_neg, ScalarRing.add_assoc, neg_add_cancel, add_zero]

theorem neg_sub (a b : R) : -(a - b) = b - a := by
  rw [sub_eq_add_neg, neg_add, neg_neg, ScalarRing.add_comm, sub_eq_add_neg]

theorem half_mul_two (a : R) : ScalarRing.half * (a + a) = a := by
  rw [ScalarRing.left_distrib, ← right_distrib, ScalarRing.half_add_half, ScalarRing.one_mul]

theorem eq_zero_of_add_self_eq_zero {a : R} (h : a + a = 0) : a = 0 := by
  have h1 := congrArg (ScalarRing.half * ·) h
  rw [half_mul_two, mul_zero] at h1
  exact h1

end RingLemmas

/-! ## 2. 3D Vectors over `ScalarRing R` -/

/-- A 3D vector over `R`. -/
@[ext]
structure Vec3 (R : Type u) where
  x : R
  y : R
  z : R

namespace Vec3

variable {R : Type u} [ScalarRing R]

instance : Zero (Vec3 R) where
  zero := ⟨0, 0, 0⟩

instance : Add (Vec3 R) where
  add u v := ⟨u.x + v.x, u.y + v.y, u.z + v.z⟩

instance : Neg (Vec3 R) where
  neg u := ⟨-u.x, -u.y, -u.z⟩

instance : Sub (Vec3 R) where
  sub u v := u + (-v)

/-- Scalar multiplication on `Vec3 R`. -/
def smul (c : R) (u : Vec3 R) : Vec3 R :=
  ⟨c * u.x, c * u.y, c * u.z⟩

/-- Euclidean dot product on `Vec3 R`. -/
def dot (u v : Vec3 R) : R :=
  u.x * v.x + u.y * v.y + u.z * v.z

/-- 3D cross product on `Vec3 R`. -/
def cross (u v : Vec3 R) : Vec3 R :=
  ⟨u.y * v.z - u.z * v.y, u.z * v.x - u.x * v.z, u.x * v.y - u.y * v.x⟩

theorem sub_eq_add_neg (u v : Vec3 R) : u - v = u + (-v) := rfl

theorem add_assoc (u v w : Vec3 R) : (u + v) + w = u + (v + w) := by
  ext <;> exact ScalarRing.add_assoc _ _ _

theorem add_comm (u v : Vec3 R) : u + v = v + u := by
  ext <;> exact ScalarRing.add_comm _ _

theorem zero_add (u : Vec3 R) : (0 : Vec3 R) + u = u := by
  ext <;> exact ScalarRing.zero_add _

theorem add_zero (u : Vec3 R) : u + (0 : Vec3 R) = u := by
  ext <;> exact SoilProof.Verlet.add_zero _

theorem add_neg_cancel (u : Vec3 R) : u + (-u) = 0 := by
  ext <;> exact ScalarRing.add_neg_cancel _

theorem neg_add_cancel (u : Vec3 R) : (-u) + u = 0 := by
  ext <;> exact SoilProof.Verlet.neg_add_cancel _

theorem neg_neg (u : Vec3 R) : -(-u) = u := by
  ext <;> exact SoilProof.Verlet.neg_neg _

theorem neg_zero : -(0 : Vec3 R) = 0 := by
  ext <;> exact SoilProof.Verlet.neg_zero

theorem neg_add (u v : Vec3 R) : -(u + v) = -u + (-v) := by
  ext <;> exact SoilProof.Verlet.neg_add _ _

theorem add_left_comm (u v w : Vec3 R) : u + (v + w) = v + (u + w) := by
  ext <;> exact SoilProof.Verlet.add_left_comm _ _ _

theorem add_right_comm (u v w : Vec3 R) : (u + v) + w = (u + w) + v := by
  ext <;> exact SoilProof.Verlet.add_right_comm _ _ _

theorem smul_add (c : R) (u v : Vec3 R) : smul c (u + v) = smul c u + smul c v := by
  ext <;> exact ScalarRing.left_distrib _ _ _

theorem add_smul (a b : R) (u : Vec3 R) : smul (a + b) u = smul a u + smul b u := by
  ext <;> exact right_distrib _ _ _

theorem smul_smul (a b : R) (u : Vec3 R) : smul a (smul b u) = smul (a * b) u := by
  ext <;> exact (ScalarRing.mul_assoc _ _ _).symm

theorem one_smul (u : Vec3 R) : smul (1 : R) u = u := by
  ext <;> exact ScalarRing.one_mul _

theorem zero_smul (u : Vec3 R) : smul (0 : R) u = 0 := by
  ext <;> exact zero_mul _

theorem smul_zero (c : R) : smul c (0 : Vec3 R) = 0 := by
  ext <;> exact mul_zero _

theorem neg_smul (c : R) (u : Vec3 R) : smul (-c) u = -(smul c u) := by
  ext <;> exact neg_mul _ _

theorem smul_neg (c : R) (u : Vec3 R) : smul c (-u) = -(smul c u) := by
  ext <;> exact mul_neg _ _

theorem eq_zero_of_add_self_eq_zero {u : Vec3 R} (h : u + u = 0) : u = 0 := by
  ext
  · exact SoilProof.Verlet.eq_zero_of_add_self_eq_zero (congrArg Vec3.x h)
  · exact SoilProof.Verlet.eq_zero_of_add_self_eq_zero (congrArg Vec3.y h)
  · exact SoilProof.Verlet.eq_zero_of_add_self_eq_zero (congrArg Vec3.z h)

theorem dot_comm (u v : Vec3 R) : dot u v = dot v u := by
  simp only [dot, ScalarRing.mul_comm]

theorem dot_add_left (u v w : Vec3 R) : dot (u + v) w = dot u w + dot v w := by
  show (u.x + v.x) * w.x + (u.y + v.y) * w.y + (u.z + v.z) * w.z =
       (u.x * w.x + u.y * w.y + u.z * w.z) + (v.x * w.x + v.y * w.y + v.z * w.z)
  rw [right_distrib, right_distrib, right_distrib]
  -- Rearrange ((a1+b1)+(a2+b2))+(a3+b3) = ((a1+a2)+a3)+((b1+b2)+b3)
  rw [ScalarRing.add_assoc (u.x * w.x) (v.x * w.x),
      SoilProof.Verlet.add_left_comm (v.x * w.x) (u.y * w.y),
      ← ScalarRing.add_assoc (u.x * w.x) (u.y * w.y),
      ScalarRing.add_assoc (u.x * w.x + u.y * w.y) (v.x * w.x + v.y * w.y),
      SoilProof.Verlet.add_left_comm (v.x * w.x + v.y * w.y) (u.z * w.z),
      ← ScalarRing.add_assoc (u.x * w.x + u.y * w.y) (u.z * w.z)]

theorem dot_add_right (u v w : Vec3 R) : dot u (v + w) = dot u v + dot u w := by
  rw [dot_comm, dot_add_left, dot_comm v u, dot_comm w u]

theorem dot_smul_left (c : R) (u v : Vec3 R) : dot (smul c u) v = c * dot u v := by
  show c * u.x * v.x + c * u.y * v.y + c * u.z * v.z =
       c * (u.x * v.x + u.y * v.y + u.z * v.z)
  rw [ScalarRing.left_distrib, ScalarRing.left_distrib,
      ScalarRing.mul_assoc, ScalarRing.mul_assoc, ScalarRing.mul_assoc]

theorem dot_smul_right (c : R) (u v : Vec3 R) : dot u (smul c v) = c * dot u v := by
  rw [dot_comm, dot_smul_left, dot_comm]

theorem cross_self (u : Vec3 R) : cross u u = 0 := by
  ext
  · show u.y * u.z - u.z * u.y = 0
    rw [ScalarRing.mul_comm u.z u.y, sub_self]
  · show u.z * u.x - u.x * u.z = 0
    rw [ScalarRing.mul_comm u.x u.z, sub_self]
  · show u.x * u.y - u.y * u.x = 0
    rw [ScalarRing.mul_comm u.y u.x, sub_self]

theorem cross_antisymm (u v : Vec3 R) : cross u v = -(cross v u) := by
  ext
  · show u.y * v.z - u.z * v.y = -(v.y * u.z - v.z * u.y)
    rw [neg_sub, ScalarRing.mul_comm v.z u.y, ScalarRing.mul_comm v.y u.z]
  · show u.z * v.x - u.x * v.z = -(v.z * u.x - v.x * u.z)
    rw [neg_sub, ScalarRing.mul_comm v.x u.z, ScalarRing.mul_comm v.z u.x]
  · show u.x * v.y - u.y * v.x = -(v.x * u.y - v.y * u.x)
    rw [neg_sub, ScalarRing.mul_comm v.y u.x, ScalarRing.mul_comm v.x u.y]

private theorem sub_add_sub_comm (a b c d : R) :
    (a + b) - (c + d) = (a - c) + (b - d) := by
  rw [SoilProof.Verlet.sub_eq_add_neg, SoilProof.Verlet.sub_eq_add_neg,
      SoilProof.Verlet.sub_eq_add_neg, SoilProof.Verlet.neg_add,
      ScalarRing.add_assoc a b (-c + -d),
      SoilProof.Verlet.add_left_comm b (-c) (-d),
      ← ScalarRing.add_assoc a (-c) (b + -d)]

theorem cross_add_left (u v w : Vec3 R) : cross (u + v) w = cross u w + cross v w := by
  ext
  · show (u.y + v.y) * w.z - (u.z + v.z) * w.y = (u.y * w.z - u.z * w.y) + (v.y * w.z - v.z * w.y)
    rw [right_distrib, right_distrib, sub_add_sub_comm]
  · show (u.z + v.z) * w.x - (u.x + v.x) * w.z = (u.z * w.x - u.x * w.z) + (v.z * w.x - v.x * w.z)
    rw [right_distrib, right_distrib, sub_add_sub_comm]
  · show (u.x + v.x) * w.y - (u.y + v.y) * w.x = (u.x * w.y - u.y * w.x) + (v.x * w.y - v.y * w.x)
    rw [right_distrib, right_distrib, sub_add_sub_comm]

theorem cross_add_right (u v w : Vec3 R) : cross u (v + w) = cross u v + cross u w := by
  ext
  · show u.y * (v.z + w.z) - u.z * (v.y + w.y) = (u.y * v.z - u.z * v.y) + (u.y * w.z - u.z * w.y)
    rw [ScalarRing.left_distrib, ScalarRing.left_distrib, sub_add_sub_comm]
  · show u.z * (v.x + w.x) - u.x * (v.z + w.z) = (u.z * v.x - u.x * v.z) + (u.z * w.x - u.x * w.z)
    rw [ScalarRing.left_distrib, ScalarRing.left_distrib, sub_add_sub_comm]
  · show u.x * (v.y + w.y) - u.y * (v.x + w.x) = (u.x * v.y - u.y * v.x) + (u.x * w.y - u.y * w.x)
    rw [ScalarRing.left_distrib, ScalarRing.left_distrib, sub_add_sub_comm]

theorem cross_neg_left (u v : Vec3 R) : cross (-u) v = -(cross u v) := by
  ext
  · show (-u.y) * v.z - (-u.z) * v.y = -(u.y * v.z - u.z * v.y)
    rw [neg_mul, neg_mul, SoilProof.Verlet.sub_eq_add_neg, SoilProof.Verlet.sub_eq_add_neg,
        SoilProof.Verlet.neg_add]
  · show (-u.z) * v.x - (-u.x) * v.z = -(u.z * v.x - u.x * v.z)
    rw [neg_mul, neg_mul, SoilProof.Verlet.sub_eq_add_neg, SoilProof.Verlet.sub_eq_add_neg,
        SoilProof.Verlet.neg_add]
  · show (-u.x) * v.y - (-u.y) * v.x = -(u.x * v.y - u.y * v.x)
    rw [neg_mul, neg_mul, SoilProof.Verlet.sub_eq_add_neg, SoilProof.Verlet.sub_eq_add_neg,
        SoilProof.Verlet.neg_add]

theorem cross_neg_right (u v : Vec3 R) : cross u (-v) = -(cross u v) := by
  rw [cross_antisymm, cross_neg_left, neg_neg, cross_antisymm u v, neg_neg]

theorem cross_sub_left (u v w : Vec3 R) : cross (u - v) w = cross u w - cross v w := by
  rw [sub_eq_add_neg, cross_add_left, cross_neg_left, sub_eq_add_neg]

theorem cross_smul_left (c : R) (u v : Vec3 R) : cross (smul c u) v = smul c (cross u v) := by
  ext
  · show c * u.y * v.z - c * u.z * v.y = c * (u.y * v.z - u.z * v.y)
    rw [mul_sub, ScalarRing.mul_assoc, ScalarRing.mul_assoc]
  · show c * u.z * v.x - c * u.x * v.z = c * (u.z * v.x - u.x * v.z)
    rw [mul_sub, ScalarRing.mul_assoc, ScalarRing.mul_assoc]
  · show c * u.x * v.y - c * u.y * v.x = c * (u.x * v.y - u.y * v.x)
    rw [mul_sub, ScalarRing.mul_assoc, ScalarRing.mul_assoc]

theorem cross_smul_right (c : R) (u v : Vec3 R) : cross u (smul c v) = smul c (cross u v) := by
  rw [cross_antisymm, cross_smul_left, ← smul_neg, cross_antisymm u v]

theorem cross_zero_right (u : Vec3 R) : cross u (0 : Vec3 R) = 0 := by
  ext
  · show u.y * 0 - u.z * 0 = 0
    rw [mul_zero, mul_zero, sub_self]
  · show u.z * 0 - u.x * 0 = 0
    rw [mul_zero, mul_zero, sub_self]
  · show u.x * 0 - u.y * 0 = 0
    rw [mul_zero, mul_zero, sub_self]

end Vec3

/-! ## 3. Finite Sums over `Fin n` -/

/-- Finite sum `∑_{i : Fin n} f i` for any type with `0` and `+`. -/
def finSum {α : Type u} [Zero α] [Add α] : {n : Nat} → (Fin n → α) → α
  | 0, _ => 0
  | _ + 1, f => finSum (fun i => f i.castSucc) + f (Fin.last _)

section FinSumScalar

variable {R : Type u} [ScalarRing R]

theorem finSum_zero_R {n : Nat} : finSum (fun _ : Fin n => (0 : R)) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [finSum, ih, add_zero]

theorem finSum_add_R {n : Nat} (f g : Fin n → R) :
    finSum (fun i => f i + g i) = finSum f + finSum g := by
  induction n with
  | zero => simp only [finSum, add_zero]
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    rw [ScalarRing.add_assoc, add_left_comm (finSum fun i => g i.castSucc),
        ← ScalarRing.add_assoc]

theorem finSum_sub_R {n : Nat} (f g : Fin n → R) :
    finSum (fun i => f i - g i) = finSum f - finSum g := by
  induction n with
  | zero => simp only [finSum, sub_self]
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    rw [sub_eq_add_neg, sub_eq_add_neg, sub_eq_add_neg, neg_add,
        ScalarRing.add_assoc, add_left_comm (-finSum fun i => g i.castSucc),
        ← ScalarRing.add_assoc]

theorem finSum_mul_left {n : Nat} (c : R) (f : Fin n → R) :
    finSum (fun i => c * f i) = c * finSum f := by
  induction n with
  | zero => simp only [finSum, mul_zero]
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc), ScalarRing.left_distrib]

theorem finSum_mul_right {n : Nat} (f : Fin n → R) (c : R) :
    finSum (fun i => f i * c) = finSum f * c := by
  induction n with
  | zero => simp only [finSum, zero_mul]
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc), right_distrib]

theorem finSum_congr_R {n : Nat} {f g : Fin n → R} (h : ∀ i, f i = g i) :
    finSum f = finSum g := by
  congr 1; funext i; exact h i

end FinSumScalar

section FinSumVec3

variable {R : Type u} [ScalarRing R]

theorem finSum_zero_V {n : Nat} : finSum (fun _ : Fin n => (0 : Vec3 R)) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [finSum, ih, Vec3.add_zero]

theorem finSum_add_V {n : Nat} (f g : Fin n → Vec3 R) :
    finSum (fun i => f i + g i) = finSum f + finSum g := by
  induction n with
  | zero => simp only [finSum, Vec3.add_zero]
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    rw [Vec3.add_assoc, Vec3.add_left_comm (finSum fun i => g i.castSucc),
        ← Vec3.add_assoc]

theorem finSum_neg_V {n : Nat} (f : Fin n → Vec3 R) :
    finSum (fun i => -f i) = -finSum f := by
  induction n with
  | zero => simp only [finSum, Vec3.neg_zero]
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc), Vec3.neg_add]

theorem finSum_smul_V {n : Nat} (c : R) (f : Fin n → Vec3 R) :
    finSum (fun i => Vec3.smul c (f i)) = Vec3.smul c (finSum f) := by
  induction n with
  | zero => simp only [finSum, Vec3.smul_zero]
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc), Vec3.smul_add]

theorem finSum_cross_left {n : Nat} (u : Vec3 R) (f : Fin n → Vec3 R) :
    Vec3.cross u (finSum f) = finSum (fun i => Vec3.cross u (f i)) := by
  induction n with
  | zero => simp only [finSum, Vec3.cross_zero_right]
  | succ n ih =>
    simp only [finSum]
    rw [Vec3.cross_add_right, ih (fun i => f i.castSucc)]

theorem finSum_comm_V {n m : Nat} (f : Fin n → Fin m → Vec3 R) :
    finSum (fun i => finSum (fun j => f i j)) =
    finSum (fun j => finSum (fun i => f i j)) := by
  induction n with
  | zero =>
    simp only [finSum, finSum_zero_V]
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i j => f i.castSucc j), ← finSum_add_V]

/-- Double sum of an antisymmetric array `g i j = - g j i` vanishes identically. -/
theorem finSum_antisymm_eq_zero {n : Nat} (g : Fin n → Fin n → Vec3 R)
    (hanti : ∀ i j, g i j = -(g j i)) :
    finSum (fun i => finSum (fun j => g i j)) = 0 := by
  apply Vec3.eq_zero_of_add_self_eq_zero
  have hswap : finSum (fun i => finSum (fun j => g i j)) =
               -(finSum (fun i => finSum (fun j => g i j))) := by
    calc finSum (fun i => finSum (fun j => g i j))
        = finSum (fun j => finSum (fun i => g i j)) := finSum_comm_V g
      _ = finSum (fun j => finSum (fun i => -(g j i))) := by
          congr 1; funext j; congr 1; funext i; exact hanti i j
      _ = -(finSum (fun j => finSum (fun i => g j i))) := by
          rw [← finSum_neg_V]
          congr 1; funext j; exact finSum_neg_V (fun i => g j i)
  conv => lhs; rhs; rw [hswap]
  exact Vec3.add_neg_cancel _

end FinSumVec3

/-! ## 4. N-Particle 3D Velocity-Verlet Integrator

Mirrors `crates/soil_verlet/src/lib.rs`:
- `initial_integration`: half-step velocity kick (`v += (dt/2) * a(x)`), then full-step position drift (`x += dt * v_half`).
- `final_integration`: completing half-step velocity kick (`v += (dt/2) * a(x_new)`).
-/

/-- Spatial configuration of `n` particles in 3D. -/
abbrev Config (n : Nat) (R : Type u) := Fin n → Vec3 R

/-- Phase-space state `(x, v)` of `n` particles in 3D. -/
@[ext]
structure PhaseState (n : Nat) (R : Type u) where
  pos : Config n R
  vel : Config n R

/-- Acceleration field `a : Config n R → Fin n → Vec3 R`. -/
abbrev AccelField (n : Nat) (R : Type u) := Config n R → Fin n → Vec3 R

section VelocityVerlet

variable {R : Type u} [ScalarRing R] {n : Nat}

/-- Half-step velocity kick: `v_i ↦ v_i + (dt / 2) · a(x)_i`, `x` unchanged. -/
def kickHalf (a : AccelField n R) (dt : R) (s : PhaseState n R) : PhaseState n R where
  pos := s.pos
  vel := fun i => s.vel i + Vec3.smul (ScalarRing.half * dt) (a s.pos i)

/-- Full-step position drift: `x_i ↦ x_i + dt · v_i`, `v` unchanged. -/
def drift (dt : R) (s : PhaseState n R) : PhaseState n R where
  pos := fun i => s.pos i + Vec3.smul dt (s.vel i)
  vel := s.vel

/-- First half of Velocity-Verlet (`initial_integration` in `crates/soil_verlet/src/lib.rs`):
    half-kick followed by full-step position drift. -/
def initialIntegration (a : AccelField n R) (dt : R) (s : PhaseState n R) : PhaseState n R :=
  drift dt (kickHalf a dt s)

/-- Second half of Velocity-Verlet (`final_integration` in `crates/soil_verlet/src/lib.rs`):
    completing half-kick using forces at the updated positions. -/
def finalIntegration (a : AccelField n R) (dt : R) (s : PhaseState n R) : PhaseState n R :=
  kickHalf a dt s

/-- One full Velocity-Verlet step: `kickHalf ∘ drift ∘ kickHalf`. -/
def verletStep (a : AccelField n R) (dt : R) (s : PhaseState n R) : PhaseState n R :=
  finalIntegration a dt (initialIntegration a dt s)

/-- `k`-step iterate of Velocity-Verlet. -/
def verletIterate (a : AccelField n R) (dt : R) : Nat → PhaseState n R → PhaseState n R
  | 0, s => s
  | k + 1, s => verletStep a dt (verletIterate a dt k s)

/-- Time-reversal involution on phase space: `(x, v) ↦ (x, -v)`. -/
def reverseVel (s : PhaseState n R) : PhaseState n R where
  pos := s.pos
  vel := fun i => -(s.vel i)

theorem reverseVel_involutive (s : PhaseState n R) : reverseVel (reverseVel s) = s := by
  apply PhaseState.ext
  · rfl
  · funext i; exact Vec3.neg_neg (s.vel i)

/-! ### Theorem 1: Exact Time-Reversibility -/

theorem kickHalf_neg_cancel (a : AccelField n R) (dt : R) (s : PhaseState n R) :
    kickHalf a (-dt) (kickHalf a dt s) = s := by
  apply PhaseState.ext
  · rfl
  · funext i
    show (s.vel i + Vec3.smul (ScalarRing.half * dt) (a s.pos i)) +
         Vec3.smul (ScalarRing.half * (-dt)) (a s.pos i) = s.vel i
    rw [mul_neg, Vec3.neg_smul, Vec3.add_assoc, Vec3.add_neg_cancel, Vec3.add_zero]

theorem drift_neg_cancel (dt : R) (s : PhaseState n R) :
    drift (-dt) (drift dt s) = s := by
  apply PhaseState.ext
  · funext i
    show (s.pos i + Vec3.smul dt (s.vel i)) + Vec3.smul (-dt) (s.vel i) = s.pos i
    rw [Vec3.neg_smul, Vec3.add_assoc, Vec3.add_neg_cancel, Vec3.add_zero]
  · rfl

/-- **Exact time-reversibility (negative-timestep form)**: stepping forward by `+dt`
    and then backward by `-dt` recovers the exact initial state `(x, v)`. -/
theorem verletStep_time_reversible (a : AccelField n R) (dt : R) (s : PhaseState n R) :
    verletStep a (-dt) (verletStep a dt s) = s := by
  unfold verletStep finalIntegration initialIntegration
  rw [kickHalf_neg_cancel, drift_neg_cancel, kickHalf_neg_cancel]

/-- **Multi-step time-reversibility**: stepping forward `k` times by `+dt` and then
    backward `k` times by `-dt` recovers the exact initial state `(x, v)`. -/
theorem verletIterate_time_reversible (a : AccelField n R) (dt : R) (k : Nat) (s : PhaseState n R) :
    verletIterate a (-dt) k (verletIterate a dt k s) = s := by
  induction k generalizing s with
  | zero => rfl
  | succ k ih =>
    have hstep : ∀ m (t : PhaseState n R),
        verletIterate a (-dt) (m + 1) t =
        verletIterate a (-dt) m (verletStep a (-dt) t) := by
      intro m
      induction m with
      | zero => intro t; rfl
      | succ m ihm =>
        intro t
        show verletStep a (-dt) (verletIterate a (-dt) (m + 1) t) =
             verletStep a (-dt) (verletIterate a (-dt) m (verletStep a (-dt) t))
        rw [ihm t]
    rw [hstep k, verletIterate, verletStep_time_reversible, ih]

theorem kickHalf_conj_reverseVel (a : AccelField n R) (dt : R) (s : PhaseState n R) :
    reverseVel (kickHalf a dt (reverseVel s)) = kickHalf a (-dt) s := by
  apply PhaseState.ext
  · rfl
  · funext i
    show -(-(s.vel i) + Vec3.smul (ScalarRing.half * dt) (a s.pos i)) =
         s.vel i + Vec3.smul (ScalarRing.half * (-dt)) (a s.pos i)
    rw [Vec3.neg_add, Vec3.neg_neg, mul_neg, Vec3.neg_smul]

theorem drift_conj_reverseVel (dt : R) (s : PhaseState n R) :
    reverseVel (drift dt (reverseVel s)) = drift (-dt) s := by
  apply PhaseState.ext
  · funext i
    show s.pos i + Vec3.smul dt (-(s.vel i)) = s.pos i + Vec3.smul (-dt) (s.vel i)
    rw [Vec3.smul_neg, Vec3.neg_smul]
  · funext i
    show -(-(s.vel i)) = s.vel i
    exact Vec3.neg_neg _

theorem verletStep_conj_reverseVel (a : AccelField n R) (dt : R) (s : PhaseState n R) :
    reverseVel (verletStep a dt (reverseVel s)) = verletStep a (-dt) s := by
  unfold verletStep finalIntegration initialIntegration
  calc reverseVel (kickHalf a dt (drift dt (kickHalf a dt (reverseVel s))))
      = reverseVel (kickHalf a dt (reverseVel (reverseVel (drift dt (reverseVel (reverseVel (kickHalf a dt (reverseVel s)))))))) := by
          rw [reverseVel_involutive, reverseVel_involutive]
    _ = kickHalf a (-dt) (drift (-dt) (kickHalf a (-dt) s)) := by
          rw [kickHalf_conj_reverseVel, drift_conj_reverseVel, kickHalf_conj_reverseVel]

/-- **Exact time-reversibility (velocity-reversal form)**: stepping forward by `+dt`,
    negating velocities, stepping forward by `+dt`, and negating velocities returns the
    exact initial state `(x, v)`. -/
theorem verletStep_vel_reversal (a : AccelField n R) (dt : R) (s : PhaseState n R) :
    reverseVel (verletStep a dt (reverseVel (verletStep a dt s))) = s := by
  rw [verletStep_conj_reverseVel, verletStep_time_reversible]

theorem verletIterate_conj_reverseVel (a : AccelField n R) (dt : R) (k : Nat) (s : PhaseState n R) :
    reverseVel (verletIterate a dt k (reverseVel s)) = verletIterate a (-dt) k s := by
  induction k generalizing s with
  | zero => exact reverseVel_involutive s
  | succ k ih =>
    simp only [verletIterate]
    rw [← reverseVel_involutive (verletIterate a dt k (reverseVel s)),
        verletStep_conj_reverseVel, ih]

/-- **Multi-step velocity-reversal**: stepping `k` times by `+dt`, negating velocities,
    stepping `k` times by `+dt`, and negating velocities returns the exact initial state. -/
theorem verletIterate_vel_reversal (a : AccelField n R) (dt : R) (k : Nat) (s : PhaseState n R) :
    reverseVel (verletIterate a dt k (reverseVel (verletIterate a dt k s))) = s := by
  rw [verletIterate_conj_reverseVel, verletIterate_time_reversible]

end VelocityVerlet

/-! ## 5. Exact Linear & Angular Momentum Conservation -/

section MomentumConservation

variable {R : Type u} [ScalarRing R] {n : Nat}

/-- Pairwise force `F_{ij}(x)` exerted by particle `j` on particle `i`. -/
abbrev PairForce (n : Nat) (R : Type u) := Config n R → Fin n → Fin n → Vec3 R

/-- Net force on particle `i`: `F_i(x) = ∑_j F_{ij}(x)`. -/
def netForce (pairF : PairForce n R) (x : Config n R) (i : Fin n) : Vec3 R :=
  finSum (fun j => pairF x i j)

/-- Acceleration field `a_i(x) = m_i⁻¹ · F_i(x)`. -/
def accelOfForce (invMass : Fin n → R) (F : Config n R → Fin n → Vec3 R) : AccelField n R :=
  fun x i => Vec3.smul (invMass i) (F x i)

/-- Total linear momentum `P = ∑_i m_i v_i`. -/
def totalLinearMomentum (mass : Fin n → R) (s : PhaseState n R) : Vec3 R :=
  finSum (fun i => Vec3.smul (mass i) (s.vel i))

/-- Total angular momentum `L = ∑_i x_i × (m_i v_i)`. -/
def totalAngularMomentum (mass : Fin n → R) (s : PhaseState n R) : Vec3 R :=
  finSum (fun i => Vec3.cross (s.pos i) (Vec3.smul (mass i) (s.vel i)))

/-- Newton's third law: `F_{ij}(x) = -F_{ji}(x)` for all configurations `x` and pairs `(i, j)`. -/
def NewtonThirdLaw (pairF : PairForce n R) : Prop :=
  ∀ x i j, pairF x i j = -(pairF x j i)

/-- Central pairwise force: `(x_i - x_j) × F_{ij}(x) = 0` for all `x, i, j`. -/
def CentralForce (pairF : PairForce n R) : Prop :=
  ∀ x i j, Vec3.cross (x i - x j) (pairF x i j) = 0

/-- Under Newton's third law, the sum of all net forces vanishes: `∑_i F_i(x) = 0`. -/
theorem netForce_sum_zero {pairF : PairForce n R} (h3 : NewtonThirdLaw pairF) (x : Config n R) :
    finSum (fun i => netForce pairF x i) = 0 :=
  finSum_antisymm_eq_zero (pairF x) (h3 x)

/-- Under Newton's third law and central forces, total internal torque vanishes:
    `∑_i x_i × F_i(x) = 0`. -/
theorem totalTorque_zero {pairF : PairForce n R}
    (h3 : NewtonThirdLaw pairF) (hcent : CentralForce pairF) (x : Config n R) :
    finSum (fun i => Vec3.cross (x i) (netForce pairF x i)) = 0 := by
  have hrew : finSum (fun i => Vec3.cross (x i) (netForce pairF x i)) =
              finSum (fun i => finSum (fun j => Vec3.cross (x i) (pairF x i j))) := by
    congr 1; funext i; exact finSum_cross_left (x i) (fun j => pairF x i j)
  rw [hrew]
  apply Vec3.eq_zero_of_add_self_eq_zero
  have hswap :
      finSum (fun i => finSum (fun j => Vec3.cross (x i) (pairF x i j))) =
      finSum (fun i => finSum (fun j => -(Vec3.cross (x j) (pairF x i j)))) := by
    calc finSum (fun i => finSum (fun j => Vec3.cross (x i) (pairF x i j)))
        = finSum (fun j => finSum (fun i => Vec3.cross (x i) (pairF x i j))) :=
            finSum_comm_V _
      _ = finSum (fun i => finSum (fun j => Vec3.cross (x j) (pairF x j i))) := rfl
      _ = finSum (fun i => finSum (fun j => -(Vec3.cross (x j) (pairF x i j)))) := by
            congr 1; funext i; congr 1; funext j
            rw [h3 x j i, Vec3.cross_neg_right]
  conv => lhs; rhs; rw [hswap]
  rw [← finSum_add_V]
  have hinner :
      (fun i => finSum (fun j => Vec3.cross (x i) (pairF x i j)) +
                finSum (fun j => -(Vec3.cross (x j) (pairF x i j)))) =
      (fun _ => (0 : Vec3 R)) := by
    funext i
    rw [← finSum_add_V]
    have hterm : (fun j => Vec3.cross (x i) (pairF x i j) + -(Vec3.cross (x j) (pairF x i j))) =
                 (fun _ => (0 : Vec3 R)) := by
      funext j
      rw [← Vec3.sub_eq_add_neg, ← Vec3.cross_sub_left, hcent x i j]
    rw [hterm, finSum_zero_V]
  rw [hinner, finSum_zero_V]

/-! ### Theorem 3: Exact Total Linear Momentum Conservation -/

theorem totalLinearMomentum_kickHalf
    (mass invMass : Fin n → R) (hinv : ∀ i, mass i * invMass i = 1)
    {pairF : PairForce n R} (h3 : NewtonThirdLaw pairF)
    (dt : R) (s : PhaseState n R) :
    totalLinearMomentum mass (kickHalf (accelOfForce invMass (netForce pairF)) dt s) =
    totalLinearMomentum mass s := by
  unfold totalLinearMomentum kickHalf accelOfForce
  dsimp only
  have hterm :
      (fun i => Vec3.smul (mass i)
        (s.vel i + Vec3.smul (ScalarRing.half * dt) (Vec3.smul (invMass i) (netForce pairF s.pos i)))) =
      (fun i => Vec3.smul (mass i) (s.vel i) +
        Vec3.smul (ScalarRing.half * dt) (netForce pairF s.pos i)) := by
    funext i
    rw [Vec3.smul_add, Vec3.smul_smul, Vec3.smul_smul,
        mul_right_comm (mass i) (ScalarRing.half * dt) (invMass i),
        hinv i, ScalarRing.one_mul]
  rw [hterm, finSum_add_V, finSum_smul_V, netForce_sum_zero h3 s.pos,
      Vec3.smul_zero, Vec3.add_zero]

theorem totalLinearMomentum_drift (mass : Fin n → R) (dt : R) (s : PhaseState n R) :
    totalLinearMomentum mass (drift dt s) = totalLinearMomentum mass s := rfl

/-- **Exact total linear momentum conservation (single step)**: for any pairwise force
    satisfying Newton's third law, `∑_i m_i v_i` is exactly conserved across a Velocity-Verlet step. -/
theorem totalLinearMomentum_verletStep
    (mass invMass : Fin n → R) (hinv : ∀ i, mass i * invMass i = 1)
    {pairF : PairForce n R} (h3 : NewtonThirdLaw pairF)
    (dt : R) (s : PhaseState n R) :
    totalLinearMomentum mass (verletStep (accelOfForce invMass (netForce pairF)) dt s) =
    totalLinearMomentum mass s := by
  unfold verletStep finalIntegration initialIntegration
  rw [totalLinearMomentum_kickHalf mass invMass hinv h3,
      totalLinearMomentum_drift,
      totalLinearMomentum_kickHalf mass invMass hinv h3]

/-- **Exact total linear momentum conservation (`k` steps)**: by induction, `∑_i m_i v_i`
    is conserved across arbitrary `k` Velocity-Verlet steps. -/
theorem totalLinearMomentum_verletIterate
    (mass invMass : Fin n → R) (hinv : ∀ i, mass i * invMass i = 1)
    {pairF : PairForce n R} (h3 : NewtonThirdLaw pairF)
    (dt : R) (k : Nat) (s : PhaseState n R) :
    totalLinearMomentum mass (verletIterate (accelOfForce invMass (netForce pairF)) dt k s) =
    totalLinearMomentum mass s := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [verletIterate]
    rw [totalLinearMomentum_verletStep mass invMass hinv h3, ih]

/-! ### Theorem 4: Exact Total Angular Momentum Conservation -/

theorem totalAngularMomentum_kickHalf
    (mass invMass : Fin n → R) (hinv : ∀ i, mass i * invMass i = 1)
    {pairF : PairForce n R} (h3 : NewtonThirdLaw pairF) (hcent : CentralForce pairF)
    (dt : R) (s : PhaseState n R) :
    totalAngularMomentum mass (kickHalf (accelOfForce invMass (netForce pairF)) dt s) =
    totalAngularMomentum mass s := by
  unfold totalAngularMomentum kickHalf accelOfForce
  dsimp only
  have hterm :
      (fun i => Vec3.cross (s.pos i) (Vec3.smul (mass i)
        (s.vel i + Vec3.smul (ScalarRing.half * dt) (Vec3.smul (invMass i) (netForce pairF s.pos i))))) =
      (fun i => Vec3.cross (s.pos i) (Vec3.smul (mass i) (s.vel i)) +
        Vec3.smul (ScalarRing.half * dt) (Vec3.cross (s.pos i) (netForce pairF s.pos i))) := by
    funext i
    rw [Vec3.smul_add, Vec3.smul_smul, Vec3.smul_smul,
        mul_right_comm (mass i) (ScalarRing.half * dt) (invMass i),
        hinv i, ScalarRing.one_mul, Vec3.cross_add_right,
        Vec3.cross_smul_right (ScalarRing.half * dt)]
  rw [hterm, finSum_add_V, finSum_smul_V, totalTorque_zero h3 hcent s.pos,
      Vec3.smul_zero, Vec3.add_zero]

theorem totalAngularMomentum_drift (mass : Fin n → R) (dt : R) (s : PhaseState n R) :
    totalAngularMomentum mass (drift dt s) = totalAngularMomentum mass s := by
  unfold totalAngularMomentum drift
  dsimp only
  congr 1; funext i
  rw [Vec3.cross_add_left, Vec3.cross_smul_left,
      Vec3.cross_smul_right (mass i) (s.vel i) (s.vel i),
      Vec3.cross_self, Vec3.smul_zero, Vec3.smul_zero, Vec3.add_zero]

/-- **Exact total angular momentum conservation (single step)**: for any central pairwise
    force satisfying Newton's third law, `∑_i x_i × (m_i v_i)` is exactly conserved across
    every Velocity-Verlet step. -/
theorem totalAngularMomentum_verletStep
    (mass invMass : Fin n → R) (hinv : ∀ i, mass i * invMass i = 1)
    {pairF : PairForce n R} (h3 : NewtonThirdLaw pairF) (hcent : CentralForce pairF)
    (dt : R) (s : PhaseState n R) :
    totalAngularMomentum mass (verletStep (accelOfForce invMass (netForce pairF)) dt s) =
    totalAngularMomentum mass s := by
  unfold verletStep finalIntegration initialIntegration
  rw [totalAngularMomentum_kickHalf mass invMass hinv h3 hcent,
      totalAngularMomentum_drift,
      totalAngularMomentum_kickHalf mass invMass hinv h3 hcent]

/-- **Exact total angular momentum conservation (`k` steps)**: by induction,
    `∑_i x_i × (m_i v_i)` is conserved across arbitrary `k` Velocity-Verlet steps. -/
theorem totalAngularMomentum_verletIterate
    (mass invMass : Fin n → R) (hinv : ∀ i, mass i * invMass i = 1)
    {pairF : PairForce n R} (h3 : NewtonThirdLaw pairF) (hcent : CentralForce pairF)
    (dt : R) (k : Nat) (s : PhaseState n R) :
    totalAngularMomentum mass (verletIterate (accelOfForce invMass (netForce pairF)) dt k s) =
    totalAngularMomentum mass s := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [verletIterate]
    rw [totalAngularMomentum_verletStep mass invMass hinv h3 hcent, ih]

end MomentumConservation

/-! ## 6. Exact Symplectic 2-Form & Liouville Volume Preservation (`det J = 1`)

### Part A: Canonical Symplectic 2-Form `ω(u, w)` on `6N`-Dimensional Phase Space

In canonical coordinates `(q, p)` with `q_i = x_i`, `p_i = m_i v_i`, a tangent vector
is `u = (δq, δp)` and the canonical symplectic 2-form is:
```text
  ω(u, w) = ∑_{i=1}^n (δq_i · δp'_i − δp_i · δq'_i).
```
For any conservative force `F = -∇V` (whose Jacobian `DF_q` is symmetric), each of the
three Velocity-Verlet tangent shear maps `(kickTangent, driftTangent, kickTangent)`
preserves `ω`, and therefore so does their composition and any `k`-step iterate.

### Part B: Exact Phase-Space Volume Preservation (`det J = 1`)

For any `m`-DOF system (in particular `m = 3n`, phase space dimension `2m = 6n`),
the Jacobian matrices of the three shear maps have block-triangular form:
```text
  J_kick(A)  = [ I_m  0 ]     J_drift(B) = [ I_m  B ]
               [  A  I_m ]                 [  0  I_m ]
```
We prove that for **any** normalized alternating multilinear volume form `Ω : Mat (m + m) R → R`
(the axiomatic characterization of the determinant `det`), left-multiplication by `J_kick(A)`
or `J_drift(B)` preserves `Ω(M)`. Consequently:
- `det(J_kick) = 1`, `det(J_drift) = 1`,
- `det(J_verlet) = det(J_kick(A₁) · J_drift(B) · J_kick(A₀)) = 1`,
- and by induction, `det(J_verlet^k) = 1` across arbitrary `k` steps (Liouville volume conservation).

We also exhibit the explicit `2 × 2` determinant `det2` as a `VolumeForm 2 R`.
-/

section SymplecticForm

variable {R : Type u} [ScalarRing R] {n : Nat}

/-- Tangent vector `(δq, δp)` to the `6n`-dimensional canonical phase space. -/
@[ext]
structure PhaseTangent (n : Nat) (R : Type u) where
  dq : Config n R
  dp : Config n R

/-- Canonical symplectic 2-form `ω(u, w) = ∑_i (δq_i · δp'_i - δp_i · δq'_i)`. -/
def omega (u w : PhaseTangent n R) : R :=
  finSum (fun i => Vec3.dot (u.dq i) (w.dp i) - Vec3.dot (u.dp i) (w.dq i))

theorem omega_antisymm (u w : PhaseTangent n R) : omega u w = -(omega w u) := by
  unfold omega
  have h : ∀ {k : Nat} (f : Fin k → R), finSum (fun i => -(f i)) = -(finSum f) := by
    intro k
    induction k with
    | zero => intro _; simp only [finSum, neg_zero]
    | succ k ih =>
      intro f
      simp only [finSum]
      rw [ih (fun i => f i.castSucc), neg_add]
  rw [← h]
  apply finSum_congr_R
  intro i
  rw [neg_sub, Vec3.dot_comm (w.dp i) (u.dq i), Vec3.dot_comm (w.dq i) (u.dp i)]

theorem omega_self (u : PhaseTangent n R) : omega u u = 0 := by
  unfold omega
  have h : (fun i => Vec3.dot (u.dq i) (u.dp i) - Vec3.dot (u.dp i) (u.dq i)) =
           (fun _ => (0 : R)) := by
    funext i
    rw [Vec3.dot_comm (u.dp i) (u.dq i), sub_self]
  rw [h, finSum_zero_R]

/-- Symmetry of the linearized force operator `DF_q : Config n R → Config n R`
    (guaranteed for any conservative force `F = -∇V`, where `DF_q = -∇²V`). -/
def IsSymmetricJacobian (dF : Config n R → Config n R) : Prop :=
  ∀ dq dq' : Config n R,
    finSum (fun i => Vec3.dot (dq i) (dF dq' i)) =
    finSum (fun i => Vec3.dot (dF dq i) (dq' i))

/-- Tangent map (differential) of the half-kick shear `K_{dt/2}(q, p) = (q, p + (dt/2) F(q))`. -/
def kickTangent (dF : Config n R → Config n R) (dt : R) (u : PhaseTangent n R) :
    PhaseTangent n R where
  dq := u.dq
  dp := fun i => u.dp i + Vec3.smul (ScalarRing.half * dt) (dF u.dq i)

/-- Tangent map (differential) of the drift shear `D_{dt}(q, p) = (q + dt M⁻¹ p, p)`. -/
def driftTangent (invMass : Fin n → R) (dt : R) (u : PhaseTangent n R) :
    PhaseTangent n R where
  dq := fun i => u.dq i + Vec3.smul (dt * invMass i) (u.dp i)
  dp := u.dp

/-- Tangent map (differential) of one full Velocity-Verlet step `K_{dt/2} ∘ D_{dt} ∘ K_{dt/2}`. -/
def verletTangent (dF₀ dF₁ : Config n R → Config n R) (invMass : Fin n → R) (dt : R)
    (u : PhaseTangent n R) : PhaseTangent n R :=
  kickTangent dF₁ dt (driftTangent invMass dt (kickTangent dF₀ dt u))

/-- The half-kick shear preserves `ω` whenever the force Jacobian `dF` is symmetric. -/
theorem omega_kickTangent {dF : Config n R → Config n R} (hsym : IsSymmetricJacobian dF)
    (dt : R) (u w : PhaseTangent n R) :
    omega (kickTangent dF dt u) (kickTangent dF dt w) = omega u w := by
  unfold omega kickTangent
  dsimp only
  have hexpand :
      (fun i => Vec3.dot (u.dq i) (w.dp i + Vec3.smul (ScalarRing.half * dt) (dF w.dq i)) -
                Vec3.dot (u.dp i + Vec3.smul (ScalarRing.half * dt) (dF u.dq i)) (w.dq i)) =
      (fun i => (Vec3.dot (u.dq i) (w.dp i) - Vec3.dot (u.dp i) (w.dq i)) +
                (ScalarRing.half * dt) *
                  (Vec3.dot (u.dq i) (dF w.dq i) - Vec3.dot (dF u.dq i) (w.dq i))) := by
    funext i
    rw [Vec3.dot_add_right, Vec3.dot_smul_right, Vec3.dot_add_left, Vec3.dot_smul_left,
        mul_sub, sub_eq_add_neg, neg_add, sub_eq_add_neg, sub_eq_add_neg,
        ScalarRing.add_assoc, add_left_comm ((ScalarRing.half * dt) * Vec3.dot (u.dq i) (dF w.dq i)),
        ← ScalarRing.add_assoc]
  rw [hexpand, finSum_add_R, finSum_mul_left,
      finSum_sub_R (fun i => Vec3.dot (u.dq i) (dF w.dq i)),
      hsym u.dq w.dq, sub_self, mul_zero, add_zero]

/-- The drift shear preserves `ω` unconditionally (for any `invMass`, including pinned particles). -/
theorem omega_driftTangent (invMass : Fin n → R) (dt : R) (u w : PhaseTangent n R) :
    omega (driftTangent invMass dt u) (driftTangent invMass dt w) = omega u w := by
  unfold omega driftTangent
  dsimp only
  apply finSum_congr_R
  intro i
  rw [Vec3.dot_add_left, Vec3.dot_smul_left, Vec3.dot_add_right, Vec3.dot_smul_right,
      Vec3.dot_comm (u.dp i) (w.dp i),
      sub_eq_add_neg, neg_add, sub_eq_add_neg,
      ScalarRing.add_assoc (Vec3.dot (u.dq i) (w.dp i)),
      add_left_comm ((dt * invMass i) * Vec3.dot (w.dp i) (u.dp i)) (-(Vec3.dot (u.dp i) (w.dq i))),
      ScalarRing.add_neg_cancel, add_zero]

/-- **Theorem 2a (Exact Symplecticity, single step)**: composing the three Velocity-Verlet
    shear tangent maps `(kickHalf, drift, kickHalf)` preserves the canonical symplectic 2-form `ω`. -/
theorem omega_verletTangent {dF₀ dF₁ : Config n R → Config n R}
    (h0 : IsSymmetricJacobian dF₀) (h1 : IsSymmetricJacobian dF₁)
    (invMass : Fin n → R) (dt : R) (u w : PhaseTangent n R) :
    omega (verletTangent dF₀ dF₁ invMass dt u) (verletTangent dF₀ dF₁ invMass dt w) =
    omega u w := by
  unfold verletTangent
  rw [omega_kickTangent h1, omega_driftTangent, omega_kickTangent h0]

/-- `k`-step composition of Velocity-Verlet tangent maps along a trajectory with force Jacobians
    `dF t` at step `t`. -/
def verletTangentIterate (dF : Nat → Config n R → Config n R) (invMass : Fin n → R) (dt : R) :
    Nat → PhaseTangent n R → PhaseTangent n R
  | 0, u => u
  | k + 1, u => verletTangent (dF k) (dF (k + 1)) invMass dt (verletTangentIterate dF invMass dt k u)

/-- **Exact Symplecticity (`k` steps)**: arbitrary `k`-step compositions of Velocity-Verlet
    tangent maps preserve the canonical symplectic 2-form `ω`. -/
theorem omega_verletTangentIterate (dF : Nat → Config n R → Config n R)
    (hsym : ∀ t, IsSymmetricJacobian (dF t))
    (invMass : Fin n → R) (dt : R) (k : Nat) (u w : PhaseTangent n R) :
    omega (verletTangentIterate dF invMass dt k u) (verletTangentIterate dF invMass dt k w) =
    omega u w := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [verletTangentIterate]
    rw [omega_verletTangent (hsym k) (hsym (k + 1)), ih]

end SymplecticForm

section VolumePreservation

variable {R : Type u} [ScalarRing R]

/-- A `d × d` matrix over `R`, stored in row-major form `row → col → R`. -/
abbrev Mat (d : Nat) (R : Type u) := Fin d → Fin d → R

/-- Row vector of length `d` over `R`. -/
abbrev Row (d : Nat) (R : Type u) := Fin d → R

/-- Zero row vector. -/
def rowZero {d : Nat} : Row d R := fun _ => 0

/-- Componentwise addition of row vectors. -/
def rowAdd {d : Nat} (r₁ r₂ : Row d R) : Row d R := fun j => r₁ j + r₂ j

/-- Scalar multiplication of a row vector. -/
def rowSmul {d : Nat} (c : R) (r : Row d R) : Row d R := fun j => c * r j

/-- Finite sum of `k` row vectors. -/
def rowFinSum {d : Nat} : {k : Nat} → (Fin k → Row d R) → Row d R
  | 0, _ => rowZero
  | _ + 1, f => rowAdd (rowFinSum (fun i => f i.castSucc)) (f (Fin.last _))

theorem rowAdd_zero {d : Nat} (r : Row d R) : rowAdd r rowZero = r := by
  funext j; exact add_zero (r j)

theorem rowAdd_assoc {d : Nat} (r₁ r₂ r₃ : Row d R) :
    rowAdd (rowAdd r₁ r₂) r₃ = rowAdd r₁ (rowAdd r₂ r₃) := by
  funext j; exact ScalarRing.add_assoc (r₁ j) (r₂ j) (r₃ j)

theorem rowFinSum_eval {d k : Nat} (f : Fin k → Row d R) (j : Fin d) :
    rowFinSum f j = finSum (fun i => f i j) := by
  induction k with
  | zero => rfl
  | succ k ih =>
    show rowFinSum (fun i => f i.castSucc) j + f (Fin.last k) j =
         finSum (fun i => f i.castSucc j) + f (Fin.last k) j
    rw [ih (fun i => f i.castSucc)]

/-- Identity `d × d` matrix. -/
def idMat {d : Nat} : Mat d R := fun i j => if i = j then 1 else 0

/-- Standard matrix multiplication `(A * B)_{ij} = ∑_k A_{ik} B_{kj}`. -/
def matMul {d : Nat} (A B : Mat d R) : Mat d R :=
  fun i j => finSum (fun k => A i k * B k j)

/-- Replace row `p` of matrix `M` with row vector `r`. -/
def replaceRow {d : Nat} (M : Mat d R) (p : Fin d) (r : Row d R) : Mat d R :=
  fun i => if i = p then r else M i

omit [ScalarRing R] in
theorem replaceRow_self {d : Nat} (M : Mat d R) (p : Fin d) :
    replaceRow M p (M p) = M := by
  funext i
  unfold replaceRow
  split
  · next h => subst h; rfl
  · rfl

omit [ScalarRing R] in
theorem replaceRow_overwrite {d : Nat} (M : Mat d R) (p : Fin d) (r₁ r₂ : Row d R) :
    replaceRow (replaceRow M p r₁) p r₂ = replaceRow M p r₂ := by
  funext i
  unfold replaceRow
  split <;> rfl

/-- Elementary row shear `E_{p,q}(c) · M`: adds `c` times row `q` to row `p`. -/
def elemShear {d : Nat} (p q : Fin d) (c : R) (M : Mat d R) : Mat d R :=
  replaceRow M p (rowAdd (M p) (rowSmul c (M q)))

/-- Axiomatic normalized alternating multilinear volume form (determinant `det : Mat d R → R`). -/
structure VolumeForm (d : Nat) (R : Type u) [ScalarRing R] where
  eval : Mat d R → R
  map_add_row : ∀ (M : Mat d R) (p : Fin d) (r₁ r₂ : Row d R),
    eval (replaceRow M p (rowAdd r₁ r₂)) = eval (replaceRow M p r₁) + eval (replaceRow M p r₂)
  map_smul_row : ∀ (M : Mat d R) (p : Fin d) (c : R) (r : Row d R),
    eval (replaceRow M p (rowSmul c r)) = c * eval (replaceRow M p r)
  map_eq_rows : ∀ (M : Mat d R) (p q : Fin d), p ≠ q → M p = M q → eval M = 0
  map_id : eval idMat = 1

/-- Every elementary row shear `E_{p,q}(c)` (`p ≠ q`) preserves the volume form `Ω`. -/
theorem VolumeForm.eval_elemShear {d : Nat} (Ω : VolumeForm d R)
    {p q : Fin d} (hne : p ≠ q) (c : R) (M : Mat d R) :
    Ω.eval (elemShear p q c M) = Ω.eval M := by
  unfold elemShear
  rw [Ω.map_add_row, Ω.map_smul_row, replaceRow_self]
  have hzero : Ω.eval (replaceRow M p (M q)) = 0 := by
    apply Ω.map_eq_rows _ p q hne
    simp only [replaceRow, ↓reduceIte, hne.symm]
  rw [hzero, mul_zero, add_zero]

/-- Adding any linear combination of other rows `idx j` (`p ≠ idx j`) to row `p` preserves `Ω`. -/
theorem VolumeForm.eval_add_finSum_rows {d : Nat} (Ω : VolumeForm d R)
    (M : Mat d R) (p : Fin d) {k : Nat} (idx : Fin k → Fin d) (hne : ∀ j, p ≠ idx j)
    (coeffs : Fin k → R) :
    Ω.eval (replaceRow M p (rowAdd (M p) (rowFinSum (fun j => rowSmul (coeffs j) (M (idx j)))))) =
    Ω.eval M := by
  induction k with
  | zero =>
    simp only [rowFinSum, rowAdd_zero, replaceRow_self]
  | succ k ih =>
    simp only [rowFinSum]
    rw [← rowAdd_assoc, Ω.map_add_row, Ω.map_smul_row]
    have hzero : Ω.eval (replaceRow M p (M (idx (Fin.last k)))) = 0 := by
      apply Ω.map_eq_rows _ p (idx (Fin.last k)) (hne (Fin.last k))
      simp only [replaceRow, ↓reduceIte, (hne (Fin.last k)).symm]
    rw [hzero, mul_zero, add_zero]
    exact ih (fun j => idx j.castSucc) (fun j => hne j.castSucc) (fun j => coeffs j.castSucc)

/-- Top-block index `i ↦ i` inside `Fin (m + m)`. -/
def topIdx {m : Nat} (i : Fin m) : Fin (m + m) :=
  ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right m m)⟩

/-- Bottom-block index `i ↦ m + i` inside `Fin (m + m)`. -/
def botIdx {m : Nat} (i : Fin m) : Fin (m + m) :=
  ⟨m + i.val, Nat.add_lt_add_left i.isLt m⟩

theorem topIdx_ne_botIdx {m : Nat} (i j : Fin m) : topIdx i ≠ botIdx j := by
  intro h
  have hval : i.val = m + j.val := congrArg Fin.val h
  omega

theorem botIdx_ne_topIdx {m : Nat} (i j : Fin m) : botIdx i ≠ topIdx j :=
  (topIdx_ne_botIdx j i).symm

/-- Helper: split a `finSum` over `Fin (m + m)` into top half (`0..m-1`) plus bottom half (`m..2m-1`). -/
theorem finSum_add_split {m : Nat} (f : Fin (m + m) → R) :
    finSum f = finSum (fun i : Fin m => f (topIdx i)) + finSum (fun i : Fin m => f (botIdx i)) := by
  have hgen : ∀ (k : Nat) (g : Fin (m + k) → R),
      finSum g =
      finSum (fun i : Fin m => g ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right m k)⟩) +
      finSum (fun i : Fin k => g ⟨m + i.val, Nat.add_lt_add_left i.isLt m⟩) := by
    intro k
    induction k with
    | zero =>
      intro g
      simp only [finSum, add_zero]
      rfl
    | succ k ih =>
      intro g
      show finSum (fun i : Fin (m + k) => g i.castSucc) + g (Fin.last (m + k)) = _
      rw [ih (fun i => g i.castSucc)]
      rw [ScalarRing.add_assoc]
      rfl
  exact hgen m f

/-- Kronecker-delta sum: `∑_k (if i = k then 1 else 0) * f k = f i`. -/
theorem finSum_ite_eq_mul {m : Nat} (i : Fin m) (f : Fin m → R) :
    finSum (fun k : Fin m => (if i = k then (1 : R) else 0) * f k) = f i := by
  induction m with
  | zero => exact Fin.elim0 i
  | succ m ih =>
    simp only [finSum]
    by_cases hlast : i = Fin.last m
    · subst hlast
      have hcast : (fun k : Fin m => (if Fin.last m = k.castSucc then (1 : R) else 0) * f k.castSucc) =
                   (fun _ => (0 : R)) := by
        funext k
        have hne : Fin.last m ≠ k.castSucc := by
          intro h; have := congrArg Fin.val h; simp [Fin.last] at this; omega
        simp only [hne, ↓reduceIte, zero_mul]
      rw [hcast, finSum_zero_R, ScalarRing.zero_add]
      simp only [↓reduceIte, ScalarRing.one_mul]
    · have hlt : i.val < m := by
        have := i.isLt
        have hne : i.val ≠ m := fun h => hlast (Fin.ext h)
        omega
      let i' : Fin m := ⟨i.val, hlt⟩
      have hi : i = i'.castSucc := Fin.ext rfl
      simp only [hlast, ↓reduceIte, zero_mul, add_zero]
      have hcast : (fun k : Fin m => (if i = k.castSucc then (1 : R) else 0) * f k.castSucc) =
                   (fun k : Fin m => (if i' = k then (1 : R) else 0) * f k.castSucc) := by
        funext k
        by_cases hik : i' = k
        · subst hik; simp only [hi, ↓reduceIte]
        · have hne : i ≠ k.castSucc := fun h => hik (Fin.ext (by have := congrArg Fin.val h; exact this))
          simp only [hne, hik, ↓reduceIte]
      rw [hcast, ih i' (fun k => f k.castSucc), hi]

/-- Lower-triangular block kick Jacobian `[[I_m, 0], [A, I_m]]` on `2m`-dimensional phase space. -/
def blockKickMat {m : Nat} (A : Mat m R) : Mat (m + m) R :=
  fun r c =>
    if hr : r.val < m then
      if hc : c.val < m then (if r.val = c.val then 1 else 0) else 0
    else
      if hc : c.val < m then A ⟨r.val - m, by omega⟩ ⟨c.val, hc⟩
      else (if r.val = c.val then 1 else 0)

/-- Upper-triangular block drift Jacobian `[[I_m, B], [0, I_m]]` on `2m`-dimensional phase space. -/
def blockDriftMat {m : Nat} (B : Mat m R) : Mat (m + m) R :=
  fun r c =>
    if hr : r.val < m then
      if hc : c.val < m then (if r.val = c.val then 1 else 0)
      else B ⟨r.val, hr⟩ ⟨c.val - m, by omega⟩
    else
      if hc : c.val < m then 0
      else (if r.val = c.val then 1 else 0)

/-- Row-wise characterization of `matMul (blockKickMat A) M`. -/
theorem matMul_blockKickMat_top {m : Nat} (A : Mat m R) (M : Mat (m + m) R) (i : Fin m) :
    matMul (blockKickMat A) M (topIdx i) = M (topIdx i) := by
  funext col
  unfold matMul
  rw [finSum_add_split]
  have hbot : (fun k : Fin m => blockKickMat A (topIdx i) (botIdx k) * M (botIdx k) col) =
              (fun _ => (0 : R)) := by
    funext k
    unfold blockKickMat topIdx botIdx
    have h1 : i.val < m := i.isLt
    have h2 : ¬ (m + k.val < m) := by omega
    simp only [h1, h2, ↓reduceDIte, zero_mul]
  have htop : (fun k : Fin m => blockKickMat A (topIdx i) (topIdx k) * M (topIdx k) col) =
              (fun k : Fin m => (if i = k then (1 : R) else 0) * M (topIdx k) col) := by
    funext k
    unfold blockKickMat topIdx
    simp only [i.isLt, k.isLt, ↓reduceDIte]
    by_cases h : i = k
    · subst h; simp
    · have hne : i.val ≠ k.val := fun hv => h (Fin.ext hv)
      simp [h, hne]
  rw [hbot, finSum_zero_R, add_zero, htop, finSum_ite_eq_mul]

theorem matMul_blockKickMat_bot {m : Nat} (A : Mat m R) (M : Mat (m + m) R) (i : Fin m) :
    matMul (blockKickMat A) M (botIdx i) =
    rowAdd (M (botIdx i)) (rowFinSum (fun j : Fin m => rowSmul (A i j) (M (topIdx j)))) := by
  funext col
  unfold matMul rowAdd
  rw [finSum_add_split, rowFinSum_eval, ScalarRing.add_comm]
  congr 1
  · have hbot : (fun k : Fin m => blockKickMat A (botIdx i) (botIdx k) * M (botIdx k) col) =
                (fun k : Fin m => (if i = k then (1 : R) else 0) * M (botIdx k) col) := by
      funext k
      unfold blockKickMat botIdx
      have h1 : ¬ (m + i.val < m) := by omega
      have h2 : ¬ (m + k.val < m) := by omega
      simp only [h1, h2, ↓reduceDIte]
      by_cases h : i = k
      · subst h; simp
      · have hne : i.val ≠ k.val := fun hv => h (Fin.ext hv)
        simp [h, hne]
    rw [hbot, finSum_ite_eq_mul]
  · apply finSum_congr_R
    intro j
    unfold blockKickMat topIdx botIdx rowSmul
    have h1 : ¬ (m + i.val < m) := by omega
    have h2 : j.val < m := j.isLt
    simp only [h1, h2, ↓reduceDIte]
    have hsub : (⟨m + i.val - m, by omega⟩ : Fin m) = i := Fin.ext (Nat.add_sub_cancel_left m i.val)
    rw [hsub]

/-- Row-wise characterization of `matMul (blockDriftMat B) M`. -/
theorem matMul_blockDriftMat_bot {m : Nat} (B : Mat m R) (M : Mat (m + m) R) (i : Fin m) :
    matMul (blockDriftMat B) M (botIdx i) = M (botIdx i) := by
  funext col
  unfold matMul
  rw [finSum_add_split]
  have htop : (fun k : Fin m => blockDriftMat B (botIdx i) (topIdx k) * M (topIdx k) col) =
              (fun _ => (0 : R)) := by
    funext k
    unfold blockDriftMat topIdx botIdx
    have h1 : ¬ (m + i.val < m) := by omega
    have h2 : k.val < m := k.isLt
    simp only [h1, h2, ↓reduceDIte, zero_mul]
  have hbot : (fun k : Fin m => blockDriftMat B (botIdx i) (botIdx k) * M (botIdx k) col) =
              (fun k : Fin m => (if i = k then (1 : R) else 0) * M (botIdx k) col) := by
    funext k
    unfold blockDriftMat botIdx
    have h1 : ¬ (m + i.val < m) := by omega
    have h2 : ¬ (m + k.val < m) := by omega
    simp only [h1, h2, ↓reduceDIte]
    by_cases h : i = k
    · subst h; simp
    · have hne : i.val ≠ k.val := fun hv => h (Fin.ext hv)
      simp [h, hne]
  rw [htop, finSum_zero_R, ScalarRing.zero_add, hbot, finSum_ite_eq_mul]

theorem matMul_blockDriftMat_top {m : Nat} (B : Mat m R) (M : Mat (m + m) R) (i : Fin m) :
    matMul (blockDriftMat B) M (topIdx i) =
    rowAdd (M (topIdx i)) (rowFinSum (fun j : Fin m => rowSmul (B i j) (M (botIdx j)))) := by
  funext col
  unfold matMul rowAdd
  rw [finSum_add_split, rowFinSum_eval]
  congr 1
  · have htop : (fun k : Fin m => blockDriftMat B (topIdx i) (topIdx k) * M (topIdx k) col) =
                (fun k : Fin m => (if i = k then (1 : R) else 0) * M (topIdx k) col) := by
      funext k
      unfold blockDriftMat topIdx
      simp only [i.isLt, k.isLt, ↓reduceDIte]
      by_cases h : i = k
      · subst h; simp
      · have hne : i.val ≠ k.val := fun hv => h (Fin.ext hv)
        simp [h, hne]
    rw [htop, finSum_ite_eq_mul]
  · apply finSum_congr_R
    intro j
    unfold blockDriftMat topIdx botIdx rowSmul
    have h1 : i.val < m := i.isLt
    have h2 : ¬ (m + j.val < m) := by omega
    simp only [h1, h2, ↓reduceDIte]
    have hsub : (⟨m + j.val - m, by omega⟩ : Fin m) = j := Fin.ext (Nat.add_sub_cancel_left m j.val)
    rw [hsub]

/-- Left-multiplication by a lower-triangular kick shear preserves any volume form `Ω`. -/
theorem VolumeForm.eval_matMul_blockKickMat {m : Nat} (Ω : VolumeForm (m + m) R)
    (A : Mat m R) (M : Mat (m + m) R) :
    Ω.eval (matMul (blockKickMat A) M) = Ω.eval M := by
  -- Build intermediate matrices updating bottom rows `0 .. k-1` one at a time.
  let stage : (k : Nat) → k ≤ m → Mat (m + m) R := fun k _ r =>
    if hr : r.val < m then M r
    else if hlt : r.val - m < k then matMul (blockKickMat A) M r
    else M r
  have hstage : ∀ (k : Nat) (hk : k ≤ m), Ω.eval (stage k hk) = Ω.eval M := by
    intro k
    induction k with
    | zero =>
      intro hk
      have heq : stage 0 hk = M := by
        funext r
        dsimp only [stage]
        split
        · rfl
        · split
          · omega
          · rfl
      rw [heq]
    | succ k ih =>
      intro hk
      let idx : Fin m := ⟨k, hk⟩
      have hstep : stage (k + 1) hk =
          replaceRow (stage k (Nat.le_of_lt hk)) (botIdx idx)
            (rowAdd (stage k (Nat.le_of_lt hk) (botIdx idx))
              (rowFinSum (fun j : Fin m => rowSmul (A idx j)
                (stage k (Nat.le_of_lt hk) (topIdx j))))) := by
        funext r
        by_cases hr : r = botIdx idx
        · subst hr
          have hbot_ge : ¬ ((botIdx idx).val < m) := by dsimp [botIdx]; omega
          have hlt_succ : (botIdx idx).val - m < k + 1 := by dsimp [botIdx, idx]; omega
          have hnot_lt : ¬ ((botIdx idx).val - m < k) := by dsimp [botIdx, idx]; omega
          dsimp only [stage, replaceRow]
          simp only [hbot_ge, hlt_succ, hnot_lt, ↓reduceDIte, ↓reduceIte]
          have hfn : (fun j : Fin m => rowSmul (A idx j)
                       (if hr : (topIdx j).val < m then M (topIdx j)
                        else if hlt : (topIdx j).val - m < k then matMul (blockKickMat A) M (topIdx j)
                        else M (topIdx j))) =
                     (fun j : Fin m => rowSmul (A idx j) (M (topIdx j))) := by
            funext j; simp only [topIdx, j.isLt, ↓reduceDIte]
          rw [hfn, matMul_blockKickMat_bot]
        · dsimp only [replaceRow]
          simp only [hr, ↓reduceIte]
          dsimp only [stage]
          split
          · rfl
          · next hge =>
            have hne_sub : r.val - m ≠ k := by
              intro hsub
              apply hr
              apply Fin.ext
              dsimp [botIdx, idx]
              omega
            by_cases hlt : r.val - m < k
            · have hlt' : r.val - m < k + 1 := by omega
              simp only [hlt, hlt', ↓reduceDIte]
            · have hlt' : ¬ (r.val - m < k + 1) := by omega
              simp only [hlt, hlt', ↓reduceDIte]
      rw [hstep]
      rw [Ω.eval_add_finSum_rows (stage k (Nat.le_of_lt hk)) (botIdx idx) topIdx
            (fun j => botIdx_ne_topIdx idx j) (fun j => A idx j)]
      exact ih (Nat.le_of_lt hk)
  have hfull : stage m (Nat.le_refl m) = matMul (blockKickMat A) M := by
    funext r
    dsimp only [stage]
    by_cases hr : r.val < m
    · simp only [hr, ↓reduceDIte]
      have hr' : r = topIdx ⟨r.val, hr⟩ := Fin.ext rfl
      rw [hr', matMul_blockKickMat_top]
    · have hlt : r.val - m < m := by omega
      simp only [hr, hlt, ↓reduceDIte]
  rw [← hfull]
  exact hstage m (Nat.le_refl m)

/-- Left-multiplication by an upper-triangular drift shear preserves any volume form `Ω`. -/
theorem VolumeForm.eval_matMul_blockDriftMat {m : Nat} (Ω : VolumeForm (m + m) R)
    (B : Mat m R) (M : Mat (m + m) R) :
    Ω.eval (matMul (blockDriftMat B) M) = Ω.eval M := by
  let stage : (k : Nat) → k ≤ m → Mat (m + m) R := fun k _ r =>
    if hr : r.val < m then
      if hlt : r.val < k then matMul (blockDriftMat B) M r
      else M r
    else M r
  have hstage : ∀ (k : Nat) (hk : k ≤ m), Ω.eval (stage k hk) = Ω.eval M := by
    intro k
    induction k with
    | zero =>
      intro hk
      have heq : stage 0 hk = M := by
        funext r
        dsimp only [stage]
        split
        · split
          · omega
          · rfl
        · rfl
      rw [heq]
    | succ k ih =>
      intro hk
      let idx : Fin m := ⟨k, hk⟩
      have hstep : stage (k + 1) hk =
          replaceRow (stage k (Nat.le_of_lt hk)) (topIdx idx)
            (rowAdd (stage k (Nat.le_of_lt hk) (topIdx idx))
              (rowFinSum (fun j : Fin m => rowSmul (B idx j)
                (stage k (Nat.le_of_lt hk) (botIdx j))))) := by
        funext r
        by_cases hr : r = topIdx idx
        · subst hr
          have htop_lt : (topIdx idx).val < m := idx.isLt
          have hlt_succ : (topIdx idx).val < k + 1 := by dsimp [topIdx, idx]; omega
          have hnot_lt : ¬ ((topIdx idx).val < k) := by dsimp [topIdx, idx]; omega
          dsimp only [stage, replaceRow]
          simp only [htop_lt, hlt_succ, hnot_lt, ↓reduceDIte, ↓reduceIte]
          have hfn : (fun j : Fin m => rowSmul (B idx j)
                       (if hr : (botIdx j).val < m then
                          if hlt : (botIdx j).val < k then matMul (blockDriftMat B) M (botIdx j)
                          else M (botIdx j)
                        else M (botIdx j))) =
                     (fun j : Fin m => rowSmul (B idx j) (M (botIdx j))) := by
            funext j
            have hge : ¬ ((botIdx j).val < m) := by dsimp [botIdx]; omega
            simp only [hge, ↓reduceDIte]
          rw [hfn, matMul_blockDriftMat_top]
        · dsimp only [replaceRow]
          simp only [hr, ↓reduceIte]
          dsimp only [stage]
          split
          · next hlt_m =>
            have hne_val : r.val ≠ k := by
              intro hv
              apply hr
              apply Fin.ext
              exact hv
            by_cases hlt : r.val < k
            · have hlt' : r.val < k + 1 := by omega
              simp only [hlt, hlt', ↓reduceDIte]
            · have hlt' : ¬ (r.val < k + 1) := by omega
              simp only [hlt, hlt', ↓reduceDIte]
          · rfl
      rw [hstep]
      rw [Ω.eval_add_finSum_rows (stage k (Nat.le_of_lt hk)) (topIdx idx) botIdx
            (fun j => topIdx_ne_botIdx idx j) (fun j => B idx j)]
      exact ih (Nat.le_of_lt hk)
  have hfull : stage m (Nat.le_refl m) = matMul (blockDriftMat B) M := by
    funext r
    dsimp only [stage]
    by_cases hr : r.val < m
    · simp only [hr, ↓reduceDIte]
    · simp only [hr, ↓reduceDIte]
      have hr' : r = botIdx ⟨r.val - m, by omega⟩ := Fin.ext (by dsimp [botIdx]; omega)
      rw [hr', matMul_blockDriftMat_bot]
  rw [← hfull]
  exact hstage m (Nat.le_refl m)

theorem matMul_id_right {d : Nat} (A : Mat d R) : matMul A idMat = A := by
  funext i j
  unfold matMul idMat
  have h : (fun k : Fin d => A i k * (if k = j then (1 : R) else 0)) =
           (fun k : Fin d => (if j = k then (1 : R) else 0) * A i k) := by
    funext k
    by_cases hkj : k = j
    · subst hkj; simp only [↓reduceIte, mul_one, ScalarRing.one_mul]
    · have hjk : j ≠ k := fun h => hkj h.symm
      simp only [hkj, hjk, ↓reduceIte, mul_zero, zero_mul]
  rw [h, finSum_ite_eq_mul]

/-- Each half-kick shear Jacobian has determinant `1`. -/
theorem det_blockKickMat {m : Nat} (Ω : VolumeForm (m + m) R) (A : Mat m R) :
    Ω.eval (blockKickMat A) = 1 := by
  rw [← matMul_id_right (blockKickMat A), Ω.eval_matMul_blockKickMat, Ω.map_id]

/-- Each drift shear Jacobian has determinant `1`. -/
theorem det_blockDriftMat {m : Nat} (Ω : VolumeForm (m + m) R) (B : Mat m R) :
    Ω.eval (blockDriftMat B) = 1 := by
  rw [← matMul_id_right (blockDriftMat B), Ω.eval_matMul_blockDriftMat, Ω.map_id]

/-- Full Velocity-Verlet Jacobian `J_verlet = J_kick(A₁) · J_drift(B) · J_kick(A₀)` on `2m`-dimensional
    phase space (including `m = 3n`, `2m = 6n` for `n` 3D particles). -/
def verletJacobian {m : Nat} (A₀ B A₁ : Mat m R) : Mat (m + m) R :=
  matMul (blockKickMat A₁) (matMul (blockDriftMat B) (blockKickMat A₀))

/-- **Theorem 2b (Exact Liouville Volume Preservation, `det J = 1`)**:
    for any `m`-DOF Velocity-Verlet step (e.g. `m = 3n` for `n` 3D particles), the total
    Jacobian preserves every alternating multilinear volume form `Ω` and has `det(J) = 1`. -/
theorem det_verletJacobian {m : Nat} (Ω : VolumeForm (m + m) R) (A₀ B A₁ : Mat m R) :
    Ω.eval (verletJacobian A₀ B A₁) = 1 := by
  unfold verletJacobian
  rw [Ω.eval_matMul_blockKickMat, Ω.eval_matMul_blockDriftMat, det_blockKickMat]

/-- `k`-step chain of Velocity-Verlet Jacobians `J_k · ... · J_1 · M`. -/
def verletJacobianChain {m : Nat} (A : Nat → Mat m R) (B : Mat m R) :
    Nat → Mat (m + m) R → Mat (m + m) R
  | 0, M => M
  | k + 1, M =>
      matMul (blockKickMat (A (k + 1)))
        (matMul (blockDriftMat B)
          (matMul (blockKickMat (A k)) (verletJacobianChain A B k M)))

/-- **Multi-step Liouville Volume Preservation**: any `k`-step chain of Velocity-Verlet
    Jacobians preserves phase-space volume (`det(J_k · ... · J_1) = 1`). -/
theorem det_verletJacobianChain {m : Nat} (Ω : VolumeForm (m + m) R)
    (A : Nat → Mat m R) (B : Mat m R) (k : Nat) :
    Ω.eval (verletJacobianChain A B k idMat) = 1 := by
  induction k with
  | zero => exact Ω.map_id
  | succ k ih =>
    simp only [verletJacobianChain]
    rw [Ω.eval_matMul_blockKickMat, Ω.eval_matMul_blockDriftMat, Ω.eval_matMul_blockKickMat, ih]

private def fin2_0 : Fin 2 := ⟨0, by omega⟩
private def fin2_1 : Fin 2 := ⟨1, by omega⟩

private theorem fin2_cases (p : Fin 2) : p = fin2_0 ∨ p = fin2_1 := by
  match p with
  | ⟨0, _⟩ => exact Or.inl rfl
  | ⟨1, _⟩ => exact Or.inr rfl

private theorem fin2_0_ne_1 : fin2_0 ≠ fin2_1 := by decide
private theorem fin2_1_ne_0 : fin2_1 ≠ fin2_0 := by decide

/-- Explicit `2 × 2` determinant `det2 M = M_{00} M_{11} - M_{01} M_{10}`. -/
def det2 (M : Mat 2 R) : R :=
  M fin2_0 fin2_0 * M fin2_1 fin2_1 - M fin2_0 fin2_1 * M fin2_1 fin2_0

/-- Witness that `VolumeForm 2 R` is inhabited by the classical `2 × 2` determinant `det2`. -/
def det2VolumeForm : VolumeForm 2 R where
  eval := det2
  map_add_row := by
    intro M p r₁ r₂
    rcases fin2_cases p with rfl | rfl
    · unfold det2 replaceRow rowAdd
      simp only [↓reduceIte, fin2_1_ne_0]
      rw [right_distrib, right_distrib, sub_eq_add_neg, neg_add, sub_eq_add_neg, sub_eq_add_neg,
          ScalarRing.add_assoc, add_left_comm (r₂ fin2_0 * M fin2_1 fin2_1),
          ← ScalarRing.add_assoc]
    · unfold det2 replaceRow rowAdd
      simp only [↓reduceIte, fin2_0_ne_1]
      rw [ScalarRing.left_distrib, ScalarRing.left_distrib,
          sub_eq_add_neg, neg_add, sub_eq_add_neg, sub_eq_add_neg,
          ScalarRing.add_assoc, add_left_comm (M fin2_0 fin2_0 * r₂ fin2_1),
          ← ScalarRing.add_assoc]
  map_smul_row := by
    intro M p c r
    rcases fin2_cases p with rfl | rfl
    · unfold det2 replaceRow rowSmul
      simp only [↓reduceIte, fin2_1_ne_0]
      rw [mul_sub, ScalarRing.mul_assoc, ScalarRing.mul_assoc]
    · unfold det2 replaceRow rowSmul
      simp only [↓reduceIte, fin2_0_ne_1]
      rw [mul_sub, mul_left_comm c, mul_left_comm c]
  map_eq_rows := by
    intro M p q hne heq
    unfold det2
    have h01 : M fin2_0 = M fin2_1 := by
      rcases fin2_cases p with rfl | rfl <;> rcases fin2_cases q with rfl | rfl
      · exact absurd rfl hne
      · exact heq
      · exact heq.symm
      · exact absurd rfl hne
    rw [h01, ScalarRing.mul_comm (M fin2_1 fin2_1), sub_self]
  map_id := by
    unfold det2 idMat
    simp only [↓reduceIte, fin2_0_ne_1, mul_one, zero_mul, sub_eq_add_neg, neg_zero, add_zero]

/-- Concrete `2 × 2` corollary: `det2 (verletJacobian A₀ B A₁) = 1`. -/
theorem det2_verletJacobian (A₀ B A₁ : Mat 1 R) :
    det2 (verletJacobian A₀ B A₁) = 1 :=
  det_verletJacobian det2VolumeForm A₀ B A₁

end VolumePreservation

end SoilProof.Verlet
