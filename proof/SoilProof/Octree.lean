/-
Formal verification of `crates/soil_core/src/tree.rs` (`Octree`, `OctreeNode`,
`Monopole`, `Octree::far_field_partition`, `Octree::monopoles`).

Proves with zero `sorry`, zero `admit`, and zero custom axioms:
1. Disjoint cover / exact-once completeness of `far_field_partition`
   (`traverse_perm`, `traverse_exact_once_count`, `traverse_total_count`,
    `traverse_disjoint_cover`).
2. Barnes–Hut MAC well-separation soundness (`traverse_far_mac`,
   `traverse_far_well_separated`, `traverse_far_well_separated_unit`,
   `traverse_target_particle_in_near`).
3. Bottom-up monopole aggregation exactness (`monopole_mass_exact`,
   `monopole_moment_exact_of_nonzero`, `monopole_moment_exact`).
4. `theta = 0` exact brute-force limit (`traverse_theta_zero`,
   `traverse_theta_zero_far_empty`, `traverse_theta_zero_near_eq_all`).
-/

namespace SoilProof.Octree

/-! ## 1. 3D Vectors and Rational Arithmetic Helpers -/

theorem rat_sq_nonneg (x : Rat) : 0 ≤ x * x := by
  by_cases h : 0 ≤ x
  · exact Rat.mul_nonneg h h
  · have hneg : 0 ≤ -x := by grind
    have hmul : 0 ≤ (-x) * (-x) := Rat.mul_nonneg hneg hneg
    grind

theorem rat_sq_le_sq_of_bounds {x h : Rat} (hb : -h ≤ x ∧ x ≤ h) : x * x ≤ h * h := by
  have h1 : 0 ≤ h - x := by grind
  have h2 : 0 ≤ h + x := by grind
  have h3 : 0 ≤ (h - x) * (h + x) := Rat.mul_nonneg h1 h2
  grind

theorem rat_mul_div_cancel (a b : Rat) (ha : a ≠ 0) : a * (b / a) = b := by
  rw [Rat.div_def, Rat.mul_comm b a⁻¹, ← Rat.mul_assoc, Rat.mul_inv_cancel a ha, Rat.one_mul]

/-- 3D position or weighted-position vector over exact rationals. -/
structure Vec3 where
  x : Rat
  y : Rat
  z : Rat
  deriving DecidableEq, Repr

namespace Vec3

def zero : Vec3 := ⟨0, 0, 0⟩

def add (a b : Vec3) : Vec3 :=
  ⟨a.x + b.x, a.y + b.y, a.z + b.z⟩

def sub (a b : Vec3) : Vec3 :=
  ⟨a.x - b.x, a.y - b.y, a.z - b.z⟩

def smul (s : Rat) (v : Vec3) : Vec3 :=
  ⟨s * v.x, s * v.y, s * v.z⟩

def div (v : Vec3) (s : Rat) : Vec3 :=
  ⟨v.x / s, v.y / s, v.z / s⟩

/-- Squared Euclidean distance matching `dist_sq` in `tree.rs`. -/
def distSq (a b : Vec3) : Rat :=
  let d := a.sub b
  d.x * d.x + d.y * d.y + d.z * d.z

theorem add_zero (a : Vec3) : a.add zero = a := by
  cases a; simp only [add, zero, Vec3.mk.injEq]; exact ⟨by grind, by grind, by grind⟩

theorem zero_add (a : Vec3) : zero.add a = a := by
  cases a; simp only [add, zero, Vec3.mk.injEq]; exact ⟨by grind, by grind, by grind⟩

theorem add_assoc (a b c : Vec3) : (a.add b).add c = a.add (b.add c) := by
  cases a; cases b; cases c
  simp only [add, Vec3.mk.injEq]
  exact ⟨by grind, by grind, by grind⟩

theorem zero_smul (v : Vec3) : smul 0 v = zero := by
  cases v; simp [smul, zero]

theorem smul_div_cancel (s : Rat) (v : Vec3) (hs : s ≠ 0) :
    smul s (v.div s) = v := by
  cases v
  simp only [smul, div, Vec3.mk.injEq]
  exact ⟨rat_mul_div_cancel s _ hs, rat_mul_div_cancel s _ hs, rat_mul_div_cancel s _ hs⟩

theorem distSq_nonneg (a b : Vec3) : 0 ≤ distSq a b := by
  unfold distSq sub
  have hx := rat_sq_nonneg (a.x - b.x)
  have hy := rat_sq_nonneg (a.y - b.y)
  have hz := rat_sq_nonneg (a.z - b.z)
  grind

end Vec3

/-! ## 2. Cubic Cells and Barnes–Hut Multipole Acceptance Criterion (MAC) -/

/-- Axis-aligned cubic cell matching `OctreeNode`'s geometry in `tree.rs`. -/
structure Cell where
  center : Vec3
  halfWidth : Rat
  deriving DecidableEq, Repr

namespace Cell

/-- Cube side length `2 * half_width`, matching `size = 2.0 * node.half_width` in `tree.rs`. -/
def size (c : Cell) : Rat :=
  2 * c.halfWidth

/-- Squared bounding radius `3 * half_width²`, matching `radius = half_width * √3` in `tree.rs`. -/
def boundingRadiusSq (c : Cell) : Rat :=
  3 * (c.halfWidth * c.halfWidth)

/-- Point `p` lies inside the closed cube centred at `c.center` with half-side `c.halfWidth`. -/
def contains (c : Cell) (p : Vec3) : Prop :=
  -c.halfWidth ≤ p.x - c.center.x ∧ p.x - c.center.x ≤ c.halfWidth ∧
  -c.halfWidth ≤ p.y - c.center.y ∧ p.y - c.center.y ≤ c.halfWidth ∧
  -c.halfWidth ≤ p.z - c.center.z ∧ p.z - c.center.z ≤ c.halfWidth

/-- Barnes–Hut opening criterion `size² < theta² · dist²`, matching `tree.rs:435`. -/
def acceptsFar (c : Cell) (target : Vec3) (theta : Rat) : Prop :=
  c.size * c.size < (theta * theta) * Vec3.distSq target c.center

instance (c : Cell) (target : Vec3) (theta : Rat) : Decidable (c.acceptsFar target theta) :=
  inferInstanceAs (Decidable (c.size * c.size < (theta * theta) * Vec3.distSq target c.center))

/-- Any point inside a cell lies within its bounding sphere (`dist² ≤ 3 · halfWidth²`). -/
theorem distSq_le_boundingRadiusSq_of_contains {c : Cell} {p : Vec3} (h : c.contains p) :
    Vec3.distSq p c.center ≤ c.boundingRadiusSq := by
  rcases h with ⟨hx1, hx2, hy1, hy2, hz1, hz2⟩
  have hdx := rat_sq_le_sq_of_bounds ⟨hx1, hx2⟩
  have hdy := rat_sq_le_sq_of_bounds ⟨hy1, hy2⟩
  have hdz := rat_sq_le_sq_of_bounds ⟨hz1, hz2⟩
  unfold Vec3.distSq Vec3.sub boundingRadiusSq
  grind

/-- Whenever `3 · theta² ≤ 4` (in particular for `0 ≤ theta ≤ 1`), any cell passing
    the MAC cannot contain the target point. -/
theorem not_contains_of_acceptsFar {c : Cell} {target : Vec3} {theta : Rat}
    (hth : 3 * (theta * theta) ≤ 4) (hacc : c.acceptsFar target theta) :
    ¬ c.contains target := by
  intro hcont
  have hd : Vec3.distSq target c.center ≤ 3 * (c.halfWidth * c.halfWidth) :=
    distSq_le_boundingRadiusSq_of_contains hcont
  have hθ2 : 0 ≤ theta * theta := rat_sq_nonneg theta
  have hhw2 : 0 ≤ c.halfWidth * c.halfWidth := rat_sq_nonneg c.halfWidth
  have hmul1 : (theta * theta) * Vec3.distSq target c.center ≤
      (theta * theta) * (3 * (c.halfWidth * c.halfWidth)) :=
    Rat.mul_le_mul_of_nonneg_left hd hθ2
  have hmul2 : (3 * (theta * theta)) * (c.halfWidth * c.halfWidth) ≤
      4 * (c.halfWidth * c.halfWidth) :=
    Rat.mul_le_mul_of_nonneg_right hth hhw2
  unfold acceptsFar size at hacc
  grind

/-- Corollary for the standard Barnes–Hut range `0 ≤ theta ≤ 1`. -/
theorem not_contains_of_acceptsFar_unit {c : Cell} {target : Vec3} {theta : Rat}
    (h0 : 0 ≤ theta) (h1 : theta ≤ 1) (hacc : c.acceptsFar target theta) :
    ¬ c.contains target := by
  have hsq : theta * theta ≤ 1 := by
    have hm1 : theta * theta ≤ theta * 1 := Rat.mul_le_mul_of_nonneg_left h1 h0
    grind
  exact not_contains_of_acceptsFar (by grind) hacc

/-- A valid cell (`halfWidth > 0`) accepted as far has strictly positive distance to `target`. -/
theorem distSq_pos_of_acceptsFar {c : Cell} {target : Vec3} {theta : Rat}
    (hpos : 0 < c.halfWidth) (hacc : c.acceptsFar target theta) :
    0 < Vec3.distSq target c.center := by
  have hsz_pos : 0 < c.size * c.size := by
    unfold size
    have h2 : 0 < 2 * c.halfWidth := by grind
    exact Rat.mul_pos h2 h2
  have hd_nonneg : 0 ≤ Vec3.distSq target c.center := Vec3.distSq_nonneg target c.center
  unfold acceptsFar at hacc
  by_cases hd0 : Vec3.distSq target c.center = 0
  · rw [hd0] at hacc
    grind
  · grind

/-- At `theta = 0`, the MAC opening criterion never accepts any cell. -/
theorem not_acceptsFar_zero (c : Cell) (target : Vec3) :
    ¬ c.acceptsFar target 0 := by
  unfold acceptsFar
  have hsq : 0 ≤ c.size * c.size := rat_sq_nonneg c.size
  grind

end Cell

/-! ## 3. Particles, Hierarchical Octree, and Structural Validity -/

/-- A source particle with identifier, 3D position, and scalar mass/weight. -/
structure Particle where
  id : Nat
  pos : Vec3
  mass : Rat
  deriving DecidableEq, Repr

/-- Hierarchical octree mirroring `Octree` / `OctreeNode` in `tree.rs`.
    Leaves hold particles directly; internal nodes hold their non-empty octant children. -/
inductive Octree where
  | leaf (cell : Cell) (particles : List Particle) : Octree
  | internal (cell : Cell) (children : List Octree) : Octree
  deriving Repr

namespace Octree

/-- The cubic cell bounding a tree node. -/
def cell : Octree → Cell
  | .leaf c _ => c
  | .internal c _ => c

mutual
  /-- Ordered list of all particles owned by the subtree rooted at `t`,
      matching `Octree::node_atoms` (concatenation of children's slices). -/
  def particles : Octree → List Particle
    | .leaf _ ps => ps
    | .internal _ cs => particlesList cs

  def particlesList : List Octree → List Particle
    | [] => []
    | c :: rest => particles c ++ particlesList rest
end

theorem particlesList_eq_flatMap (cs : List Octree) :
    particlesList cs = cs.flatMap particles := by
  induction cs with
  | nil => rfl
  | cons c rest ih => simp [particlesList, ih]

mutual
  /-- Geometric and structural validity of an `Octree`, matching `Octree::build_node`:
      every cell has positive `halfWidth`, every leaf contains its particles,
      every internal node has at most 8 children each with half the parent's `halfWidth`,
      and every descendant particle lies inside the node's cube. -/
  def Valid : Octree → Prop
    | .leaf c ps =>
        0 < c.halfWidth ∧ ∀ p ∈ ps, c.contains p.pos
    | .internal c cs =>
        0 < c.halfWidth ∧
        cs.length ≤ 8 ∧
        ValidList cs ∧
        (∀ ch ∈ cs, ch.cell.halfWidth = c.halfWidth / 2) ∧
        (∀ ch ∈ cs, ∀ p ∈ ch.particles, c.contains p.pos)

  def ValidList : List Octree → Prop
    | [] => True
    | c :: rest => Valid c ∧ ValidList rest
end

theorem ValidList.forall_mem {cs : List Octree} (h : ValidList cs) :
    ∀ c ∈ cs, Valid c := by
  induction cs with
  | nil => intro c hc; cases hc
  | cons c rest ih =>
    intro x hx
    rcases h with ⟨hc, hrest⟩
    rcases List.mem_cons.mp hx with rfl | hmem
    · exact hc
    · exact ih hrest x hmem

theorem Valid.halfWidth_pos {t : Octree} (h : Valid t) : 0 < t.cell.halfWidth := by
  cases t with
  | leaf c ps => exact h.1
  | internal c cs => exact h.1

theorem Valid.contains_particles {t : Octree} (h : Valid t) :
    ∀ p ∈ t.particles, t.cell.contains p.pos := by
  cases t with
  | leaf c ps => exact h.2
  | internal c cs =>
    intro p hp
    simp only [particles, particlesList_eq_flatMap, List.mem_flatMap] at hp
    rcases hp with ⟨ch, hch, hpch⟩
    exact h.2.2.2.2 ch hch p hpch

/-! ## 4. Recursive Near/Far Partition Traversal -/

mutual
  /-- Barnes–Hut near/far traversal mirroring `Octree::far_field_partition` (`tree.rs:410-447`).
      Returns `(near, far)` where `near` lists direct-interaction particles and `far` lists
      accepted octree nodes. Empty nodes (`particles.isEmpty`) are skipped, matching `count == 0`. -/
  def traverse (t : Octree) (target : Vec3) (theta : Rat) : List Particle × List Octree :=
    if t.particles.isEmpty then
      ([], [])
    else if t.cell.acceptsFar target theta then
      ([], [t])
    else
      match t with
      | .leaf _ ps => (ps, [])
      | .internal _ cs => traverseList cs target theta

  def traverseList (cs : List Octree) (target : Vec3) (theta : Rat) :
      List Particle × List Octree :=
    match cs with
    | [] => ([], [])
    | c :: rest =>
      let (nearC, farC) := traverse c target theta
      let (nearR, farR) := traverseList rest target theta
      (nearC ++ nearR, farC ++ farR)
end

/-- All particles owned by the far-field cell list. -/
def farParticles (far : List Octree) : List Particle :=
  far.flatMap particles

/-! ## 5. Theorem (1): Disjoint Cover / Exact-Once Completeness -/

private theorem perm_four_swap {α : Type} (a b c d : List α) :
    List.Perm ((a ++ b) ++ (c ++ d)) ((a ++ c) ++ (b ++ d)) := by
  have h1 : List.Perm ((a ++ b) ++ (c ++ d)) (a ++ (b ++ (c ++ d))) := by
    rw [List.append_assoc]
  have h2 : List.Perm (b ++ (c ++ d)) ((b ++ c) ++ d) := by
    rw [List.append_assoc]
  have h3 : List.Perm ((b ++ c) ++ d) ((c ++ b) ++ d) :=
    List.Perm.append (List.perm_append_comm) (List.Perm.refl d)
  have h4 : List.Perm ((c ++ b) ++ d) (c ++ (b ++ d)) := by
    rw [List.append_assoc]
  have h5 : List.Perm (a ++ (b ++ (c ++ d))) (a ++ (c ++ (b ++ d))) :=
    List.Perm.append (List.Perm.refl a) (h2.trans (h3.trans h4))
  have h6 : List.Perm (a ++ (c ++ (b ++ d))) ((a ++ c) ++ (b ++ d)) := by
    rw [List.append_assoc]
  exact h1.trans (h5.trans h6)

mutual
  /-- Exact-once multiset completeness: for any octree `t`, target point, and opening
      parameter `theta`, the concatenation of near-field particles and all particles owned
      by far-field cells is a permutation of `t.particles`. -/
  theorem traverse_perm (t : Octree) (target : Vec3) (theta : Rat) :
      List.Perm ((traverse t target theta).1 ++ farParticles (traverse t target theta).2)
        t.particles := by
    unfold traverse
    split
    · rename_i hemp
      have hnil : t.particles = [] := List.isEmpty_iff.mp hemp
      simp [farParticles, hnil]
    · split
      · simp [farParticles]
      · cases t with
        | leaf c ps =>
          simp [farParticles, particles]
        | internal c cs =>
          simpa [particles] using traverseList_perm cs target theta

  theorem traverseList_perm (cs : List Octree) (target : Vec3) (theta : Rat) :
      List.Perm ((traverseList cs target theta).1 ++ farParticles (traverseList cs target theta).2)
        (particlesList cs) := by
    cases cs with
    | nil =>
      simp [traverseList, farParticles, particlesList]
    | cons c rest =>
      simp only [traverseList, particlesList]
      have ihC := traverse_perm c target theta
      have ihR := traverseList_perm rest target theta
      have hflat : farParticles ((traverse c target theta).2 ++ (traverseList rest target theta).2) =
          farParticles (traverse c target theta).2 ++ farParticles (traverseList rest target theta).2 := by
        simp [farParticles, List.flatMap_append]
      rw [hflat]
      exact (perm_four_swap _ _ _ _).trans (List.Perm.append ihC ihR)
end

private theorem count_flatMap {α β : Type} [BEq β] (l : List α) (f : α → List β) (x : β) :
    (l.flatMap f).count x = (l.map (fun a => (f a).count x)).sum := by
  induction l with
  | nil => simp
  | cons a rest ih => simp [List.flatMap_cons, List.count_append, ih]

private theorem length_flatMap {α β : Type} (l : List α) (f : α → List β) :
    (l.flatMap f).length = (l.map (fun a => (f a).length)).sum := by
  induction l with
  | nil => simp
  | cons a rest ih => simp [List.flatMap_cons, List.length_append, ih]

/-- Multiset exact-once count: for every particle `p`, its multiplicity in `near` plus
    the sum of its multiplicities across all far-field cells equals its multiplicity in `t`. -/
theorem traverse_exact_once_count (t : Octree) (target : Vec3) (theta : Rat) (p : Particle) :
    let (near, far) := traverse t target theta
    near.count p + (far.map (fun c => c.particles.count p)).sum = t.particles.count p := by
  have hperm := traverse_perm t target theta
  have hcnt := hperm.count_eq p
  rw [List.count_append, farParticles, count_flatMap] at hcnt
  exact hcnt

/-- Total particle count conservation matching `tree.rs:642`:
    `near.length + Σ_{c ∈ far} c.particles.length = t.particles.length`. -/
theorem traverse_total_count (t : Octree) (target : Vec3) (theta : Rat) :
    let (near, far) := traverse t target theta
    near.length + (far.map (fun c => c.particles.length)).sum = t.particles.length := by
  have hperm := traverse_perm t target theta
  have hlen := hperm.length_eq
  rw [List.length_append, farParticles, length_flatMap] at hlen
  exact hlen

private theorem nodup_flatMap_disjoint {α β : Type} {l : List α} {f : α → List β}
    (hnd : (l.flatMap f).Nodup) :
    ∀ (i j : Nat) (hi : i < l.length) (hj : j < l.length), i < j →
      ∀ x ∈ f l[i], x ∉ f l[j] := by
  induction l with
  | nil =>
    intro i j hi; cases hi
  | cons a rest ih =>
    intro i j hi hj hij x hxi hxj
    simp only [List.flatMap_cons, List.nodup_append] at hnd
    rcases hnd with ⟨_, hndRest, hdisj⟩
    cases i with
    | zero =>
      cases j with
      | zero => omega
      | succ j' =>
        simp only [List.getElem_cons_zero] at hxi
        simp only [List.getElem_cons_succ] at hxj
        have hj' : j' < rest.length := by simp at hj; omega
        have hmem : x ∈ rest.flatMap f :=
          List.mem_flatMap.mpr ⟨rest[j'], List.getElem_mem hj', hxj⟩
        exact hdisj x hxi x hmem rfl
    | succ i' =>
      cases j with
      | zero => omega
      | succ j' =>
        simp only [List.getElem_cons_succ] at hxi hxj
        have hi' : i' < rest.length := by simp at hi; omega
        have hj' : j' < rest.length := by simp at hj; omega
        exact ih hndRest i' j' hi' hj' (by omega) x hxi hxj

/-- Disjoint cover / exact-once partition when `t` has distinct particles (`t.particles.Nodup`):
    1. No particle is duplicated across `near` and all far cells;
    2. Every particle in `t` appears in `near` or in some far cell (zero dropped);
    3. `near` is disjoint from every far cell;
    4. Distinct far cells have pairwise disjoint particle sets. -/
theorem traverse_disjoint_cover (t : Octree) (target : Vec3) (theta : Rat)
    (hnd : t.particles.Nodup) :
    let (near, far) := traverse t target theta
    (near ++ farParticles far).Nodup ∧
    (∀ p, p ∈ t.particles ↔ p ∈ near ∨ ∃ c ∈ far, p ∈ c.particles) ∧
    (∀ p ∈ near, ∀ c ∈ far, p ∉ c.particles) ∧
    (∀ (i j : Nat) (hi : i < far.length) (hj : j < far.length), i < j →
      ∀ p ∈ far[i].particles, p ∉ far[j].particles) := by
  have hperm := traverse_perm t target theta
  have hndAll : ((traverse t target theta).1 ++ farParticles (traverse t target theta).2).Nodup :=
    (hperm.nodup_iff).mpr hnd
  refine ⟨hndAll, ?_, ?_, ?_⟩
  · intro p
    rw [← hperm.mem_iff, List.mem_append, farParticles, List.mem_flatMap]
  · intro p hpNear c hcFar hpC
    have hdisj := (List.nodup_append.mp hndAll).2.2
    have hmemFar : p ∈ farParticles (traverse t target theta).2 :=
      List.mem_flatMap.mpr ⟨c, hcFar, hpC⟩
    exact hdisj p hpNear p hmemFar rfl
  · have hndFar : (farParticles (traverse t target theta).2).Nodup :=
      (List.nodup_append.mp hndAll).2.1
    exact nodup_flatMap_disjoint hndFar

/-! ## 6. Theorem (2): MAC Well-Separation Soundness -/

mutual
  /-- Every cell placed in the far-field list satisfies the Barnes–Hut MAC
      `size² < theta² · dist²` and is non-empty. -/
  theorem traverse_far_mac (t : Octree) (target : Vec3) (theta : Rat) :
      ∀ c ∈ (traverse t target theta).2,
        c.cell.acceptsFar target theta ∧ c.particles ≠ [] := by
    unfold traverse
    split
    · intro c hc; cases hc
    · rename_i hne
      split
      · rename_i hacc
        intro c hc
        rcases List.mem_singleton.mp hc with rfl
        exact ⟨hacc, fun hemp => hne (List.isEmpty_iff.mpr hemp)⟩
      · cases t with
        | leaf cell ps =>
          intro c hc; cases hc
        | internal cell cs =>
          exact traverseList_far_mac cs target theta

  theorem traverseList_far_mac (cs : List Octree) (target : Vec3) (theta : Rat) :
      ∀ c ∈ (traverseList cs target theta).2,
        c.cell.acceptsFar target theta ∧ c.particles ≠ [] := by
    cases cs with
    | nil => intro c hc; cases hc
    | cons ch rest =>
      simp only [traverseList]
      intro c hc
      rcases List.mem_append.mp hc with h1 | h2
      · exact traverse_far_mac ch target theta c h1
      · exact traverseList_far_mac rest target theta c h2
end

mutual
  /-- Every cell placed in the far-field list of a valid octree is itself a valid octree. -/
  theorem traverse_far_valid {t : Octree} (hv : Valid t) (target : Vec3) (theta : Rat) :
      ∀ c ∈ (traverse t target theta).2, Valid c := by
    unfold traverse
    split
    · intro c hc; cases hc
    · split
      · intro c hc
        rcases List.mem_singleton.mp hc with rfl
        exact hv
      · cases t with
        | leaf cell ps =>
          intro c hc; cases hc
        | internal cell cs =>
          exact traverseList_far_valid hv.2.2.1 target theta

  theorem traverseList_far_valid {cs : List Octree} (hv : ValidList cs) (target : Vec3) (theta : Rat) :
      ∀ c ∈ (traverseList cs target theta).2, Valid c := by
    cases cs with
    | nil => intro c hc; cases hc
    | cons ch rest =>
      simp only [traverseList]
      intro c hc
      rcases List.mem_append.mp hc with h1 | h2
      · exact traverse_far_valid hv.1 target theta c h1
      · exact traverseList_far_valid hv.2 target theta c h2
end

/-- MAC well-separation soundness: for any valid octree and opening parameter with
    `3 · theta² ≤ 4`, every far-field cell satisfies the opening criterion, has strictly
    positive distance from `target`, and does not contain `target`. -/
theorem traverse_far_well_separated {t : Octree} (hv : Valid t) (target : Vec3) {theta : Rat}
    (hth : 3 * (theta * theta) ≤ 4) :
    ∀ c ∈ (traverse t target theta).2,
      c.cell.acceptsFar target theta ∧
      0 < Vec3.distSq target c.cell.center ∧
      ¬ c.cell.contains target := by
  intro c hc
  have hmac := (traverse_far_mac t target theta c hc).1
  have hvc := traverse_far_valid hv target theta c hc
  exact ⟨hmac,
         Cell.distSq_pos_of_acceptsFar hvc.halfWidth_pos hmac,
         Cell.not_contains_of_acceptsFar hth hmac⟩

/-- Corollary for the standard Barnes–Hut parameter range `0 ≤ theta ≤ 1`. -/
theorem traverse_far_well_separated_unit {t : Octree} (hv : Valid t) (target : Vec3) {theta : Rat}
    (h0 : 0 ≤ theta) (h1 : theta ≤ 1) :
    ∀ c ∈ (traverse t target theta).2,
      c.cell.acceptsFar target theta ∧
      0 < Vec3.distSq target c.cell.center ∧
      ¬ c.cell.contains target := by
  have hsq : theta * theta ≤ 1 := by
    have hm1 : theta * theta ≤ theta * 1 := Rat.mul_le_mul_of_nonneg_left h1 h0
    grind
  exact traverse_far_well_separated hv target (by grind)

/-- Corollary matching `tree.rs:408`: any particle located at `target` itself cannot land
    in any far-field cell and must appear in `near`. -/
theorem traverse_target_particle_in_near {t : Octree} (hv : Valid t) (target : Vec3) {theta : Rat}
    (hth : 3 * (theta * theta) ≤ 4) {p : Particle} (hp : p ∈ t.particles) (hpos : p.pos = target) :
    p ∈ (traverse t target theta).1 := by
  have hperm := traverse_perm t target theta
  have hmem : p ∈ (traverse t target theta).1 ++ farParticles (traverse t target theta).2 :=
    (hperm.mem_iff).mpr hp
  rcases List.mem_append.mp hmem with hnear | hfar
  · exact hnear
  · rcases List.mem_flatMap.mp hfar with ⟨c, hcFar, hpC⟩
    have hvc := traverse_far_valid hv target theta c hcFar
    have hcont : c.cell.contains target := by
      rw [← hpos]
      exact hvc.contains_particles p hpC
    have hnot := (traverse_far_well_separated hv target hth c hcFar).2.2
    exact absurd hcont hnot

/-! ## 7. Theorem (3): Monopole Aggregation Exactness -/

/-- Exact sum of masses over a list of particles. -/
def listTotalMass : List Particle → Rat
  | [] => 0
  | p :: ps => p.mass + listTotalMass ps

/-- Exact mass-weighted position sum `Σ mᵢ xᵢ` over a list of particles. -/
def listWeightedPos : List Particle → Vec3
  | [] => Vec3.zero
  | p :: ps => (Vec3.smul p.mass p.pos).add (listWeightedPos ps)

theorem listTotalMass_append (xs ys : List Particle) :
    listTotalMass (xs ++ ys) = listTotalMass xs + listTotalMass ys := by
  induction xs with
  | nil => simp only [List.nil_append, listTotalMass]; grind
  | cons p rest ih =>
    simp only [List.cons_append, listTotalMass, ih]
    grind

theorem listWeightedPos_append (xs ys : List Particle) :
    listWeightedPos (xs ++ ys) = (listWeightedPos xs).add (listWeightedPos ys) := by
  induction xs with
  | nil => simp [listWeightedPos, Vec3.zero_add]
  | cons p rest ih =>
    simp only [List.cons_append, listWeightedPos, ih, Vec3.add_assoc]

theorem listTotalMass_nonneg {ps : List Particle} (h : ∀ p ∈ ps, 0 ≤ p.mass) :
    0 ≤ listTotalMass ps := by
  induction ps with
  | nil => simp [listTotalMass]
  | cons p rest ih =>
    have hp : 0 ≤ p.mass := h p List.mem_cons_self
    have hrest : 0 ≤ listTotalMass rest := ih (fun q hq => h q (List.mem_cons_of_mem p hq))
    simp only [listTotalMass]
    grind

theorem listWeightedPos_eq_zero_of_mass_zero {ps : List Particle}
    (hnonneg : ∀ p ∈ ps, 0 ≤ p.mass) (hzero : listTotalMass ps = 0) :
    listWeightedPos ps = Vec3.zero := by
  induction ps with
  | nil => rfl
  | cons p rest ih =>
    have hp : 0 ≤ p.mass := hnonneg p List.mem_cons_self
    have hrest_nonneg : ∀ q ∈ rest, 0 ≤ q.mass :=
      fun q hq => hnonneg q (List.mem_cons_of_mem p hq)
    have hrest_sum : 0 ≤ listTotalMass rest := listTotalMass_nonneg hrest_nonneg
    simp only [listTotalMass] at hzero
    have hp0 : p.mass = 0 := by grind
    have hr0 : listTotalMass rest = 0 := by grind
    simp [listWeightedPos, hp0, Vec3.zero_smul, ih hrest_nonneg hr0, Vec3.zero_add]

/-- Monopole aggregate matching `struct Monopole` in `tree.rs:99-105`. -/
structure Monopole where
  totalMass : Rat
  com : Vec3
  deriving DecidableEq, Repr

mutual
  /-- Bottom-up mass accumulation matching `sum_w` in `Octree::monopoles` (`tree.rs:463-486`). -/
  def aggregateMass : Octree → Rat
    | .leaf _ ps => listTotalMass ps
    | .internal _ cs => aggregateMassList cs

  def aggregateMassList : List Octree → Rat
    | [] => 0
    | c :: rest => aggregateMass c + aggregateMassList rest
end

mutual
  /-- Bottom-up weighted-position accumulation matching `sum_wx` in `Octree::monopoles`. -/
  def aggregateWeightedPos : Octree → Vec3
    | .leaf _ ps => listWeightedPos ps
    | .internal _ cs => aggregateWeightedPosList cs

  def aggregateWeightedPosList : List Octree → Vec3
    | [] => Vec3.zero
    | c :: rest => (aggregateWeightedPos c).add (aggregateWeightedPosList rest)
end

/-- Node monopole matching `Octree::monopoles` (`tree.rs:490-501`):
    `com = sum_wx / totalMass` when `totalMass ≠ 0`, falling back to `cell.center` otherwise. -/
def monopole (t : Octree) : Monopole :=
  let m := aggregateMass t
  let wx := aggregateWeightedPos t
  let com := if m ≠ 0 then wx.div m else t.cell.center
  ⟨m, com⟩

mutual
  theorem aggregateMass_eq (t : Octree) :
      aggregateMass t = listTotalMass t.particles := by
    cases t with
    | leaf c ps => rfl
    | internal c cs => exact aggregateMassList_eq cs

  theorem aggregateMassList_eq (cs : List Octree) :
      aggregateMassList cs = listTotalMass (particlesList cs) := by
    cases cs with
    | nil => rfl
    | cons c rest =>
      simp [aggregateMassList, particlesList, listTotalMass_append,
            aggregateMass_eq c, aggregateMassList_eq rest]
end

mutual
  theorem aggregateWeightedPos_eq (t : Octree) :
      aggregateWeightedPos t = listWeightedPos t.particles := by
    cases t with
    | leaf c ps => rfl
    | internal c cs => exact aggregateWeightedPosList_eq cs

  theorem aggregateWeightedPosList_eq (cs : List Octree) :
      aggregateWeightedPosList cs = listWeightedPos (particlesList cs) := by
    cases cs with
    | nil => rfl
    | cons c rest =>
      simp [aggregateWeightedPosList, particlesList, listWeightedPos_append,
            aggregateWeightedPos_eq c, aggregateWeightedPosList_eq rest]
end

/-- Monopole mass exactness: bottom-up monopole mass equals the exact sum of masses
    of all particles in the subtree. -/
theorem monopole_mass_exact (t : Octree) :
    (monopole t).totalMass = listTotalMass t.particles :=
  aggregateMass_eq t

/-- Monopole center-of-mass exactness for any subtree with non-zero total mass
    (valid even for signed weights): `totalMass · com = Σ mᵢ xᵢ`. -/
theorem monopole_moment_exact_of_nonzero (t : Octree) (hne : (monopole t).totalMass ≠ 0) :
    Vec3.smul (monopole t).totalMass (monopole t).com = listWeightedPos t.particles := by
  have hm : aggregateMass t ≠ 0 := hne
  change Vec3.smul (aggregateMass t)
    (if aggregateMass t ≠ 0 then (aggregateWeightedPos t).div (aggregateMass t) else t.cell.center) =
    listWeightedPos t.particles
  split
  · rw [Vec3.smul_div_cancel _ _ hm, aggregateWeightedPos_eq]
  · contradiction

/-- Monopole center-of-mass exactness for non-negative particle masses (as required
    by `tree.rs:15`): `totalMass · com = Σ mᵢ xᵢ` unconditionally (including empty or
    zero-mass subtrees). -/
theorem monopole_moment_exact (t : Octree) (hnonneg : ∀ p ∈ t.particles, 0 ≤ p.mass) :
    Vec3.smul (monopole t).totalMass (monopole t).com = listWeightedPos t.particles := by
  by_cases hne : (monopole t).totalMass ≠ 0
  · exact monopole_moment_exact_of_nonzero t hne
  · have hzero : (monopole t).totalMass = 0 := Classical.not_not.mp hne
    have hsum0 : listTotalMass t.particles = 0 := by
      rw [← monopole_mass_exact t]
      exact hzero
    rw [hzero, Vec3.zero_smul, listWeightedPos_eq_zero_of_mass_zero hnonneg hsum0]

/-! ## 8. Theorem (4): `theta = 0` Exact Brute-Force Limit -/

mutual
  /-- At `theta = 0`, the Barnes–Hut traversal never accepts any far cell:
      `far = []` and `near = t.particles` (exact brute-force limit). -/
  theorem traverse_theta_zero (t : Octree) (target : Vec3) :
      traverse t target 0 = (t.particles, []) := by
    unfold traverse
    split
    · rename_i hemp
      have hnil : t.particles = [] := List.isEmpty_iff.mp hemp
      simp [hnil]
    · have hnot : ¬ t.cell.acceptsFar target 0 := Cell.not_acceptsFar_zero t.cell target
      simp only [hnot, ↓reduceIte]
      cases t with
      | leaf c ps =>
        simp [particles]
      | internal c cs =>
        simpa [particles] using traverseList_theta_zero cs target

  theorem traverseList_theta_zero (cs : List Octree) (target : Vec3) :
      traverseList cs target 0 = (particlesList cs, []) := by
    cases cs with
    | nil => rfl
    | cons c rest =>
      simp [traverseList, particlesList, traverse_theta_zero c target,
            traverseList_theta_zero rest target]
end

/-- At `theta = 0`, the far-field list is empty. -/
theorem traverse_theta_zero_far_empty (t : Octree) (target : Vec3) :
    (traverse t target 0).2 = [] := by
  rw [traverse_theta_zero]

/-- At `theta = 0`, the near-field list equals all particles `P` in the tree. -/
theorem traverse_theta_zero_near_eq_all (t : Octree) (target : Vec3) :
    (traverse t target 0).1 = t.particles := by
  rw [traverse_theta_zero]

end Octree

end SoilProof.Octree
