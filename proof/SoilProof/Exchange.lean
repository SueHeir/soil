/-
  Formal verification of LAMMPS-style 6-face particle migration (`exchange`)
  in SOIL (`crates/soil_core/src/comm.rs`, `crates/soil_core/src/domain.rs`).

  Proves over an arbitrary 3D processor grid `Px × Py × Pz` (`Px, Py, Pz ≥ 1`)
  with arbitrary per-axis periodic / non-periodic boundary conditions:
    1. Particle conservation: total particle multiset and total count across all
       ranks are invariant under every single-face exchange, 6-face exchange,
       simultaneous-pack axis exchange, and multi-hop sweep.
    2. Unique ownership: if every particle initially has a unique owner rank,
       every particle belongs to exactly one rank after exchange.
    3. Ownership correctness & multi-hop convergence: single-hop 6-face exchange
       moves every particle within Manhattan/L∞ grid offset `|dx|, |dy|, |dz| ≤ 1`
       to its exact owner; repeated 6-face exchange converges to exact ownership
       for every particle in at most `max(Px, Py, Pz)` sweeps and stays fixed
       thereafter.
    4. Domain geometry bridge: monotone subdomain planes (non-periodic) and
       uniform periodic boxes with `pbc` wrapping uniquely determine each
       in-box particle's owner and agree with the routing classifier.
-/

namespace SoilProof.Exchange

/-! ## 1. 3D Processor Grid and Linear Rank Bijection -/

/-- Cartesian coordinate axis. -/
inductive Axis where
  | x
  | y
  | z
  deriving DecidableEq, Repr

/-- 3D Cartesian processor grid `Px × Py × Pz` with per-axis periodicity flags. -/
structure ProcGrid where
  px : Nat
  py : Nat
  pz : Nat
  hpx : 0 < px
  hpy : 0 < py
  hpz : 0 < pz
  periodicX : Bool
  periodicY : Bool
  periodicZ : Bool
  deriving DecidableEq, Repr

namespace ProcGrid

/-- Number of ranks along axis `a`. -/
def dim (g : ProcGrid) : Axis → Nat
  | .x => g.px
  | .y => g.py
  | .z => g.pz

/-- Every grid dimension is strictly positive. -/
theorem dim_pos (g : ProcGrid) : ∀ a : Axis, 0 < g.dim a
  | .x => g.hpx
  | .y => g.hpy
  | .z => g.hpz

/-- Periodicity flag along axis `a`. -/
def periodic (g : ProcGrid) : Axis → Bool
  | .x => g.periodicX
  | .y => g.periodicY
  | .z => g.periodicZ

/-- Total number of MPI ranks `Px * Py * Pz`. -/
def numRanks (g : ProcGrid) : Nat := g.px * g.py * g.pz

theorem numRanks_pos (g : ProcGrid) : 0 < g.numRanks :=
  Nat.mul_pos (Nat.mul_pos g.hpx g.hpy) g.hpz

/-- Maximum grid extent `max(Px, Py, Pz)`. -/
def maxDim (g : ProcGrid) : Nat := max g.px (max g.py g.pz)

theorem px_le_maxDim (g : ProcGrid) : g.px ≤ g.maxDim :=
  Nat.le_max_left _ _

theorem py_le_maxDim (g : ProcGrid) : g.py ≤ g.maxDim :=
  Nat.le_trans (Nat.le_max_left _ _) (Nat.le_max_right _ _)

theorem pz_le_maxDim (g : ProcGrid) : g.pz ≤ g.maxDim :=
  Nat.le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _)

theorem dim_le_maxDim (g : ProcGrid) : ∀ a : Axis, g.dim a ≤ g.maxDim
  | .x => g.px_le_maxDim
  | .y => g.py_le_maxDim
  | .z => g.pz_le_maxDim

end ProcGrid

/-- 3D rank coordinate `(rx, ry, rz)` in processor grid `g`. -/
structure GridPos (g : ProcGrid) where
  x : Fin g.px
  y : Fin g.py
  z : Fin g.pz
  deriving DecidableEq, Repr

namespace GridPos

variable {g : ProcGrid}

/-- Extract coordinate along axis `a`. -/
def coord (p : GridPos g) : (a : Axis) → Fin (g.dim a)
  | .x => p.x
  | .y => p.y
  | .z => p.z

/-- Update coordinate along axis `a`. -/
def setCoord (p : GridPos g) : (a : Axis) → Fin (g.dim a) → GridPos g
  | .x, v => { p with x := v }
  | .y, v => { p with y := v }
  | .z, v => { p with z := v }

@[simp]
theorem coord_setCoord_same (p : GridPos g) (a : Axis) (v : Fin (g.dim a)) :
    (p.setCoord a v).coord a = v := by
  cases a <;> rfl

theorem coord_setCoord_ne (p : GridPos g) {a b : Axis} (h : a ≠ b) (v : Fin (g.dim a)) :
    (p.setCoord a v).coord b = p.coord b := by
  cases a <;> cases b <;> first | contradiction | rfl

@[simp]
theorem setCoord_coord (p : GridPos g) (a : Axis) :
    p.setCoord a (p.coord a) = p := by
  cases a <;> cases p <;> rfl

@[simp]
theorem setCoord_setCoord (p : GridPos g) (a : Axis) (u v : Fin (g.dim a)) :
    (p.setCoord a u).setCoord a v = p.setCoord a v := by
  cases a <;> cases p <;> rfl

theorem ext_coord {p q : GridPos g}
    (hx : p.x = q.x) (hy : p.y = q.y) (hz : p.z = q.z) : p = q := by
  cases p; cases q; cases hx; cases hy; cases hz; rfl

end GridPos

/-- Linear MPI rank `pos[0] * py * pz + pos[1] * pz + pos[2]` (`pos_to_rank` in `comm.rs`). -/
def posToRank {g : ProcGrid} (p : GridPos g) : Fin g.numRanks :=
  ⟨p.x.val * (g.py * g.pz) + p.y.val * g.pz + p.z.val, by
    have hx := p.x.isLt
    have hy := p.y.isLt
    have hz := p.z.isLt
    have h1 : p.y.val * g.pz + p.z.val < g.py * g.pz := by
      have : (p.y.val + 1) * g.pz ≤ g.py * g.pz := Nat.mul_le_mul_right g.pz hy
      rw [Nat.add_mul, Nat.one_mul] at this
      omega
    have h2 : (p.x.val + 1) * (g.py * g.pz) ≤ g.px * (g.py * g.pz) :=
      Nat.mul_le_mul_right (g.py * g.pz) hx
    rw [Nat.add_mul, Nat.one_mul] at h2
    have hassoc : g.px * (g.py * g.pz) = g.numRanks := by
      unfold ProcGrid.numRanks
      exact (Nat.mul_assoc g.px g.py g.pz).symm
    omega⟩

/-- Inverse mapping from linear MPI rank to 3D grid position (`comm_read_input` in `comm.rs`). -/
def rankToPos (g : ProcGrid) (r : Fin g.numRanks) : GridPos g :=
  { x := ⟨r.val / (g.py * g.pz), by
      have hnum : g.numRanks = (g.py * g.pz) * g.px := by
        unfold ProcGrid.numRanks
        rw [Nat.mul_assoc, Nat.mul_comm g.px]
      have hr : r.val < (g.py * g.pz) * g.px := hnum ▸ r.isLt
      exact Nat.div_lt_of_lt_mul hr⟩
    y := ⟨(r.val / g.pz) % g.py, Nat.mod_lt _ g.hpy⟩
    z := ⟨r.val % g.pz, Nat.mod_lt _ g.hpz⟩ }

theorem rankToPos_posToRank {g : ProcGrid} (p : GridPos g) :
    rankToPos g (posToRank p) = p := by
  have hyz_pos : 0 < g.py * g.pz := Nat.mul_pos g.hpy g.hpz
  have hrem_yz : p.y.val * g.pz + p.z.val < g.py * g.pz := by
    have : (p.y.val + 1) * g.pz ≤ g.py * g.pz := Nat.mul_le_mul_right g.pz p.y.isLt
    rw [Nat.add_mul, Nat.one_mul] at this
    omega
  apply GridPos.ext_coord
  · apply Fin.ext
    simp only [rankToPos, posToRank]
    have hrew : p.x.val * (g.py * g.pz) + p.y.val * g.pz + p.z.val =
        (p.y.val * g.pz + p.z.val) + (g.py * g.pz) * p.x.val := by
      rw [Nat.mul_comm (g.py * g.pz) p.x.val]
      omega
    rw [hrew, Nat.add_mul_div_left _ _ hyz_pos, Nat.div_eq_of_lt hrem_yz, Nat.zero_add]
  · apply Fin.ext
    simp only [rankToPos, posToRank]
    have hrew : p.x.val * (g.py * g.pz) + p.y.val * g.pz + p.z.val =
        p.z.val + g.pz * (p.x.val * g.py + p.y.val) := by
      have : p.x.val * (g.py * g.pz) = g.pz * (p.x.val * g.py) := by
        rw [Nat.mul_comm g.pz, Nat.mul_assoc]
      have : p.y.val * g.pz = g.pz * p.y.val := Nat.mul_comm _ _
      rw [Nat.mul_add]
      omega
    rw [hrew, Nat.add_mul_div_left _ _ g.hpz, Nat.div_eq_of_lt p.z.isLt, Nat.zero_add]
    rw [Nat.add_comm, Nat.mul_comm p.x.val g.py, Nat.add_mul_mod_self_left,
      Nat.mod_eq_of_lt p.y.isLt]
  · apply Fin.ext
    simp only [rankToPos, posToRank]
    have hrew : p.x.val * (g.py * g.pz) + p.y.val * g.pz + p.z.val =
        p.z.val + g.pz * (p.x.val * g.py + p.y.val) := by
      have : p.x.val * (g.py * g.pz) = g.pz * (p.x.val * g.py) := by
        rw [Nat.mul_comm g.pz, Nat.mul_assoc]
      have : p.y.val * g.pz = g.pz * p.y.val := Nat.mul_comm _ _
      rw [Nat.mul_add]
      omega
    rw [hrew, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt p.z.isLt]

theorem posToRank_rankToPos (g : ProcGrid) (r : Fin g.numRanks) :
    posToRank (rankToPos g r) = r := by
  apply Fin.ext
  simp only [posToRank, rankToPos]
  have h1 : r.val / (g.py * g.pz) = (r.val / g.pz) / g.py := by
    rw [Nat.mul_comm g.py g.pz, Nat.div_div_eq_div_mul]
  rw [h1]
  have h2 := Nat.div_add_mod (r.val / g.pz) g.py
  have h3 := Nat.div_add_mod r.val g.pz
  have h4 : ((r.val / g.pz) / g.py) * (g.py * g.pz) + ((r.val / g.pz) % g.py) * g.pz =
      (g.py * ((r.val / g.pz) / g.py) + (r.val / g.pz) % g.py) * g.pz := by
    rw [Nat.add_mul, ← Nat.mul_assoc, Nat.mul_comm ((r.val / g.pz) / g.py) g.py]
  rw [h4, h2, Nat.mul_comm (r.val / g.pz) g.pz, h3]

private theorem nodup_map_of_inj {L : List α} {f : α → β}
    (hinj : ∀ x y, f x = f y → x = y) (hnd : L.Nodup) : (L.map f).Nodup := by
  induction L with
  | nil => simp
  | cons hd tl ih =>
    rw [List.nodup_cons] at hnd
    rw [List.map_cons, List.nodup_cons]
    refine ⟨?_, ih hnd.2⟩
    intro hmem
    rw [List.mem_map] at hmem
    rcases hmem with ⟨y, hy, heq⟩
    have := hinj y hd heq
    subst this
    exact hnd.1 hy

/-- Enumeration of all `Px * Py * Pz` ranks in `g`. -/
def allGridPos (g : ProcGrid) : List (GridPos g) :=
  (List.finRange g.numRanks).map (rankToPos g)

theorem mem_allGridPos {g : ProcGrid} (p : GridPos g) : p ∈ allGridPos g := by
  unfold allGridPos
  rw [List.mem_map]
  exact ⟨posToRank p, List.mem_finRange _, rankToPos_posToRank p⟩

theorem nodup_allGridPos (g : ProcGrid) : (allGridPos g).Nodup := by
  unfold allGridPos
  apply nodup_map_of_inj
  · intro r₁ r₂ h
    have := congrArg posToRank h
    rwa [posToRank_rankToPos, posToRank_rankToPos] at this
  · exact List.nodup_finRange g.numRanks

theorem length_allGridPos (g : ProcGrid) : (allGridPos g).length = g.numRanks := by
  simp [allGridPos]

/-! ## 2. Neighbor Topology (`comm_setup`) -/

/-- Migration face along an axis: low (`-dim`) or high (`+dim`). -/
inductive Face where
  | lo
  | hi
  deriving DecidableEq, Repr

/-- Per-axis routing decision for a particle. -/
inductive Dir where
  | lo
  | keep
  | hi
  deriving DecidableEq, Repr

def Face.toDir : Face → Dir
  | .lo => .lo
  | .hi => .hi

/-- Backward (`-1`) neighbor along a 1D axis of size `n`. -/
def stepLo1D (n : Nat) (hn : 0 < n) (per : Bool) (i : Fin n) : Option (Fin n) :=
  if h : 0 < i.val then
    some ⟨i.val - 1, by omega⟩
  else if per then
    some ⟨n - 1, by omega⟩
  else
    none

/-- Forward (`+1`) neighbor along a 1D axis of size `n`. -/
def stepHi1D (n : Nat) (hn : 0 < n) (per : Bool) (i : Fin n) : Option (Fin n) :=
  if h : i.val + 1 < n then
    some ⟨i.val + 1, h⟩
  else if per then
    some ⟨0, hn⟩
  else
    none

/-- Fundamental 1D topology duality: `j` is `i`'s lo-neighbor iff `i` is `j`'s hi-neighbor. -/
theorem stepLo1D_eq_some_iff_stepHi1D_eq_some (n : Nat) (hn : 0 < n) (per : Bool)
    (i j : Fin n) :
    stepLo1D n hn per i = some j ↔ stepHi1D n hn per j = some i := by
  unfold stepLo1D stepHi1D
  constructor
  · intro h
    by_cases hi : 0 < i.val
    · simp only [hi, ↓reduceDIte, Option.some.injEq] at h
      subst h
      have hj : i.val - 1 + 1 < n := by omega
      simp only [hj, ↓reduceDIte, Option.some.injEq]
      apply Fin.ext; dsimp; omega
    · simp only [hi, ↓reduceDIte] at h
      cases per
      · simp at h
      · simp only [↓reduceIte, Option.some.injEq] at h
        subst h
        have hj : ¬ (n - 1 + 1 < n) := by omega
        simp only [hj, ↓reduceDIte, ↓reduceIte, Option.some.injEq]
        apply Fin.ext; dsimp; omega
  · intro h
    by_cases hj : j.val + 1 < n
    · simp only [hj, ↓reduceDIte, Option.some.injEq] at h
      subst h
      have hi : 0 < j.val + 1 := by omega
      simp only [hi, ↓reduceDIte, Option.some.injEq]
      apply Fin.ext; dsimp
    · simp only [hj, ↓reduceDIte] at h
      cases per
      · simp at h
      · simp only [↓reduceIte, Option.some.injEq] at h
        subst h
        have hi : ¬ (0 < 0) := by omega
        simp only [hi, ↓reduceDIte, ↓reduceIte, Option.some.injEq]
        apply Fin.ext; dsimp; omega

/-- 3D backward (`-dim`) neighbor rank (`swap_directions[0][dim]` in `comm.rs`). -/
def stepLo (g : ProcGrid) (a : Axis) (r : GridPos g) : Option (GridPos g) :=
  (stepLo1D (g.dim a) (g.dim_pos a) (g.periodic a) (r.coord a)).map (r.setCoord a)

/-- 3D forward (`+dim`) neighbor rank (`swap_directions[1][dim]` in `comm.rs`). -/
def stepHi (g : ProcGrid) (a : Axis) (r : GridPos g) : Option (GridPos g) :=
  (stepHi1D (g.dim a) (g.dim_pos a) (g.periodic a) (r.coord a)).map (r.setCoord a)

theorem stepLo_eq_some_iff_stepHi_eq_some (g : ProcGrid) (a : Axis) (r r' : GridPos g) :
    stepLo g a r = some r' ↔ stepHi g a r' = some r := by
  unfold stepLo stepHi
  constructor
  · intro h
    cases hlo : stepLo1D (g.dim a) (g.dim_pos a) (g.periodic a) (r.coord a) with
    | none => simp [hlo] at h
    | some j =>
      simp [hlo] at h
      subst h
      rw [GridPos.coord_setCoord_same]
      have hhi := (stepLo1D_eq_some_iff_stepHi1D_eq_some _ _ _ _ _).mp hlo
      simp [hhi]
  · intro h
    cases hhi : stepHi1D (g.dim a) (g.dim_pos a) (g.periodic a) (r'.coord a) with
    | none => simp [hhi] at h
    | some i =>
      simp [hhi] at h
      subst h
      rw [GridPos.coord_setCoord_same]
      have hlo := (stepLo1D_eq_some_iff_stepHi1D_eq_some _ _ _ _ _).mpr hhi
      simp [hlo]

/-- Destination neighbor for sending on `face` along `a`. -/
def sendNeighbor (g : ProcGrid) (a : Axis) (f : Face) (r : GridPos g) : Option (GridPos g) :=
  match f with
  | .lo => stepLo g a r
  | .hi => stepHi g a r

/-- Source neighbor for receiving on `face` along `a`. -/
def recvNeighbor (g : ProcGrid) (a : Axis) (f : Face) (r : GridPos g) : Option (GridPos g) :=
  match f with
  | .lo => stepHi g a r
  | .hi => stepLo g a r

theorem sendNeighbor_eq_some_iff_recvNeighbor_eq_some (g : ProcGrid) (a : Axis) (f : Face)
    (r r' : GridPos g) :
    sendNeighbor g a f r = some r' ↔ recvNeighbor g a f r' = some r := by
  cases f
  · exact stepLo_eq_some_iff_stepHi_eq_some g a r r'
  · exact (stepLo_eq_some_iff_stepHi_eq_some g a r' r).symm

/-! ## 3. 1D Routing Classification, Distance, and Trajectory Contraction -/

/-- Shortest-path 1D routing decision at rank `r` for a particle with target owner `t`. -/
def classify1D (n : Nat) (per : Bool) (r t : Fin n) : Dir :=
  if r = t then
    .keep
  else if per then
    let fwd := (t.val + n - r.val) % n
    let bwd := (r.val + n - t.val) % n
    if fwd ≤ bwd then .hi else .lo
  else
    if t.val < r.val then .lo else .hi

/-- Grid distance along a 1D axis of size `n` (cyclic shortest-path if periodic,
    absolute difference if non-periodic). -/
def dist1D (n : Nat) (per : Bool) (r t : Fin n) : Nat :=
  if per then
    min ((t.val + n - r.val) % n) ((r.val + n - t.val) % n)
  else
    if r.val ≤ t.val then t.val - r.val else r.val - t.val

/-- Single-face 1D particle step. -/
def moveFace1D (n : Nat) (hn : 0 < n) (per : Bool) (f : Face) (t r : Fin n) : Fin n :=
  if classify1D n per r t = f.toDir then
    match f with
    | .lo => (stepLo1D n hn per r).getD r
    | .hi => (stepHi1D n hn per r).getD r
  else
    r

/-- Single-axis 1D particle step: lo-face followed by hi-face. -/
def moveAxis1D (n : Nat) (hn : 0 < n) (per : Bool) (t r : Fin n) : Fin n :=
  moveFace1D n hn per .hi t (moveFace1D n hn per .lo t r)

/-- Iterated 1D axis step (`k` sweeps). -/
def moveAxis1DIter (n : Nat) (hn : 0 < n) (per : Bool) (t : Fin n) : Nat → Fin n → Fin n
  | 0, r => r
  | k + 1, r => moveAxis1D n hn per t (moveAxis1DIter n hn per t k r)

@[simp]
theorem classify1D_self (n : Nat) (per : Bool) (r : Fin n) :
    classify1D n per r r = .keep := by
  simp [classify1D]

@[simp]
theorem moveFace1D_self (n : Nat) (hn : 0 < n) (per : Bool) (f : Face) (t : Fin n) :
    moveFace1D n hn per f t t = t := by
  cases f <;> simp [moveFace1D, Face.toDir]

@[simp]
theorem moveAxis1D_self (n : Nat) (hn : 0 < n) (per : Bool) (t : Fin n) :
    moveAxis1D n hn per t t = t := by
  simp [moveAxis1D]

theorem dist1D_eq_zero_iff (n : Nat) (per : Bool) (r t : Fin n) :
    dist1D n per r t = 0 ↔ r = t := by
  unfold dist1D
  cases per
  · simp only [Bool.false_eq_true, ↓reduceIte]
    constructor
    · intro h
      apply Fin.ext
      split at h <;> omega
    · intro h; subst h; simp
  · simp only [↓reduceIte, Nat.min_eq_zero_iff]
    have hr := r.isLt
    have ht := t.isLt
    constructor
    · intro h
      apply Fin.ext
      rcases h with h1 | h2
      · have hmod : (t.val + n - r.val) % n = if r.val ≤ t.val then t.val - r.val else t.val + n - r.val := by
          split
          · have : t.val + n - r.val = (t.val - r.val) + n := by omega
            rw [this, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
          · rw [Nat.mod_eq_of_lt (by omega)]
        rw [hmod] at h1
        split at h1 <;> omega
      · have hmod : (r.val + n - t.val) % n = if t.val ≤ r.val then r.val - t.val else r.val + n - t.val := by
          split
          · have : r.val + n - t.val = (r.val - t.val) + n := by omega
            rw [this, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
          · rw [Nat.mod_eq_of_lt (by omega)]
        rw [hmod] at h2
        split at h2 <;> omega
    · intro h; subst h
      left
      have : r.val + n - r.val = n := by omega
      rw [this, Nat.mod_self]

theorem dist1D_lt (n : Nat) (hn : 0 < n) (per : Bool) (r t : Fin n) :
    dist1D n per r t < n := by
  unfold dist1D
  have hr := r.isLt
  have ht := t.isLt
  cases per
  · simp only [Bool.false_eq_true, ↓reduceIte]
    split <;> omega
  · simp only [↓reduceIte]
    exact Nat.lt_of_le_of_lt (Nat.min_le_left _ _) (Nat.mod_lt _ hn)

/-- Helper: cyclic forward distance formula. -/
private theorem mod_sub_eq {n a b : Nat} (ha : a < n) (hb : b < n) :
    (b + n - a) % n = if a ≤ b then b - a else b + n - a := by
  split
  · have : b + n - a = (b - a) + n := by omega
    rw [this, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
  · rw [Nat.mod_eq_of_lt (by omega)]

/-- Safety: a particle classified `.lo` always has a valid lo-neighbor. -/
theorem classify1D_lo_stepLo1D (n : Nat) (hn : 0 < n) (per : Bool) (r t : Fin n)
    (h : classify1D n per r t = .lo) :
    ∃ r', stepLo1D n hn per r = some r' := by
  unfold stepLo1D
  by_cases hr : 0 < r.val
  · exact ⟨⟨r.val - 1, by omega⟩, by simp [hr]⟩
  · cases per
    · unfold classify1D at h
      by_cases hrt : r = t
      · simp [hrt] at h
      · simp only [hrt, ↓reduceIte, Bool.false_eq_true] at h
        split at h
        · omega
        · cases h
    · exact ⟨⟨n - 1, by omega⟩, by simp [hr]⟩

/-- Safety: a particle classified `.hi` always has a valid hi-neighbor. -/
theorem classify1D_hi_stepHi1D (n : Nat) (hn : 0 < n) (per : Bool) (r t : Fin n)
    (h : classify1D n per r t = .hi) :
    ∃ r', stepHi1D n hn per r = some r' := by
  unfold stepHi1D
  by_cases hr : r.val + 1 < n
  · exact ⟨⟨r.val + 1, hr⟩, by simp [hr]⟩
  · cases per
    · unfold classify1D at h
      by_cases hrt : r = t
      · simp [hrt] at h
      · simp only [hrt, ↓reduceIte, Bool.false_eq_true] at h
        split at h
        · cases h
        · have ht := t.isLt
          have hne : r.val ≠ t.val := fun heq => hrt (Fin.ext heq)
          omega
    · exact ⟨⟨0, hn⟩, by simp [hr]⟩

/-- After a particle moves on the lo-face, it is never classified `.hi` at its new rank. -/
theorem classify1D_after_lo_ne_hi (n : Nat) (hn : 0 < n) (per : Bool) (r t r' : Fin n)
    (hlo : classify1D n per r t = .lo) (hstep : stepLo1D n hn per r = some r') :
    classify1D n per r' t ≠ .hi := by
  have hr := r.isLt
  have ht := t.isLt
  have hrt : r ≠ t := by
    intro heq; subst heq; simp at hlo
  cases per
  · -- Non-periodic case
    simp only [classify1D, hrt, ↓reduceIte, Bool.false_eq_true] at hlo
    have htr : t.val < r.val := by split at hlo <;> first | assumption | contradiction
    unfold stepLo1D at hstep
    have hr0 : 0 < r.val := by omega
    simp only [hr0, ↓reduceDIte, Option.some.injEq] at hstep
    subst hstep
    unfold classify1D
    by_cases heq : (⟨r.val - 1, by omega⟩ : Fin n) = t
    · simp [heq]
    · simp only [heq, ↓reduceIte, Bool.false_eq_true]
      have hne : r.val - 1 ≠ t.val := fun h => heq (Fin.ext h)
      have : t.val < r.val - 1 := by omega
      simp [this]
  · -- Periodic case
    simp only [classify1D, hrt, ↓reduceIte] at hlo
    have hlt : (r.val + n - t.val) % n < (t.val + n - r.val) % n := by
      split at hlo
      · cases hlo
      · omega
    have hfwd := mod_sub_eq hr ht
    have hbwd := mod_sub_eq ht hr
    have hne : r.val ≠ t.val := fun h => hrt (Fin.ext h)
    -- Compute r'.val
    have hr'_val : r'.val = if 0 < r.val then r.val - 1 else n - 1 := by
      unfold stepLo1D at hstep
      by_cases h0 : 0 < r.val
      · simp only [h0, ↓reduceDIte, Option.some.injEq] at hstep
        subst hstep; simp [h0]
      · simp only [h0, ↓reduceDIte, ↓reduceIte, Option.some.injEq] at hstep
        subst hstep; simp [h0]
    have hr' := r'.isLt
    unfold classify1D
    by_cases hrt' : r' = t
    · simp [hrt']
    · simp only [hrt', ↓reduceIte]
      have hne' : r'.val ≠ t.val := fun h => hrt' (Fin.ext h)
      have hfwd' := mod_sub_eq hr' ht
      have hbwd' := mod_sub_eq ht hr'
      have hlt' : (r'.val + n - t.val) % n < (t.val + n - r'.val) % n := by
        rw [hfwd, hbwd] at hlt
        rw [hfwd', hbwd']
        split at hr'_val <;> split at hlt <;> split at hlt <;> split <;> split <;> omega
      have hnot : ¬ ((t.val + n - r'.val) % n ≤ (r'.val + n - t.val) % n) := by omega
      simp [hnot]

/-- Fundamental 1D contraction theorem: one axis exchange (lo-face then hi-face)
    reduces `dist1D` by exactly 1 (clamped at 0). -/
theorem dist1D_moveAxis1D (n : Nat) (hn : 0 < n) (per : Bool) (t r : Fin n) :
    dist1D n per (moveAxis1D n hn per t r) t = dist1D n per r t - 1 := by
  by_cases hrt : r = t
  · subst hrt
    simp [moveAxis1D, (dist1D_eq_zero_iff n per r r).mpr rfl]
  have hr := r.isLt
  have ht := t.isLt
  have hne : r.val ≠ t.val := fun h => hrt (Fin.ext h)
  cases hcls : classify1D n per r t with
  | keep =>
    -- Impossible since r ≠ t
    unfold classify1D at hcls
    simp only [hrt, ↓reduceIte] at hcls
    cases per
    · simp only [Bool.false_eq_true, ↓reduceIte] at hcls
      split at hcls <;> cases hcls
    · simp only [↓reduceIte] at hcls
      split at hcls <;> cases hcls
  | lo =>
    obtain ⟨r', hr'⟩ := classify1D_lo_stepLo1D n hn per r t hcls
    have hno_hi := classify1D_after_lo_ne_hi n hn per r t r' hcls hr'
    have hmove : moveAxis1D n hn per t r = r' := by
      unfold moveAxis1D moveFace1D
      simp [Face.toDir, hcls, hr', hno_hi]
    rw [hmove]
    have hr'_lt := r'.isLt
    cases per
    · -- Non-periodic lo step
      simp only [classify1D, hrt, ↓reduceIte, Bool.false_eq_true] at hcls
      have htr : t.val < r.val := by split at hcls <;> first | assumption | contradiction
      unfold stepLo1D at hr'
      have hr0 : 0 < r.val := by omega
      simp only [hr0, ↓reduceDIte, Option.some.injEq] at hr'
      subst hr'
      unfold dist1D
      simp only [Bool.false_eq_true, ↓reduceIte]
      split <;> split <;> omega
    · -- Periodic lo step
      simp only [classify1D, hrt, ↓reduceIte] at hcls
      have hlt : (r.val + n - t.val) % n < (t.val + n - r.val) % n := by
        split at hcls
        · cases hcls
        · omega
      have hr'_val : r'.val = if 0 < r.val then r.val - 1 else n - 1 := by
        unfold stepLo1D at hr'
        by_cases h0 : 0 < r.val
        · simp only [h0, ↓reduceDIte, Option.some.injEq] at hr'
          subst hr'; simp [h0]
        · simp only [h0, ↓reduceDIte, ↓reduceIte, Option.some.injEq] at hr'
          subst hr'; simp [h0]
      unfold dist1D
      simp only [↓reduceIte]
      rw [mod_sub_eq hr'_lt ht, mod_sub_eq ht hr'_lt, mod_sub_eq hr ht, mod_sub_eq ht hr]
      rw [mod_sub_eq hr ht, mod_sub_eq ht hr] at hlt
      split at hr'_val <;> split at hlt <;> split at hlt <;> split <;> split <;> omega
  | hi =>
    obtain ⟨r', hr'⟩ := classify1D_hi_stepHi1D n hn per r t hcls
    have hmove : moveAxis1D n hn per t r = r' := by
      unfold moveAxis1D moveFace1D
      simp [Face.toDir, hcls, hr']
    rw [hmove]
    have hr'_lt := r'.isLt
    cases per
    · -- Non-periodic hi step
      simp only [classify1D, hrt, ↓reduceIte, Bool.false_eq_true] at hcls
      have hrt_lt : r.val < t.val := by
        split at hcls
        · cases hcls
        · omega
      unfold stepHi1D at hr'
      have hr1 : r.val + 1 < n := by omega
      simp only [hr1, ↓reduceDIte, Option.some.injEq] at hr'
      subst hr'
      unfold dist1D
      simp only [Bool.false_eq_true, ↓reduceIte]
      split <;> split <;> omega
    · -- Periodic hi step
      simp only [classify1D, hrt, ↓reduceIte] at hcls
      have hle : (t.val + n - r.val) % n ≤ (r.val + n - t.val) % n := by
        split at hcls
        · assumption
        · cases hcls
      have hr'_val : r'.val = if r.val + 1 < n then r.val + 1 else 0 := by
        unfold stepHi1D at hr'
        by_cases h1 : r.val + 1 < n
        · simp only [h1, ↓reduceDIte, Option.some.injEq] at hr'
          subst hr'; simp [h1]
        · simp only [h1, ↓reduceDIte, ↓reduceIte, Option.some.injEq] at hr'
          subst hr'; simp [h1]
      unfold dist1D
      simp only [↓reduceIte]
      rw [mod_sub_eq hr'_lt ht, mod_sub_eq ht hr'_lt, mod_sub_eq hr ht, mod_sub_eq ht hr]
      rw [mod_sub_eq hr ht, mod_sub_eq ht hr] at hle
      split at hr'_val <;> split at hle <;> split at hle <;> split <;> split <;> omega

theorem dist1D_moveAxis1DIter (n : Nat) (hn : 0 < n) (per : Bool) (t r : Fin n) (k : Nat) :
    dist1D n per (moveAxis1DIter n hn per t k r) t = dist1D n per r t - k := by
  induction k with
  | zero => simp [moveAxis1DIter]
  | succ k ih =>
    simp only [moveAxis1DIter, dist1D_moveAxis1D, ih]
    omega

theorem moveAxis1D_eq_target_of_dist_le_one (n : Nat) (hn : 0 < n) (per : Bool)
    (t r : Fin n) (hd : dist1D n per r t ≤ 1) :
    moveAxis1D n hn per t r = t := by
  rw [← dist1D_eq_zero_iff n per]
  rw [dist1D_moveAxis1D]
  omega

theorem moveAxis1DIter_eq_target (n : Nat) (hn : 0 < n) (per : Bool)
    (t r : Fin n) {k : Nat} (hk : n ≤ k) :
    moveAxis1DIter n hn per t k r = t := by
  rw [← dist1D_eq_zero_iff n per]
  rw [dist1D_moveAxis1DIter]
  have hlt := dist1D_lt n hn per r t
  omega

/-! ## 4. 3D Single-Particle Trajectory (6-Face and Multi-Hop) -/

/-- Single-face 3D trajectory for a particle with target `t` currently at `r`. -/
def moveFace (g : ProcGrid) (a : Axis) (f : Face) (t r : GridPos g) : GridPos g :=
  if classify1D (g.dim a) (g.periodic a) (r.coord a) (t.coord a) = f.toDir then
    (sendNeighbor g a f r).getD r
  else
    r

theorem moveFace_eq_setCoord (g : ProcGrid) (a : Axis) (f : Face) (t r : GridPos g) :
    moveFace g a f t r =
      r.setCoord a (moveFace1D (g.dim a) (g.dim_pos a) (g.periodic a) f (t.coord a) (r.coord a)) := by
  unfold moveFace moveFace1D
  split
  · cases f
    · unfold sendNeighbor stepLo
      cases h : stepLo1D (g.dim a) (g.dim_pos a) (g.periodic a) (r.coord a) <;> simp
    · unfold sendNeighbor stepHi
      cases h : stepHi1D (g.dim a) (g.dim_pos a) (g.periodic a) (r.coord a) <;> simp
  · simp

/-- Single-axis 3D trajectory (lo-face then hi-face along `a`). -/
def moveAxis (g : ProcGrid) (a : Axis) (t r : GridPos g) : GridPos g :=
  moveFace g a .hi t (moveFace g a .lo t r)

theorem moveAxis_eq_setCoord (g : ProcGrid) (a : Axis) (t r : GridPos g) :
    moveAxis g a t r =
      r.setCoord a (moveAxis1D (g.dim a) (g.dim_pos a) (g.periodic a) (t.coord a) (r.coord a)) := by
  unfold moveAxis moveAxis1D
  rw [moveFace_eq_setCoord, moveFace_eq_setCoord]
  simp

/-- Full 6-face 3D trajectory: X (lo, hi), then Y (lo, hi), then Z (lo, hi). -/
def move6Face (g : ProcGrid) (t r : GridPos g) : GridPos g :=
  moveAxis g .z t (moveAxis g .y t (moveAxis g .x t r))

theorem move6Face_coords (g : ProcGrid) (t r : GridPos g) :
    move6Face g t r =
      { x := moveAxis1D g.px g.hpx g.periodicX t.x r.x
        y := moveAxis1D g.py g.hpy g.periodicY t.y r.y
        z := moveAxis1D g.pz g.hpz g.periodicZ t.z r.z } := by
  unfold move6Face
  rw [moveAxis_eq_setCoord, moveAxis_eq_setCoord, moveAxis_eq_setCoord]
  rfl

/-- Iterated 6-face 3D trajectory (`k` sweeps). -/
def moveSweeps (g : ProcGrid) (t : GridPos g) : Nat → GridPos g → GridPos g
  | 0, r => r
  | k + 1, r => move6Face g t (moveSweeps g t k r)

theorem moveSweeps_coords (g : ProcGrid) (t r : GridPos g) (k : Nat) :
    moveSweeps g t k r =
      { x := moveAxis1DIter g.px g.hpx g.periodicX t.x k r.x
        y := moveAxis1DIter g.py g.hpy g.periodicY t.y k r.y
        z := moveAxis1DIter g.pz g.hpz g.periodicZ t.z k r.z } := by
  induction k with
  | zero => cases r; rfl
  | succ k ih =>
    simp only [moveSweeps, ih, move6Face_coords, moveAxis1DIter]

/-- Target owner `t` lies at signed grid offset `(dx, dy, dz)` from starting rank `r`. -/
def AtGridOffset1D (n : Nat) (per : Bool) (r t : Fin n) (d : Int) : Prop :=
  if per then
    ((r.val : Int) + d) % (n : Int) = (t.val : Int)
  else
    (r.val : Int) + d = (t.val : Int)

theorem dist1D_le_one_of_offset (n : Nat) (hn : 0 < n) (per : Bool)
    (r t : Fin n) (d : Int) (hd : -1 ≤ d ∧ d ≤ 1)
    (hoff : AtGridOffset1D n per r t d) :
    dist1D n per r t ≤ 1 := by
  unfold AtGridOffset1D at hoff
  unfold dist1D
  have hr := r.isLt
  have ht := t.isLt
  cases per
  · simp only [Bool.false_eq_true, ↓reduceIte] at hoff ⊢
    split <;> omega
  · simp only [↓reduceIte] at hoff ⊢
    rw [mod_sub_eq hr ht, mod_sub_eq ht hr]
    have hcases : d = -1 ∨ d = 0 ∨ d = 1 := by omega
    rcases hcases with rfl | rfl | rfl
    · -- d = -1
      have ht_val : t.val = if 0 < r.val then r.val - 1 else n - 1 := by
        split
        · have : ((r.val : Int) + -1) % (n : Int) = (r.val : Int) - 1 :=
            Int.emod_eq_of_lt (by omega) (by omega)
          omega
        · have h0 : r.val = 0 := by omega
          rw [h0] at hoff
          have hmod : ((0 : Nat) + -1 : Int) % (n : Int) = (n : Int) - 1 := by
            have h1 : ((0 : Nat) + -1 : Int) = ((n : Int) - 1) + (-1) * (n : Int) := by omega
            rw [h1, Int.add_mul_emod_self_right, Int.emod_eq_of_lt (by omega) (by omega)]
          omega
      split at ht_val <;> split <;> split <;> omega
    · -- d = 0
      have : ((r.val : Int) + 0) % (n : Int) = (r.val : Int) :=
        Int.emod_eq_of_lt (by omega) (by omega)
      have hrt : r.val = t.val := by omega
      split <;> split <;> omega
    · -- d = 1
      have ht_val : t.val = if r.val + 1 < n then r.val + 1 else 0 := by
        split
        · have : ((r.val : Int) + 1) % (n : Int) = (r.val : Int) + 1 :=
            Int.emod_eq_of_lt (by omega) (by omega)
          omega
        · have hmax : r.val + 1 = n := by omega
          have : ((r.val : Int) + 1) % (n : Int) = 0 := by
            have : (r.val : Int) + 1 = (n : Int) := by omega
            rw [this, Int.emod_self]
          omega
      split at ht_val <;> split <;> split <;> omega

/-- Single-hop 6-face trajectory exactness for `|dx|, |dy|, |dz| ≤ 1`. -/
theorem move6Face_single_hop_exact (g : ProcGrid) (r t : GridPos g) (dx dy dz : Int)
    (hdx : -1 ≤ dx ∧ dx ≤ 1) (hdy : -1 ≤ dy ∧ dy ≤ 1) (hdz : -1 ≤ dz ∧ dz ≤ 1)
    (hx : AtGridOffset1D g.px g.periodicX r.x t.x dx)
    (hy : AtGridOffset1D g.py g.periodicY r.y t.y dy)
    (hz : AtGridOffset1D g.pz g.periodicZ r.z t.z dz) :
    move6Face g t r = t := by
  rw [move6Face_coords]
  apply GridPos.ext_coord
  · exact moveAxis1D_eq_target_of_dist_le_one g.px g.hpx g.periodicX t.x r.x
      (dist1D_le_one_of_offset g.px g.hpx g.periodicX r.x t.x dx hdx hx)
  · exact moveAxis1D_eq_target_of_dist_le_one g.py g.hpy g.periodicY t.y r.y
      (dist1D_le_one_of_offset g.py g.hpy g.periodicY r.y t.y dy hdy hy)
  · exact moveAxis1D_eq_target_of_dist_le_one g.pz g.hpz g.periodicZ t.z r.z
      (dist1D_le_one_of_offset g.pz g.hpz g.periodicZ r.z t.z dz hdz hz)

/-- Multi-hop 6-face trajectory converges in at most `max(Px, Py, Pz)` sweeps. -/
theorem moveSweeps_converges (g : ProcGrid) (r t : GridPos g) {k : Nat}
    (hk : g.maxDim ≤ k) :
    moveSweeps g t k r = t := by
  rw [moveSweeps_coords]
  apply GridPos.ext_coord
  · exact moveAxis1DIter_eq_target g.px g.hpx g.periodicX t.x r.x
      (Nat.le_trans g.px_le_maxDim hk)
  · exact moveAxis1DIter_eq_target g.py g.hpy g.periodicY t.y r.y
      (Nat.le_trans g.py_le_maxDim hk)
  · exact moveAxis1DIter_eq_target g.pz g.hpz g.periodicZ t.z r.z
      (Nat.le_trans g.pz_le_maxDim hk)

/-- Once at target `t`, `move6Face` is a fixed point. -/
theorem move6Face_fixed (g : ProcGrid) (t : GridPos g) :
    move6Face g t t = t := by
  rw [move6Face_coords]
  apply GridPos.ext_coord <;> exact moveAxis1D_self _ _ _ _

/-! ## 5. Distributed State and 6-Face Particle Exchange -/

/-- Distributed particle state: local particle list owned by each rank. -/
abbrev DistState (g : ProcGrid) (P : Type) := GridPos g → List P

/-- Outgoing predicate on rank `r` for face `f` along axis `a`. -/
def isOutgoing (g : ProcGrid) (a : Axis) (f : Face) (target : P → GridPos g)
    (r : GridPos g) (p : P) : Bool :=
  (sendNeighbor g a f r).isSome &&
    decide (classify1D (g.dim a) (g.periodic a) (r.coord a) ((target p).coord a) = f.toDir)

/-- Particles sent out of rank `r` across face `f` along axis `a`. -/
def faceOutgoing (g : ProcGrid) (a : Axis) (f : Face) (target : P → GridPos g)
    (st : DistState g P) (r : GridPos g) : List P :=
  (st r).filter (isOutgoing g a f target r)

/-- Particles retained on rank `r` during face `f` exchange along axis `a`. -/
def faceStayed (g : ProcGrid) (a : Axis) (f : Face) (target : P → GridPos g)
    (st : DistState g P) (r : GridPos g) : List P :=
  (st r).filter (fun p => !isOutgoing g a f target r p)

/-- Particles received onto rank `r` from `recvNeighbor g a f r`. -/
def faceIncoming (g : ProcGrid) (a : Axis) (f : Face) (target : P → GridPos g)
    (st : DistState g P) (r : GridPos g) : List P :=
  match recvNeighbor g a f r with
  | some src => faceOutgoing g a f target st src
  | none => []

/-- Single-face particle exchange across face `f` along axis `a`. -/
def exchangeFace (g : ProcGrid) (a : Axis) (f : Face) (target : P → GridPos g)
    (st : DistState g P) : DistState g P :=
  fun r => faceStayed g a f target st r ++ faceIncoming g a f target st r

/-- Single-axis particle exchange: lo-face followed by hi-face along axis `a`. -/
def exchangeAxis (g : ProcGrid) (a : Axis) (target : P → GridPos g)
    (st : DistState g P) : DistState g P :=
  exchangeFace g a .hi target (exchangeFace g a .lo target st)

/-- Full LAMMPS-style 6-face exchange: X (lo, hi), then Y (lo, hi), then Z (lo, hi). -/
def exchange6Face (g : ProcGrid) (target : P → GridPos g)
    (st : DistState g P) : DistState g P :=
  exchangeAxis g .z target (exchangeAxis g .y target (exchangeAxis g .x target st))

/-- Multi-hop exchange: `k` consecutive 6-face sweeps. -/
def exchangeMultiHop (g : ProcGrid) (target : P → GridPos g) :
    Nat → DistState g P → DistState g P
  | 0, st => st
  | k + 1, st => exchange6Face g target (exchangeMultiHop g target k st)

/-- Simultaneous-pack axis exchange matching `crates/soil_core/src/comm.rs`:
    both `lo` and `hi` buffers are packed from `st` before either swap runs,
    then lo-receives (from hi-neighbor) and hi-receives (from lo-neighbor) are appended. -/
def exchangeAxisSimultaneous (g : ProcGrid) (a : Axis) (target : P → GridPos g)
    (st : DistState g P) : DistState g P :=
  fun r =>
    let kept := (st r).filter (fun p =>
      !isOutgoing g a .lo target r p && !isOutgoing g a .hi target r p)
    let fromHi := faceIncoming g a .lo target st r
    let fromLo := faceIncoming g a .hi target st r
    kept ++ fromHi ++ fromLo

/-! ## 6. Multiset & Count Conservation (Theorem Group 1) -/

/-- Flattened global list of all particles across all ranks. -/
def allParticles (g : ProcGrid) (st : DistState g P) : List P :=
  ((allGridPos g).map st).flatten

/-- Total multiplicity of particle `p` across all ranks. -/
def globalCount (g : ProcGrid) [DecidableEq P] (st : DistState g P) (p : P) : Nat :=
  ((allGridPos g).map (fun r => (st r).count p)).sum

/-- Total number of particles across all ranks. -/
def totalParticles (g : ProcGrid) (st : DistState g P) : Nat :=
  ((allGridPos g).map (fun r => (st r).length)).sum

private theorem count_flatten [DecidableEq α] (L : List (List α)) (x : α) :
    L.flatten.count x = (L.map (fun l => l.count x)).sum := by
  induction L with
  | nil => simp
  | cons hd tl ih => simp [List.count_append, ih]

theorem allParticles_count_eq_globalCount (g : ProcGrid) [DecidableEq P]
    (st : DistState g P) (p : P) :
    (allParticles g st).count p = globalCount g st p := by
  unfold allParticles globalCount
  rw [count_flatten, List.map_map]
  rfl

theorem allParticles_length_eq_totalParticles (g : ProcGrid) (st : DistState g P) :
    (allParticles g st).length = totalParticles g st := by
  unfold allParticles totalParticles
  rw [List.length_flatten, List.map_map]
  rfl

private theorem list_count_filter_add_not [DecidableEq α] (l : List α) (pred : α → Bool) (x : α) :
    (l.filter (fun y => !pred y)).count x + (l.filter pred).count x = l.count x := by
  induction l with
  | nil => simp
  | cons hd tl ih =>
    cases h : pred hd <;> simp only [List.filter_cons, h, Bool.not_false, Bool.not_true,
      ↓reduceIte, Bool.false_eq_true, List.count_cons] <;> omega

private theorem list_length_filter_add_not (l : List α) (pred : α → Bool) :
    (l.filter (fun y => !pred y)).length + (l.filter pred).length = l.length := by
  induction l with
  | nil => simp
  | cons hd tl ih =>
    cases h : pred hd <;> simp [h] <;> omega

private theorem sum_map_add (L : List α) (f h : α → Nat) :
    (L.map (fun x => f x + h x)).sum = (L.map f).sum + (L.map h).sum := by
  induction L with
  | nil => simp
  | cons hd tl ih =>
    simp only [List.map_cons, List.sum_cons, ih]
    omega

private def optionNat {β : Type} (v : β → Nat) : Option β → Nat
  | some y => v y
  | none => 0

private theorem sum_filterMap_option {α β : Type} (L : List α) (f : α → Option β) (v : β → Nat) :
    (L.map (fun x => optionNat v (f x))).sum =
      ((L.filterMap f).map v).sum := by
  induction L with
  | nil => simp
  | cons hd tl ih =>
    simp only [List.map_cons, List.sum_cons, List.filterMap_cons]
    cases h : f hd with
    | none => rw [ih]; simp [optionNat]
    | some y => rw [ih]; simp [optionNat]

private theorem sum_filter_eq_of_zero {α : Type} (L : List α) (p : α → Bool) (v : α → Nat)
    (hz : ∀ x, p x = false → v x = 0) :
    ((L.filter p).map v).sum = (L.map v).sum := by
  induction L with
  | nil => simp
  | cons hd tl ih =>
    cases h : p hd
    · simp [h, hz hd h, ih]
    · simp [h, ih]

private theorem nodup_filter {α : Type} {L : List α} (p : α → Bool) (hnd : L.Nodup) :
    (L.filter p).Nodup := by
  induction L with
  | nil => simp
  | cons hd tl ih =>
    rw [List.nodup_cons] at hnd
    cases h : p hd
    · simp [h, ih hnd.2]
    · simp only [List.filter_cons, h, ↓reduceIte, List.nodup_cons]
      exact ⟨fun hm => hnd.1 (List.mem_filter.mp hm).1, ih hnd.2⟩

private theorem perm_sum_eq {l₁ l₂ : List Nat} (h : l₁.Perm l₂) : l₁.sum = l₂.sum := by
  induction h with
  | nil => rfl
  | cons _ _ ih => simp only [List.sum_cons, ih]
  | swap x y l => simp only [List.sum_cons]; omega
  | trans _ _ ih₁ ih₂ => exact ih₁.trans ih₂

private theorem nodup_filterMap_of_inj {L : List α} {f : α → Option β}
    (hnd : L.Nodup) (hinj : ∀ x₁ x₂ y, f x₁ = some y → f x₂ = some y → x₁ = x₂) :
    (L.filterMap f).Nodup := by
  induction L with
  | nil => simp
  | cons hd tl ih =>
    rw [List.nodup_cons] at hnd
    have ihtl := ih hnd.2
    cases h : f hd with
    | none => simp [h, ihtl]
    | some y =>
      simp only [List.filterMap_cons, h, List.nodup_cons]
      refine ⟨?_, ihtl⟩
      intro hmem
      rw [List.mem_filterMap] at hmem
      rcases hmem with ⟨x, hx, hfx⟩
      have heq := hinj hd x y h hfx
      subst heq
      exact hnd.1 hx

private theorem perm_of_nodup_same_mem [DecidableEq α] {l₁ l₂ : List α}
    (h₁ : l₁.Nodup) (h₂ : l₂.Nodup) (hmem : ∀ x, x ∈ l₁ ↔ x ∈ l₂) :
    l₁.Perm l₂ := by
  rw [List.perm_iff_count]
  intro x
  by_cases hx : x ∈ l₁
  · have hx₂ : x ∈ l₂ := (hmem x).mp hx
    rw [List.Nodup.count h₁, List.Nodup.count h₂]
    simp [hx, hx₂]
  · have hx₂ : x ∉ l₂ := fun h => hx ((hmem x).mpr h)
    rw [List.count_eq_zero.mpr hx, List.count_eq_zero.mpr hx₂]

/-- Reindexing a sum over all ranks along the `sendNeighbor` / `recvNeighbor` partial bijection. -/
private theorem sum_recvNeighbor_eq_sum (g : ProcGrid) (a : Axis) (f : Face)
    (v : GridPos g → Nat) (hz : ∀ r, sendNeighbor g a f r = none → v r = 0) :
    ((allGridPos g).map (fun r =>
      match recvNeighbor g a f r with
      | some src => v src
      | none => 0)).sum =
    ((allGridPos g).map v).sum := by
  have hfm : ((allGridPos g).map (fun r =>
      match recvNeighbor g a f r with
      | some src => v src
      | none => 0)).sum = (((allGridPos g).filterMap (recvNeighbor g a f)).map v).sum := by
    have hfun : (fun r => match recvNeighbor g a f r with | some src => v src | none => 0) =
        (fun x => optionNat v (recvNeighbor g a f x)) := by
      funext x; cases recvNeighbor g a f x <;> rfl
    rw [hfun]
    exact sum_filterMap_option (allGridPos g) (recvNeighbor g a f) v
  rw [hfm]
  let R := (allGridPos g).filterMap (recvNeighbor g a f)
  let S := (allGridPos g).filter (fun r => (sendNeighbor g a f r).isSome)
  have hndR : R.Nodup := by
    apply nodup_filterMap_of_inj (nodup_allGridPos g)
    intro r₁ r₂ src h₁ h₂
    have hs₁ := (sendNeighbor_eq_some_iff_recvNeighbor_eq_some g a f src r₁).mpr h₁
    have hs₂ := (sendNeighbor_eq_some_iff_recvNeighbor_eq_some g a f src r₂).mpr h₂
    rw [hs₁] at hs₂
    exact Option.some.inj hs₂
  have hndS : S.Nodup := nodup_filter _ (nodup_allGridPos g)
  have hmem : ∀ src, src ∈ R ↔ src ∈ S := by
    intro src
    constructor
    · intro h
      rw [List.mem_filterMap] at h
      rcases h with ⟨r, _, hr⟩
      have hs := (sendNeighbor_eq_some_iff_recvNeighbor_eq_some g a f src r).mpr hr
      rw [List.mem_filter]
      exact ⟨mem_allGridPos src, by simp [hs]⟩
    · intro h
      rw [List.mem_filter] at h
      cases hs : sendNeighbor g a f src with
      | none => simp [hs] at h
      | some r =>
        rw [List.mem_filterMap]
        exact ⟨r, mem_allGridPos r,
          (sendNeighbor_eq_some_iff_recvNeighbor_eq_some g a f src r).mp hs⟩
  have hperm : R.Perm S := perm_of_nodup_same_mem hndR hndS hmem
  have hsum_perm : (R.map v).sum = (S.map v).sum := perm_sum_eq (hperm.map v)
  rw [show ((allGridPos g).filterMap (recvNeighbor g a f)).map v = R.map v from rfl, hsum_perm]
  apply sum_filter_eq_of_zero
  intro r hr
  cases hs : sendNeighbor g a f r with
  | none => exact hz r hs
  | some _ => simp [hs] at hr

/-- Theorem 1a: Single-face exchange preserves the global multiplicity of every particle. -/
theorem globalCount_exchangeFace (g : ProcGrid) [DecidableEq P] (a : Axis) (f : Face)
    (target : P → GridPos g) (st : DistState g P) (p : P) :
    globalCount g (exchangeFace g a f target st) p = globalCount g st p := by
  unfold globalCount exchangeFace
  have h1 : (allGridPos g).map (fun r => (faceStayed g a f target st r ++ faceIncoming g a f target st r).count p) =
      (allGridPos g).map (fun r => (faceStayed g a f target st r).count p + (faceIncoming g a f target st r).count p) := by
    apply List.map_congr_left
    intro r _
    exact List.count_append
  rw [h1, sum_map_add]
  have hinc : ((allGridPos g).map (fun r => (faceIncoming g a f target st r).count p)).sum =
      ((allGridPos g).map (fun r => (faceOutgoing g a f target st r).count p)).sum := by
    have hrew : (allGridPos g).map (fun r => (faceIncoming g a f target st r).count p) =
        (allGridPos g).map (fun r =>
          match recvNeighbor g a f r with
          | some src => (faceOutgoing g a f target st src).count p
          | none => 0) := by
      apply List.map_congr_left
      intro r _
      unfold faceIncoming
      cases recvNeighbor g a f r <;> simp
    rw [hrew]
    apply sum_recvNeighbor_eq_sum
    intro r hr
    unfold faceOutgoing isOutgoing
    have hnil : (st r).filter (fun p => (sendNeighbor g a f r).isSome &&
        decide (classify1D (g.dim a) (g.periodic a) (r.coord a) ((target p).coord a) = f.toDir)) = [] := by
      rw [List.filter_eq_nil_iff]
      intro q _; simp [hr]
    rw [hnil]; rfl
  rw [hinc, ← sum_map_add]
  congr 1
  apply List.map_congr_left
  intro r _
  exact list_count_filter_add_not (st r) (isOutgoing g a f target r) p

/-- Theorem 1b: Single-face exchange preserves the global particle multiset (`List.Perm`). -/
theorem allParticles_perm_exchangeFace (g : ProcGrid) [DecidableEq P] (a : Axis) (f : Face)
    (target : P → GridPos g) (st : DistState g P) :
    (allParticles g (exchangeFace g a f target st)).Perm (allParticles g st) := by
  rw [List.perm_iff_count]
  intro p
  rw [allParticles_count_eq_globalCount, allParticles_count_eq_globalCount]
  exact globalCount_exchangeFace g a f target st p

/-- Theorem 1c: Single-face exchange preserves total particle count across all ranks. -/
theorem totalParticles_exchangeFace (g : ProcGrid) (a : Axis) (f : Face)
    (target : P → GridPos g) (st : DistState g P) :
    totalParticles g (exchangeFace g a f target st) = totalParticles g st := by
  unfold totalParticles exchangeFace
  have h1 : (allGridPos g).map (fun r => (faceStayed g a f target st r ++ faceIncoming g a f target st r).length) =
      (allGridPos g).map (fun r => (faceStayed g a f target st r).length + (faceIncoming g a f target st r).length) := by
    apply List.map_congr_left
    intro r _
    exact List.length_append
  rw [h1, sum_map_add]
  have hinc : ((allGridPos g).map (fun r => (faceIncoming g a f target st r).length)).sum =
      ((allGridPos g).map (fun r => (faceOutgoing g a f target st r).length)).sum := by
    have hrew : (allGridPos g).map (fun r => (faceIncoming g a f target st r).length) =
        (allGridPos g).map (fun r =>
          match recvNeighbor g a f r with
          | some src => (faceOutgoing g a f target st src).length
          | none => 0) := by
      apply List.map_congr_left
      intro r _
      unfold faceIncoming
      cases recvNeighbor g a f r <;> simp
    rw [hrew]
    apply sum_recvNeighbor_eq_sum
    intro r hr
    unfold faceOutgoing isOutgoing
    have hnil : (st r).filter (fun p => (sendNeighbor g a f r).isSome &&
        decide (classify1D (g.dim a) (g.periodic a) (r.coord a) ((target p).coord a) = f.toDir)) = [] := by
      rw [List.filter_eq_nil_iff]
      intro q _; simp [hr]
    rw [hnil]; rfl
  rw [hinc, ← sum_map_add]
  congr 1
  apply List.map_congr_left
  intro r _
  exact list_length_filter_add_not (st r) (isOutgoing g a f target r)

/-- Single-axis exchange preserves global particle multiset. -/
theorem allParticles_perm_exchangeAxis (g : ProcGrid) [DecidableEq P] (a : Axis)
    (target : P → GridPos g) (st : DistState g P) :
    (allParticles g (exchangeAxis g a target st)).Perm (allParticles g st) :=
  (allParticles_perm_exchangeFace g a .hi target _).trans
    (allParticles_perm_exchangeFace g a .lo target st)

/-- Theorem 1d: 6-face exchange preserves global particle multiset (`List.Perm`). -/
theorem allParticles_perm_exchange6Face (g : ProcGrid) [DecidableEq P]
    (target : P → GridPos g) (st : DistState g P) :
    (allParticles g (exchange6Face g target st)).Perm (allParticles g st) :=
  (allParticles_perm_exchangeAxis g .z target _).trans
    ((allParticles_perm_exchangeAxis g .y target _).trans
      (allParticles_perm_exchangeAxis g .x target st))

/-- Theorem 1e: 6-face exchange preserves per-particle global multiplicity. -/
theorem globalCount_exchange6Face (g : ProcGrid) [DecidableEq P]
    (target : P → GridPos g) (st : DistState g P) (p : P) :
    globalCount g (exchange6Face g target st) p = globalCount g st p := by
  rw [← allParticles_count_eq_globalCount, ← allParticles_count_eq_globalCount]
  exact (allParticles_perm_exchange6Face g target st).count_eq p

/-- Theorem 1f: 6-face exchange preserves total particle count. -/
theorem totalParticles_exchange6Face (g : ProcGrid)
    (target : P → GridPos g) (st : DistState g P) :
    totalParticles g (exchange6Face g target st) = totalParticles g st := by
  unfold exchange6Face exchangeAxis
  rw [totalParticles_exchangeFace, totalParticles_exchangeFace,
      totalParticles_exchangeFace, totalParticles_exchangeFace,
      totalParticles_exchangeFace, totalParticles_exchangeFace]

/-- Theorem 1g: Multi-hop exchange (`k` sweeps) preserves global particle multiset. -/
theorem allParticles_perm_exchangeMultiHop (g : ProcGrid) [DecidableEq P]
    (target : P → GridPos g) (k : Nat) (st : DistState g P) :
    (allParticles g (exchangeMultiHop g target k st)).Perm (allParticles g st) := by
  induction k with
  | zero => exact List.Perm.refl _
  | succ k ih =>
    exact (allParticles_perm_exchange6Face g target _).trans ih

/-- Theorem 1h: Multi-hop exchange (`k` sweeps) preserves per-particle global multiplicity. -/
theorem globalCount_exchangeMultiHop (g : ProcGrid) [DecidableEq P]
    (target : P → GridPos g) (k : Nat) (st : DistState g P) (p : P) :
    globalCount g (exchangeMultiHop g target k st) p = globalCount g st p := by
  rw [← allParticles_count_eq_globalCount, ← allParticles_count_eq_globalCount]
  exact (allParticles_perm_exchangeMultiHop g target k st).count_eq p

/-- Theorem 1i: Multi-hop exchange (`k` sweeps) preserves total particle count. -/
theorem totalParticles_exchangeMultiHop (g : ProcGrid)
    (target : P → GridPos g) (k : Nat) (st : DistState g P) :
    totalParticles g (exchangeMultiHop g target k st) = totalParticles g st := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [exchangeMultiHop, totalParticles_exchange6Face, ih]

/-- Equivalence with `comm.rs` simultaneous-pack axis exchange:
    every rank receives the exact same particle multiset under sequential
    lo-then-hi face exchange as under simultaneous-pack axis exchange. -/
theorem exchangeAxis_perm_simultaneous (g : ProcGrid) [DecidableEq P] (a : Axis)
    (target : P → GridPos g) (st : DistState g P) (r : GridPos g) :
    (exchangeAxis g a target st r).Perm (exchangeAxisSimultaneous g a target st r) := by
  -- Show that particles received on the lo-face are never re-sent on the hi-face.
  have hno_hi_on_lo_inc : ∀ r' p, p ∈ faceIncoming g a .lo target st r' →
      isOutgoing g a .hi target r' p = false := by
    intro r' p hmem
    unfold faceIncoming at hmem
    cases hrecv : recvNeighbor g a .lo r' with
    | none => simp [hrecv] at hmem
    | some src =>
      simp only [hrecv] at hmem
      unfold faceOutgoing at hmem
      rw [List.mem_filter] at hmem
      unfold isOutgoing at hmem ⊢
      have hcls : classify1D (g.dim a) (g.periodic a) (src.coord a) ((target p).coord a) = .lo := by
        have := hmem.2
        simp only [Bool.and_eq_true, Face.toDir] at this
        exact of_decide_eq_true this.2
      have hstep : stepLo g a src = some r' :=
        (sendNeighbor_eq_some_iff_recvNeighbor_eq_some g a .lo src r').mpr hrecv
      unfold stepLo at hstep
      cases hstep1 : stepLo1D (g.dim a) (g.dim_pos a) (g.periodic a) (src.coord a) with
      | none => simp [hstep1] at hstep
      | some j =>
        simp only [hstep1, Option.map_some, Option.some.injEq] at hstep
        subst hstep
        rw [GridPos.coord_setCoord_same]
        have hne := classify1D_after_lo_ne_hi (g.dim a) (g.dim_pos a) (g.periodic a)
          (src.coord a) ((target p).coord a) j hcls hstep1
        simp [Face.toDir, hne]
  have hlo_hi_disj : ∀ r' p,
      isOutgoing g a .lo target r' p = true → isOutgoing g a .hi target r' p = false := by
    intro r' p hlo
    unfold isOutgoing at hlo ⊢
    simp only [Bool.and_eq_true, Face.toDir] at hlo
    have hcls : classify1D (g.dim a) (g.periodic a) (r'.coord a) ((target p).coord a) = .lo :=
      of_decide_eq_true hlo.2
    simp [Face.toDir, hcls]
  -- Simplify exchangeAxis using the above two facts.
  have hstayed : faceStayed g a .hi target (exchangeFace g a .lo target st) r =
      (st r).filter (fun p => !isOutgoing g a .lo target r p && !isOutgoing g a .hi target r p) ++
      faceIncoming g a .lo target st r := by
    unfold faceStayed exchangeFace faceStayed
    rw [List.filter_append, List.filter_filter]
    congr 1
    · apply List.filter_congr
      intro p _
      cases isOutgoing g a .lo target r p <;> cases isOutgoing g a .hi target r p <;> rfl
    · rw [List.filter_eq_self]
      intro p hp
      simp [hno_hi_on_lo_inc r p hp]
  have hincoming : faceIncoming g a .hi target (exchangeFace g a .lo target st) r =
      faceIncoming g a .hi target st r := by
    unfold faceIncoming
    cases hrecv : recvNeighbor g a .hi r with
    | none => rfl
    | some src =>
      dsimp only
      unfold faceOutgoing exchangeFace faceStayed
      rw [List.filter_append, List.filter_filter]
      have h1 : (faceIncoming g a .lo target st src).filter (isOutgoing g a .hi target src) = [] := by
        rw [List.filter_eq_nil_iff]
        intro p hp
        simp [hno_hi_on_lo_inc src p hp]
      rw [h1, List.append_nil]
      apply List.filter_congr
      intro p _
      by_cases hhi : isOutgoing g a .hi target src p = true
      · have hnotlo : isOutgoing g a .lo target src p = false := by
          cases hlo : isOutgoing g a .lo target src p
          · rfl
          · exfalso; have := hlo_hi_disj src p hlo; rw [hhi] at this; cases this
        simp [hhi, hnotlo]
      · simp at hhi
        simp [hhi]
  have heq : exchangeAxis g a target st r = exchangeAxisSimultaneous g a target st r := by
    change faceStayed g a .hi target (exchangeFace g a .lo target st) r ++
      faceIncoming g a .hi target (exchangeFace g a .lo target st) r = _
    rw [hstayed, hincoming]
    rfl
  rw [heq]

/-! ## 7. Unique Ownership (Theorem Group 2) -/

/-- Particle `p` is owned by a unique rank in distributed state `st` (count 1 on
    one rank, count 0 on every other rank). -/
def UniqueOwner (g : ProcGrid) [DecidableEq P] (st : DistState g P) (p : P) : Prop :=
  ∃ r : GridPos g, (st r).count p = 1 ∧ ∀ r' : GridPos g, r' ≠ r → (st r').count p = 0

private theorem sum_nat_eq_zero_iff (L : List Nat) :
    L.sum = 0 ↔ ∀ x ∈ L, x = 0 := by
  induction L with
  | nil => simp
  | cons hd tl ih =>
    simp only [List.sum_cons, List.mem_cons]
    constructor
    · intro h x hx
      rcases hx with rfl | hxtl
      · omega
      · exact (ih.mp (by omega)) x hxtl
    · intro h
      have h1 : hd = 0 := h hd (Or.inl rfl)
      have h2 : tl.sum = 0 := ih.mpr (fun x hx => h x (Or.inr hx))
      omega

private theorem sum_eq_one_iff_exists_unique {α : Type} [DecidableEq α]
    (L : List α) (hnd : L.Nodup) (f : α → Nat) :
    (L.map f).sum = 1 ↔ ∃ x ∈ L, f x = 1 ∧ ∀ y ∈ L, y ≠ x → f y = 0 := by
  induction L with
  | nil => simp
  | cons hd tl ih =>
    rw [List.nodup_cons] at hnd
    simp only [List.map_cons, List.sum_cons]
    constructor
    · intro hsum
      by_cases hhd : f hd = 0
      · rw [hhd, Nat.zero_add] at hsum
        obtain ⟨x, hx, hfx, hrest⟩ := (ih hnd.2).mp hsum
        refine ⟨x, List.mem_cons_of_mem hd hx, hfx, ?_⟩
        intro y hy hne
        rcases List.mem_cons.mp hy with rfl | hytl
        · exact hhd
        · exact hrest y hytl hne
      · have hhd1 : f hd = 1 := by omega
        have htl0 : (tl.map f).sum = 0 := by omega
        refine ⟨hd, List.mem_cons_self, hhd1, ?_⟩
        intro y hy hne
        rcases List.mem_cons.mp hy with rfl | hytl
        · exact absurd rfl hne
        · exact (sum_nat_eq_zero_iff _).mp htl0 (f y) (List.mem_map_of_mem hytl)
    · rintro ⟨x, hx, hfx, hrest⟩
      rcases List.mem_cons.mp hx with rfl | hxtl
      · have htl0 : (tl.map f).sum = 0 := by
          rw [sum_nat_eq_zero_iff]
          intro n hn
          rw [List.mem_map] at hn
          rcases hn with ⟨y, hytl, rfl⟩
          exact hrest y (List.mem_cons_of_mem x hytl) (fun heq => hnd.1 (heq ▸ hytl))
        omega
      · have hhd0 : f hd = 0 := hrest hd List.mem_cons_self (fun heq => hnd.1 (heq ▸ hxtl))
        have htl1 : (tl.map f).sum = 1 := (ih hnd.2).mpr ⟨x, hxtl, hfx, fun y hy hne =>
          hrest y (List.mem_cons_of_mem hd hy) hne⟩
        omega

/-- Unique ownership is equivalent to `globalCount = 1`. -/
theorem uniqueOwner_iff_globalCount_eq_one (g : ProcGrid) [DecidableEq P]
    (st : DistState g P) (p : P) :
    UniqueOwner g st p ↔ globalCount g st p = 1 := by
  unfold UniqueOwner globalCount
  rw [sum_eq_one_iff_exists_unique (allGridPos g) (nodup_allGridPos g)]
  constructor
  · rintro ⟨r, hr, hrest⟩
    exact ⟨r, mem_allGridPos r, hr, fun r' _ hne => hrest r' hne⟩
  · rintro ⟨r, _, hr, hrest⟩
    exact ⟨r, hr, fun r' hne => hrest r' (mem_allGridPos r') hne⟩

/-- Theorem 2a: Single-face exchange preserves unique ownership. -/
theorem uniqueOwner_exchangeFace (g : ProcGrid) [DecidableEq P] (a : Axis) (f : Face)
    (target : P → GridPos g) (st : DistState g P) (p : P)
    (hu : UniqueOwner g st p) :
    UniqueOwner g (exchangeFace g a f target st) p := by
  rw [uniqueOwner_iff_globalCount_eq_one, globalCount_exchangeFace,
      ← uniqueOwner_iff_globalCount_eq_one]
  exact hu

/-- Theorem 2b: 6-face exchange preserves unique ownership. -/
theorem uniqueOwner_exchange6Face (g : ProcGrid) [DecidableEq P]
    (target : P → GridPos g) (st : DistState g P) (p : P)
    (hu : UniqueOwner g st p) :
    UniqueOwner g (exchange6Face g target st) p := by
  rw [uniqueOwner_iff_globalCount_eq_one, globalCount_exchange6Face,
      ← uniqueOwner_iff_globalCount_eq_one]
  exact hu

/-- Theorem 2c: Multi-hop exchange preserves unique ownership. -/
theorem uniqueOwner_exchangeMultiHop (g : ProcGrid) [DecidableEq P]
    (target : P → GridPos g) (k : Nat) (st : DistState g P) (p : P)
    (hu : UniqueOwner g st p) :
    UniqueOwner g (exchangeMultiHop g target k st) p := by
  rw [uniqueOwner_iff_globalCount_eq_one, globalCount_exchangeMultiHop,
      ← uniqueOwner_iff_globalCount_eq_one]
  exact hu

/-- Theorem 2d: If all particles in the global communicator are distinct (`Nodup`),
    then after 6-face or multi-hop exchange every present particle belongs to
    exactly one rank (zero lost, zero duplicated). -/
theorem uniqueOwner_all_of_nodup_exchange6Face (g : ProcGrid) [DecidableEq P]
    (target : P → GridPos g) (st : DistState g P)
    (hnd : (allParticles g st).Nodup) :
    ∀ p, p ∈ allParticles g (exchange6Face g target st) →
      UniqueOwner g (exchange6Face g target st) p := by
  intro p hp
  have hperm := allParticles_perm_exchange6Face g target st
  have hnd' : (allParticles g (exchange6Face g target st)).Nodup :=
    (List.Perm.nodup_iff hperm).mpr hnd
  rw [uniqueOwner_iff_globalCount_eq_one, ← allParticles_count_eq_globalCount,
      List.Nodup.count hnd']
  simp [hp]

theorem uniqueOwner_all_of_nodup_exchangeMultiHop (g : ProcGrid) [DecidableEq P]
    (target : P → GridPos g) (k : Nat) (st : DistState g P)
    (hnd : (allParticles g st).Nodup) :
    ∀ p, p ∈ allParticles g (exchangeMultiHop g target k st) →
      UniqueOwner g (exchangeMultiHop g target k st) p := by
  intro p hp
  have hperm := allParticles_perm_exchangeMultiHop g target k st
  have hnd' : (allParticles g (exchangeMultiHop g target k st)).Nodup :=
    (List.Perm.nodup_iff hperm).mpr hnd
  rw [uniqueOwner_iff_globalCount_eq_one, ← allParticles_count_eq_globalCount,
      List.Nodup.count hnd']
  simp [hp]

/-! ## 8. Ownership Correctness & Multi-Hop Convergence (Theorem Group 3) -/

/-- Exact bridge between distributed single-face exchange and single-particle trajectory. -/
theorem mem_exchangeFace_iff (g : ProcGrid) (a : Axis) (f : Face)
    (target : P → GridPos g) (st : DistState g P) (r' : GridPos g) (p : P) :
    p ∈ exchangeFace g a f target st r' ↔
      ∃ r : GridPos g, p ∈ st r ∧ moveFace g a f (target p) r = r' := by
  unfold exchangeFace faceStayed faceIncoming faceOutgoing
  rw [List.mem_append, List.mem_filter]
  constructor
  · rintro (⟨hmem, hnotout⟩ | hinc)
    · refine ⟨r', hmem, ?_⟩
      unfold isOutgoing at hnotout
      unfold moveFace
      by_cases hcls : classify1D (g.dim a) (g.periodic a) (r'.coord a) ((target p).coord a) = f.toDir
      · simp only [hcls, decide_true, Bool.and_true, Bool.not_eq_true'] at hnotout
        cases hsn : sendNeighbor g a f r' with
        | none => simp [hcls]
        | some _ => simp [hsn] at hnotout
      · simp [hcls]
    · cases hrecv : recvNeighbor g a f r' with
      | none => simp [hrecv] at hinc
      | some src =>
        simp only [hrecv, List.mem_filter] at hinc
        refine ⟨src, hinc.1, ?_⟩
        have hsn := (sendNeighbor_eq_some_iff_recvNeighbor_eq_some g a f src r').mpr hrecv
        unfold isOutgoing at hinc
        have hcls : classify1D (g.dim a) (g.periodic a) (src.coord a) ((target p).coord a) = f.toDir := by
          have := hinc.2
          simp [hsn] at this
          exact this
        simp [moveFace, hcls, hsn]
  · rintro ⟨r, hmem, hmove⟩
    unfold moveFace at hmove
    by_cases hcls : classify1D (g.dim a) (g.periodic a) (r.coord a) ((target p).coord a) = f.toDir
    · simp only [hcls, ↓reduceIte] at hmove
      cases hsn : sendNeighbor g a f r with
      | none =>
        simp only [hsn, Option.getD_none] at hmove
        subst hmove
        left
        exact ⟨hmem, by unfold isOutgoing; simp [hsn]⟩
      | some dest =>
        simp only [hsn, Option.getD_some] at hmove
        subst hmove
        right
        have hrecv := (sendNeighbor_eq_some_iff_recvNeighbor_eq_some g a f r dest).mp hsn
        simp only [hrecv, List.mem_filter]
        exact ⟨hmem, by unfold isOutgoing; simp [hsn, hcls]⟩
    · simp only [hcls, ↓reduceIte] at hmove
      subst hmove
      left
      exact ⟨hmem, by unfold isOutgoing; simp [hcls]⟩

theorem mem_exchangeAxis_iff (g : ProcGrid) (a : Axis)
    (target : P → GridPos g) (st : DistState g P) (r' : GridPos g) (p : P) :
    p ∈ exchangeAxis g a target st r' ↔
      ∃ r : GridPos g, p ∈ st r ∧ moveAxis g a (target p) r = r' := by
  unfold exchangeAxis moveAxis
  rw [mem_exchangeFace_iff]
  constructor
  · rintro ⟨rmid, hmid, hhi⟩
    rw [mem_exchangeFace_iff] at hmid
    rcases hmid with ⟨r, hr, hlo⟩
    exact ⟨r, hr, by rw [hlo, hhi]⟩
  · rintro ⟨r, hr, hmove⟩
    exact ⟨moveFace g a .lo (target p) r,
      (mem_exchangeFace_iff g a .lo target st _ p).mpr ⟨r, hr, rfl⟩, hmove⟩

theorem mem_exchange6Face_iff (g : ProcGrid)
    (target : P → GridPos g) (st : DistState g P) (r' : GridPos g) (p : P) :
    p ∈ exchange6Face g target st r' ↔
      ∃ r : GridPos g, p ∈ st r ∧ move6Face g (target p) r = r' := by
  unfold exchange6Face move6Face
  rw [mem_exchangeAxis_iff]
  constructor
  · rintro ⟨r₂, hr₂, hz⟩
    rw [mem_exchangeAxis_iff] at hr₂
    rcases hr₂ with ⟨r₁, hr₁, hy⟩
    rw [mem_exchangeAxis_iff] at hr₁
    rcases hr₁ with ⟨r, hr, hx⟩
    exact ⟨r, hr, by rw [hx, hy, hz]⟩
  · rintro ⟨r, hr, hmove⟩
    refine ⟨moveAxis g .y (target p) (moveAxis g .x (target p) r), ?_, hmove⟩
    rw [mem_exchangeAxis_iff]
    refine ⟨moveAxis g .x (target p) r, ?_, rfl⟩
    rw [mem_exchangeAxis_iff]
    exact ⟨r, hr, rfl⟩

theorem mem_exchangeMultiHop_iff (g : ProcGrid)
    (target : P → GridPos g) (k : Nat) (st : DistState g P) (r' : GridPos g) (p : P) :
    p ∈ exchangeMultiHop g target k st r' ↔
      ∃ r : GridPos g, p ∈ st r ∧ moveSweeps g (target p) k r = r' := by
  induction k generalizing r' with
  | zero =>
    simp [exchangeMultiHop, moveSweeps]
  | succ k ih =>
    unfold exchangeMultiHop moveSweeps
    rw [mem_exchange6Face_iff]
    constructor
    · rintro ⟨rmid, hmid, hstep⟩
      rcases (ih rmid).mp hmid with ⟨r, hr, hprev⟩
      exact ⟨r, hr, by rw [hprev, hstep]⟩
    · rintro ⟨r, hr, hmove⟩
      exact ⟨moveSweeps g (target p) k r, (ih _).mpr ⟨r, hr, rfl⟩, hmove⟩

/-- Predicate: every particle in distributed state `st` resides on its exact target owner. -/
def ExactOwnership (g : ProcGrid) (target : P → GridPos g) (st : DistState g P) : Prop :=
  ∀ r : GridPos g, ∀ p : P, p ∈ st r → r = target p

/-- Theorem 3a: Single-hop 6-face exchange achieves exact ownership whenever every
    particle starts within grid offset `|dx|, |dy|, |dz| ≤ 1` of its target owner. -/
theorem exchange6Face_single_hop_correct (g : ProcGrid)
    (target : P → GridPos g) (st : DistState g P)
    (h1hop : ∀ r p, p ∈ st r →
      ∃ dx dy dz : Int,
        (-1 ≤ dx ∧ dx ≤ 1) ∧ (-1 ≤ dy ∧ dy ≤ 1) ∧ (-1 ≤ dz ∧ dz ≤ 1) ∧
        AtGridOffset1D g.px g.periodicX r.x (target p).x dx ∧
        AtGridOffset1D g.py g.periodicY r.y (target p).y dy ∧
        AtGridOffset1D g.pz g.periodicZ r.z (target p).z dz) :
    ExactOwnership g target (exchange6Face g target st) := by
  intro r' p hp
  rw [mem_exchange6Face_iff] at hp
  rcases hp with ⟨r, hr, hmove⟩
  obtain ⟨dx, dy, dz, hdx, hdy, hdz, hx, hy, hz⟩ := h1hop r p hr
  rw [← hmove]
  exact move6Face_single_hop_exact g r (target p) dx dy dz hdx hdy hdz hx hy hz

/-- Theorem 3b: Multi-hop 6-face exchange converges to exact ownership for EVERY
    particle from ANY initial placement in at most `max(Px, Py, Pz)` sweeps. -/
theorem exchangeMultiHop_converges (g : ProcGrid)
    (target : P → GridPos g) (st : DistState g P) {k : Nat} (hk : g.maxDim ≤ k) :
    ExactOwnership g target (exchangeMultiHop g target k st) := by
  intro r' p hp
  rw [mem_exchangeMultiHop_iff] at hp
  rcases hp with ⟨r, _, hmove⟩
  rw [← hmove]
  exact moveSweeps_converges g r (target p) hk

/-- Once every particle is on its exact owner, single-face exchange is the identity. -/
theorem exchangeFace_fixed_of_exact (g : ProcGrid) (a : Axis) (f : Face)
    (target : P → GridPos g) (st : DistState g P)
    (hex : ExactOwnership g target st) :
    exchangeFace g a f target st = st := by
  funext r
  unfold exchangeFace faceStayed faceIncoming faceOutgoing
  have hstayed : (st r).filter (fun p => !isOutgoing g a f target r p) = st r := by
    rw [List.filter_eq_self]
    intro p hp
    have hown := hex r p hp
    unfold isOutgoing
    rw [← hown, classify1D_self]
    cases f <;> simp [Face.toDir]
  have hinc : (match recvNeighbor g a f r with
      | some src => (st src).filter (isOutgoing g a f target src)
      | none => []) = [] := by
    cases hrecv : recvNeighbor g a f r with
    | none => rfl
    | some src =>
      rw [List.filter_eq_nil_iff]
      intro p hp
      have hown := hex src p hp
      unfold isOutgoing
      rw [← hown, classify1D_self]
      cases f <;> simp [Face.toDir]
  rw [hstayed, hinc, List.append_nil]

/-- Once every particle is on its exact owner, 6-face exchange is the identity. -/
theorem exchange6Face_fixed_of_exact (g : ProcGrid)
    (target : P → GridPos g) (st : DistState g P)
    (hex : ExactOwnership g target st) :
    exchange6Face g target st = st := by
  unfold exchange6Face exchangeAxis
  repeat rw [exchangeFace_fixed_of_exact g _ _ target st hex]

/-- Theorem 3c: After `k ≥ max(Px, Py, Pz)` sweeps, the distributed state is a
    fixed point of all further 6-face exchanges and multi-hop sweeps. -/
theorem exchangeMultiHop_fixed_after_maxDim (g : ProcGrid)
    (target : P → GridPos g) (st : DistState g P) {k : Nat} (hk : g.maxDim ≤ k) (m : Nat) :
    exchangeMultiHop g target (k + m) st = exchangeMultiHop g target k st := by
  induction m with
  | zero => rfl
  | succ m ih =>
    have hstep : exchangeMultiHop g target (k + (m + 1)) st =
        exchange6Face g target (exchangeMultiHop g target (k + m) st) := rfl
    rw [hstep, ih]
    exact exchange6Face_fixed_of_exact g target _
      (exchangeMultiHop_converges g target st hk)

/-! ## 9. Domain Decomposition Geometry Bridge (`domain.rs` & `comm.rs`) -/

/-- Strictly increasing subdomain split planes `plane 0 < plane 1 < ... < plane n`
    along a 1D axis (`decompose_domain` / `balanced_planes` in `domain.rs`). -/
structure MonotonePlanes (n : Nat) (hn : 0 < n) where
  plane : Fin (n + 1) → Int
  strictMono : ∀ i j : Fin (n + 1), i.val < j.val → plane i < plane j

namespace MonotonePlanes

/-- Rank `r`'s low face `sub_domain_low`. -/
def subLo {n : Nat} {hn : 0 < n} (mp : MonotonePlanes n hn) (r : Fin n) : Int :=
  mp.plane ⟨r.val, by omega⟩

/-- Rank `r`'s high face `sub_domain_high`. -/
def subHi {n : Nat} {hn : 0 < n} (mp : MonotonePlanes n hn) (r : Fin n) : Int :=
  mp.plane ⟨r.val + 1, by omega⟩

/-- Coordinate `x` lies in rank `r`'s half-open subdomain `[subLo r, subHi r)`. -/
def owns {n : Nat} {hn : 0 < n} (mp : MonotonePlanes n hn) (r : Fin n) (x : Int) : Prop :=
  mp.subLo r ≤ x ∧ x < mp.subHi r

theorem plane_le_of_le {n : Nat} {hn : 0 < n} (mp : MonotonePlanes n hn)
    {i j : Fin (n + 1)} (h : i.val ≤ j.val) : mp.plane i ≤ mp.plane j := by
  by_cases heq : i.val = j.val
  · have : i = j := Fin.ext heq
    subst this; exact Int.le_refl _
  · exact Int.le_of_lt (mp.strictMono i j (by omega))

/-- Every in-box coordinate `[plane 0, plane n)` has a unique owning rank. -/
theorem exists_unique_owner {n : Nat} {hn : 0 < n} (mp : MonotonePlanes n hn)
    (x : Int) (hlo : mp.plane ⟨0, by omega⟩ ≤ x) (hhi : x < mp.plane ⟨n, by omega⟩) :
    ∃ r : Fin n, mp.owns r x ∧ ∀ r' : Fin n, mp.owns r' x → r' = r := by
  have hex : ∀ k : Nat, (hk : k ≤ n) → x < mp.plane ⟨k, by omega⟩ →
      ∃ r : Fin n, r.val < k ∧ mp.owns r x := by
    intro k
    induction k with
    | zero => intro _ hlt; omega
    | succ k ih =>
      intro hk hlt
      by_cases hge : mp.plane ⟨k, by omega⟩ ≤ x
      · exact ⟨⟨k, by omega⟩, by dsimp; omega, hge, hlt⟩
      · obtain ⟨r, hrk, hown⟩ := ih (by omega) (by omega)
        exact ⟨r, by omega, hown⟩
  obtain ⟨r, _, hown⟩ := hex n (Nat.le_refl n) hhi
  refine ⟨r, hown, ?_⟩
  intro r' hown'
  apply Fin.ext
  rcases Nat.lt_trichotomy r'.val r.val with hlt | heq | hgt
  · exfalso
    have hle : mp.subHi r' ≤ mp.subLo r := mp.plane_le_of_le (by dsimp; omega)
    have := hown.1; have := hown'.2; omega
  · exact heq
  · exfalso
    have hle : mp.subHi r ≤ mp.subLo r' := mp.plane_le_of_le (by dsimp; omega)
    have := hown'.1; have := hown.2; omega

/-- Non-periodic geometric classification matches `classify1D` exactly. -/
theorem classify_nonperiodic_eq {n : Nat} {hn : 0 < n} (mp : MonotonePlanes n hn)
    (r t : Fin n) (x : Int) (ht : mp.owns t x) :
    (if x < mp.subLo r then Dir.lo else if mp.subHi r ≤ x then Dir.hi else Dir.keep) =
      classify1D n false r t := by
  unfold classify1D
  by_cases hrt : r = t
  · subst hrt
    have h1 : ¬ (x < mp.subLo r) := by have := ht.1; omega
    have h2 : ¬ (mp.subHi r ≤ x) := by have := ht.2; omega
    simp [h1, h2]
  · simp only [hrt, ↓reduceIte, Bool.false_eq_true]
    have hne : r.val ≠ t.val := fun h => hrt (Fin.ext h)
    by_cases htr : t.val < r.val
    · have hle : mp.subHi t ≤ mp.subLo r := mp.plane_le_of_le (by dsimp; omega)
      have h1 : x < mp.subLo r := by have := ht.2; omega
      simp [h1, htr]
    · have hle : mp.subHi r ≤ mp.subLo t := mp.plane_le_of_le (by dsimp; omega)
      have h1 : ¬ (x < mp.subLo r) := by
        have hsr : mp.subLo r < mp.subHi r := mp.strictMono ⟨r.val, by omega⟩ ⟨r.val + 1, by omega⟩ (by dsimp; omega)
        have := ht.1; omega
      have h2 : mp.subHi r ≤ x := by have := ht.1; omega
      simp [h1, h2, htr]

end MonotonePlanes

/-- Uniform periodic 1D box `[0, n * w)` partitioned into `n` subdomains of width `w > 0`
    (`decompose_domain` and `pbc` in `domain.rs`). -/
structure UniformPeriodicAxis (n : Nat) (hn : 0 < n) where
  width : Nat
  hwidth : 0 < width

namespace UniformPeriodicAxis

def boxSize {n : Nat} {hn : 0 < n} (u : UniformPeriodicAxis n hn) : Nat := n * u.width

theorem boxSize_pos {n : Nat} {hn : 0 < n} (u : UniformPeriodicAxis n hn) : 0 < u.boxSize :=
  Nat.mul_pos hn u.hwidth

/-- Wrap any integer coordinate into `[0, boxSize)` (`pbc` in `domain.rs`). -/
def pbcWrap {n : Nat} {hn : 0 < n} (u : UniformPeriodicAxis n hn) (x : Int) : Nat :=
  (x % (u.boxSize : Int)).toNat

theorem pbcWrap_lt {n : Nat} {hn : 0 < n} (u : UniformPeriodicAxis n hn) (x : Int) :
    u.pbcWrap x < u.boxSize := by
  unfold pbcWrap
  have hpos : (0 : Int) < (u.boxSize : Int) := by have := u.boxSize_pos; omega
  have hlt := Int.emod_lt_of_pos x hpos
  have hnn := Int.emod_nonneg x (Int.ne_of_gt hpos)
  omega

/-- Unique owning rank of a wrapped coordinate `x ∈ [0, boxSize)`. -/
def ownerOf {n : Nat} {hn : 0 < n} (u : UniformPeriodicAxis n hn) (x : Int) : Fin n :=
  ⟨u.pbcWrap x / u.width, by
    have hlt := u.pbcWrap_lt x
    unfold boxSize at hlt
    exact Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])⟩

theorem ownerOf_bounds {n : Nat} {hn : 0 < n} (u : UniformPeriodicAxis n hn) (x : Int) :
    (u.ownerOf x).val * u.width ≤ u.pbcWrap x ∧
    u.pbcWrap x < ((u.ownerOf x).val + 1) * u.width := by
  unfold ownerOf
  dsimp only
  have hdiv := Nat.div_add_mod (u.pbcWrap x) u.width
  have hmod := Nat.mod_lt (u.pbcWrap x) u.hwidth
  rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm (u.pbcWrap x / u.width) u.width]
  omega

/-- Periodic minimum-image displacement (scaled by 2 to avoid fractions, matching
    `min_image` in `crates/soil_core/src/comm.rs`). -/
def minImage2 (L : Int) (delta : Int) : Int :=
  if 2 * delta > L then delta - L
  else if 2 * delta < -L then delta + L
  else delta

/-- `comm.rs` periodic classifier using `min_image` on `(x - sub_lo)` and `(x - sub_hi)`. -/
def classifyComm {n : Nat} {hn : 0 < n} (u : UniformPeriodicAxis n hn)
    (r : Fin n) (x : Nat) : Dir :=
  let L : Int := u.boxSize
  let subLo : Int := r.val * u.width
  let subHi : Int := (r.val + 1) * u.width
  let dispLo := minImage2 L ((x : Int) - subLo)
  let dispHi := minImage2 L ((x : Int) - subHi)
  if dispLo < 0 then .lo
  else if dispHi ≥ 0 then .hi
  else .keep

/-- For `n ≥ 4`, `comm.rs`'s periodic `min_image` classifier agrees with `classify1D`
    for every single-hop particle (`dist1D n true r t ≤ 1`). -/
theorem classifyComm_eq_classify1D_single_hop {n : Nat} {hn : 0 < n}
    (u : UniformPeriodicAxis n hn) (hn4 : 4 ≤ n) (r t : Fin n) (x : Nat)
    (hown : t.val * u.width ≤ x ∧ x < (t.val + 1) * u.width)
    (hd : dist1D n true r t ≤ 1) :
    u.classifyComm r x = classify1D n true r t := by
  have hw := u.hwidth
  have hr := r.isLt
  have ht := t.isLt
  unfold classifyComm minImage2 boxSize
  dsimp only
  have hcast_lo : ((r.val * u.width : Nat) : Int) = (r.val : Int) * (u.width : Int) := Int.natCast_mul r.val u.width
  have hcast_hi : (((r.val + 1) * u.width : Nat) : Int) = ((r.val : Int) + 1) * (u.width : Int) := by
    rw [Int.natCast_mul, Int.natCast_add]; rfl
  rw [← hcast_lo, ← hcast_hi]
  by_cases hrt : r = t
  · subst hrt
    simp only [classify1D_self]
    have h1 : ¬ (2 * ((x : Int) - ↑(r.val * u.width)) > ↑(n * u.width)) := by
      have : (x : Int) - ↑(r.val * u.width) < u.width := by
        have := hown.2; rw [Nat.add_mul, Nat.one_mul] at this; omega
      have : 2 * u.width ≤ n * u.width := Nat.mul_le_mul_right u.width (by omega)
      omega
    have h2 : ¬ (2 * ((x : Int) - ↑(r.val * u.width)) < -↑(n * u.width)) := by
      have := hown.1; omega
    have h3 : ¬ ((x : Int) - ↑(r.val * u.width) < 0) := by
      have := hown.1; omega
    have h4 : ¬ (2 * ((x : Int) - ↑((r.val + 1) * u.width)) > ↑(n * u.width)) := by
      have := hown.2; omega
    have h5 : ¬ (2 * ((x : Int) - ↑((r.val + 1) * u.width)) < -↑(n * u.width)) := by
      have : -((u.width : Int)) ≤ (x : Int) - ↑((r.val + 1) * u.width) := by
        have := hown.1; rw [Nat.add_mul, Nat.one_mul]; omega
      have : 2 * u.width ≤ n * u.width := Nat.mul_le_mul_right u.width (by omega)
      omega
    have h6 : ¬ ((x : Int) - ↑((r.val + 1) * u.width) ≥ 0) := by
      have := hown.2; omega
    simp only [h1, h2, h3, h4, h5, h6, ↓reduceIte]
  · -- r ≠ t and dist1D n true r t = 1
    have hne : r.val ≠ t.val := fun h => hrt (Fin.ext h)
    unfold dist1D at hd
    simp only [↓reduceIte, mod_sub_eq hr ht, mod_sub_eq ht hr] at hd
    unfold classify1D
    simp only [hrt, ↓reduceIte, mod_sub_eq hr ht, mod_sub_eq ht hr]
    have hfour : (r.val + 1 = t.val) ∨ (r.val = n - 1 ∧ t.val = 0) ∨
        (t.val + 1 = r.val) ∨ (r.val = 0 ∧ t.val = n - 1) := by
      split at hd <;> split at hd <;> omega
    have h4w : 4 * u.width ≤ n * u.width := Nat.mul_le_mul_right u.width hn4
    rcases hfour with h | ⟨hrn, ht0⟩ | h | ⟨hr0, htn⟩
    · -- t = r + 1 (forward non-wrap) → .hi
      have hcls_hi : (if r.val ≤ t.val then t.val - r.val else t.val + n - r.val) ≤
          (if t.val ≤ r.val then r.val - t.val else r.val + n - t.val) := by
        split <;> split <;> omega
      simp only [hcls_hi, ↓reduceIte]
      have hlo_ge : u.width ≤ x - r.val * u.width := by
        have := hown.1; rw [← h, Nat.add_mul, Nat.one_mul] at this; omega
      have hlo_lt : x - r.val * u.width < 2 * u.width := by
        have := hown.2; rw [← h] at this
        have : (r.val + 1 + 1) * u.width = r.val * u.width + 2 * u.width := by
          rw [Nat.add_assoc, Nat.add_mul]
        omega
      have hhi_ge : (r.val + 1) * u.width ≤ x := by rw [h]; exact hown.1
      have hhi_lt : x < (r.val + 2) * u.width := by
        have := hown.2; rw [← h] at this; exact this
      have h1 : ¬ (2 * ((x : Int) - ↑(r.val * u.width)) > ↑(n * u.width)) := by omega
      have h2 : ¬ (2 * ((x : Int) - ↑(r.val * u.width)) < -↑(n * u.width)) := by omega
      have h3 : ¬ ((x : Int) - ↑(r.val * u.width) < 0) := by omega
      have h4 : ¬ (2 * ((x : Int) - ↑((r.val + 1) * u.width)) > ↑(n * u.width)) := by
        have : (r.val + 2) * u.width = (r.val + 1) * u.width + u.width := by
          rw [show r.val + 2 = (r.val + 1) + 1 by omega, Nat.add_mul, Nat.one_mul]
        omega
      have h5 : ¬ (2 * ((x : Int) - ↑((r.val + 1) * u.width)) < -↑(n * u.width)) := by omega
      have h6 : (x : Int) - ↑((r.val + 1) * u.width) ≥ 0 := by omega
      simp only [h1, h2, h3, h4, h5, h6, ↓reduceIte]
    · -- r = n - 1, t = 0 (forward periodic wrap) → .hi
      have hcls_hi : (if r.val ≤ t.val then t.val - r.val else t.val + n - r.val) ≤
          (if t.val ≤ r.val then r.val - t.val else r.val + n - t.val) := by
        split <;> split <;> omega
      simp only [hcls_hi, ↓reduceIte]
      have hx_lt : x < u.width := by rw [ht0] at hown; simpa using hown.2
      have hrw : r.val * u.width + u.width = n * u.width := by
        rw [hrn, ← Nat.succ_mul]; congr 1; omega
      have hr1w : (r.val + 1) * u.width = n * u.width := by
        rw [hrn]; congr 1; omega
      have h1 : ¬ (2 * ((x : Int) - ↑(r.val * u.width)) > ↑(n * u.width)) := by omega
      have h2 : 2 * ((x : Int) - ↑(r.val * u.width)) < -↑(n * u.width) := by omega
      have h3 : ¬ ((x : Int) - ↑(r.val * u.width) + ↑(n * u.width) < 0) := by omega
      have h4 : ¬ (2 * ((x : Int) - ↑((r.val + 1) * u.width)) > ↑(n * u.width)) := by omega
      have h5 : 2 * ((x : Int) - ↑((r.val + 1) * u.width)) < -↑(n * u.width) := by omega
      have h6 : (x : Int) - ↑((r.val + 1) * u.width) + ↑(n * u.width) ≥ 0 := by omega
      simp only [h1, h2, h3, h4, h5, h6, ↓reduceIte]
    · -- t + 1 = r (backward non-wrap) → .lo
      have hcls_lo : ¬ ((if r.val ≤ t.val then t.val - r.val else t.val + n - r.val) ≤
          (if t.val ≤ r.val then r.val - t.val else r.val + n - t.val)) := by
        split <;> split <;> omega
      simp only [hcls_lo, ↓reduceIte]
      have htrw : r.val * u.width = t.val * u.width + u.width := by
        rw [← h, Nat.add_mul, Nat.one_mul]
      have hlt_r : x < r.val * u.width := by
        have := hown.2; rw [h] at this; exact this
      have hge_t : t.val * u.width ≤ x := hown.1
      have h1 : ¬ (2 * ((x : Int) - ↑(r.val * u.width)) > ↑(n * u.width)) := by omega
      have h2 : ¬ (2 * ((x : Int) - ↑(r.val * u.width)) < -↑(n * u.width)) := by omega
      have h3 : (x : Int) - ↑(r.val * u.width) < 0 := by omega
      simp only [h1, h2, h3, ↓reduceIte]
    · -- r = 0, t = n - 1 (backward periodic wrap) → .lo
      have hcls_lo : ¬ ((if r.val ≤ t.val then t.val - r.val else t.val + n - r.val) ≤
          (if t.val ≤ r.val then r.val - t.val else r.val + n - t.val)) := by
        split <;> split <;> omega
      simp only [hcls_lo, ↓reduceIte]
      have htw : t.val * u.width + u.width = n * u.width := by
        rw [htn, ← Nat.succ_mul]; congr 1; omega
      have ht1w : (t.val + 1) * u.width = n * u.width := by
        rw [htn]; congr 1; omega
      have h1 : 2 * ((x : Int) - ↑(r.val * u.width)) > ↑(n * u.width) := by
        have := hown.1; rw [hr0]; simp only [Nat.zero_mul]; omega
      have h3 : (x : Int) - ↑(r.val * u.width) - ↑(n * u.width) < 0 := by
        have := hown.2; rw [ht1w] at this; rw [hr0]
        simp only [Nat.zero_mul]; omega
      simp only [h1, h3, ↓reduceIte]

/-- For `n = 2` (periodic two-rank same-neighbor case in `comm.rs`), every particle
    already in rank `r`'s subdomain is classified `.keep`. -/
theorem classifyComm_two_rank_keep (u : UniformPeriodicAxis 2 (by omega))
    (r : Fin 2) (x : Nat) (hown : r.val * u.width ≤ x ∧ x < (r.val + 1) * u.width) :
    u.classifyComm r x = .keep := by
  have hw := u.hwidth
  have h2w : ((2 * u.width : Nat) : Int) = 2 * (u.width : Int) := Int.natCast_mul 2 u.width
  unfold classifyComm minImage2 boxSize
  dsimp only
  rw [h2w]
  have hr : r.val = 0 ∨ r.val = 1 := by omega
  rcases hr with hr0 | hr1
  · rw [hr0] at hown ⊢
    simp only [Nat.zero_mul, Nat.zero_add, Nat.one_mul] at hown
    have hlo_eq : (if 2 * ((x : Int) - (0 : Nat) * (u.width : Int)) > 2 * (u.width : Int) then
        (x : Int) - (0 : Nat) * (u.width : Int) - 2 * (u.width : Int)
      else if 2 * ((x : Int) - (0 : Nat) * (u.width : Int)) < -(2 * (u.width : Int)) then
        (x : Int) - (0 : Nat) * (u.width : Int) + 2 * (u.width : Int)
      else (x : Int) - (0 : Nat) * (u.width : Int)) = (x : Int) := by
      split
      · omega
      · split <;> omega
    have hhi_eq : (if 2 * ((x : Int) - ((0 : Nat) + 1) * (u.width : Int)) > 2 * (u.width : Int) then
        (x : Int) - ((0 : Nat) + 1) * (u.width : Int) - 2 * (u.width : Int)
      else if 2 * ((x : Int) - ((0 : Nat) + 1) * (u.width : Int)) < -(2 * (u.width : Int)) then
        (x : Int) - ((0 : Nat) + 1) * (u.width : Int) + 2 * (u.width : Int)
      else (x : Int) - ((0 : Nat) + 1) * (u.width : Int)) = (x : Int) - (u.width : Int) := by
      split
      · omega
      · split <;> omega
    rw [hlo_eq, hhi_eq]
    have h1 : ¬ ((x : Int) < 0) := by omega
    have h2 : ¬ ((x : Int) - (u.width : Int) ≥ 0) := by omega
    simp only [h1, h2, ↓reduceIte]
  · rw [hr1] at hown ⊢
    simp only [Nat.one_mul] at hown
    have hlo_eq : (if 2 * ((x : Int) - (1 : Nat) * (u.width : Int)) > 2 * (u.width : Int) then
        (x : Int) - (1 : Nat) * (u.width : Int) - 2 * (u.width : Int)
      else if 2 * ((x : Int) - (1 : Nat) * (u.width : Int)) < -(2 * (u.width : Int)) then
        (x : Int) - (1 : Nat) * (u.width : Int) + 2 * (u.width : Int)
      else (x : Int) - (1 : Nat) * (u.width : Int)) = (x : Int) - (u.width : Int) := by
      split
      · omega
      · split <;> omega
    have hhi_eq : (if 2 * ((x : Int) - ((1 : Nat) + 1) * (u.width : Int)) > 2 * (u.width : Int) then
        (x : Int) - ((1 : Nat) + 1) * (u.width : Int) - 2 * (u.width : Int)
      else if 2 * ((x : Int) - ((1 : Nat) + 1) * (u.width : Int)) < -(2 * (u.width : Int)) then
        (x : Int) - ((1 : Nat) + 1) * (u.width : Int) + 2 * (u.width : Int)
      else (x : Int) - ((1 : Nat) + 1) * (u.width : Int)) = (x : Int) - 2 * (u.width : Int) := by
      split
      · omega
      · split <;> omega
    rw [hlo_eq, hhi_eq]
    have h1 : ¬ ((x : Int) - (u.width : Int) < 0) := by omega
    have h2 : ¬ ((x : Int) - 2 * (u.width : Int) ≥ 0) := by omega
    simp only [h1, h2, ↓reduceIte]

/-- For `n = 2` (periodic two-rank same-neighbor case in `comm.rs`), every particle
    owned by the other rank `t ≠ r` is routed out (never `.keep`), and both faces
    `stepLo1D` and `stepHi1D` point to the same peer `t`. -/
theorem classifyComm_two_rank_migrate (u : UniformPeriodicAxis 2 (by omega))
    (r t : Fin 2) (hne : r ≠ t) (x : Nat)
    (hown : t.val * u.width ≤ x ∧ x < (t.val + 1) * u.width) :
    u.classifyComm r x ≠ .keep ∧
    stepLo1D 2 (by omega) true r = some t ∧
    stepHi1D 2 (by omega) true r = some t := by
  have hw := u.hwidth
  have h2w : ((2 * u.width : Nat) : Int) = 2 * (u.width : Int) := Int.natCast_mul 2 u.width
  have hne_val : r.val ≠ t.val := fun h => hne (Fin.ext h)
  have hcases : (r.val = 0 ∧ t.val = 1) ∨ (r.val = 1 ∧ t.val = 0) := by omega
  rcases hcases with ⟨hr0, ht1⟩ | ⟨hr1, ht0⟩
  · refine ⟨?_, ?_, ?_⟩
    · unfold classifyComm minImage2 boxSize
      dsimp only
      rw [h2w, hr0]
      rw [ht1] at hown
      simp only [Nat.one_mul] at hown
      by_cases hgt : 2 * ((x : Int) - (0 : Nat) * (u.width : Int)) > 2 * (u.width : Int)
      · have hneg : (x : Int) - (0 : Nat) * (u.width : Int) - 2 * (u.width : Int) < 0 := by omega
        simp only [hgt, hneg, ↓reduceIte]
        decide
      · have hlo_eq : (if 2 * ((x : Int) - (0 : Nat) * (u.width : Int)) > 2 * (u.width : Int) then
            (x : Int) - (0 : Nat) * (u.width : Int) - 2 * (u.width : Int)
          else if 2 * ((x : Int) - (0 : Nat) * (u.width : Int)) < -(2 * (u.width : Int)) then
            (x : Int) - (0 : Nat) * (u.width : Int) + 2 * (u.width : Int)
          else (x : Int) - (0 : Nat) * (u.width : Int)) = (x : Int) := by
          split
          · omega
          · split <;> omega
        have hhi_eq : (if 2 * ((x : Int) - ((0 : Nat) + 1) * (u.width : Int)) > 2 * (u.width : Int) then
            (x : Int) - ((0 : Nat) + 1) * (u.width : Int) - 2 * (u.width : Int)
          else if 2 * ((x : Int) - ((0 : Nat) + 1) * (u.width : Int)) < -(2 * (u.width : Int)) then
            (x : Int) - ((0 : Nat) + 1) * (u.width : Int) + 2 * (u.width : Int)
          else (x : Int) - ((0 : Nat) + 1) * (u.width : Int)) = (x : Int) - (u.width : Int) := by
          split
          · omega
          · split <;> omega
        rw [hlo_eq, hhi_eq]
        have h1 : ¬ ((x : Int) < 0) := by omega
        have h2 : (x : Int) - (u.width : Int) ≥ 0 := by omega
        simp only [h1, h2, ↓reduceIte]
        decide
    · unfold stepLo1D
      simp only [hr0, Nat.lt_irrefl, ↓reduceDIte, ↓reduceIte, Option.some.injEq]
      exact Fin.ext (by dsimp; omega)
    · unfold stepHi1D
      have hlt : r.val + 1 < 2 := by omega
      simp only [hlt, ↓reduceDIte, Option.some.injEq]
      exact Fin.ext (by dsimp; omega)
  · refine ⟨?_, ?_, ?_⟩
    · unfold classifyComm minImage2 boxSize
      dsimp only
      rw [h2w, hr1]
      rw [ht0] at hown
      simp only [Nat.zero_mul, Nat.zero_add, Nat.one_mul] at hown
      have hlo_eq : (if 2 * ((x : Int) - (1 : Nat) * (u.width : Int)) > 2 * (u.width : Int) then
          (x : Int) - (1 : Nat) * (u.width : Int) - 2 * (u.width : Int)
        else if 2 * ((x : Int) - (1 : Nat) * (u.width : Int)) < -(2 * (u.width : Int)) then
          (x : Int) - (1 : Nat) * (u.width : Int) + 2 * (u.width : Int)
        else (x : Int) - (1 : Nat) * (u.width : Int)) = (x : Int) - (u.width : Int) := by
        split
        · omega
        · split <;> omega
      rw [hlo_eq]
      have hneg : (x : Int) - (u.width : Int) < 0 := by omega
      simp only [hneg, ↓reduceIte]
      decide
    · unfold stepLo1D
      have hpos : 0 < r.val := by omega
      simp only [hpos, ↓reduceDIte, Option.some.injEq]
      exact Fin.ext (by dsimp; omega)
    · unfold stepHi1D
      have hnot : ¬ (r.val + 1 < 2) := by omega
      simp only [hnot, ↓reduceDIte, ↓reduceIte, Option.some.injEq]
      exact Fin.ext (by dsimp; omega)

end UniformPeriodicAxis

/-! ## 10. Exact `comm.rs` Protocol Equivalence & Combined Corollaries -/

/-- Exact single-axis exchange protocol from `crates/soil_core/src/comm.rs`:
    1. If `decomp[dim] == 1`, skip the axis (identity).
    2. If `lo_proc == hi_proc` (periodic 2-rank same-neighbor), aggregate `lo` and `hi`
       buffers into one payload (`exchange_same_neighbor`) and unpack both.
    3. Otherwise pack `lo` and `hi` simultaneously and run the two directional swaps. -/
def exchangeAxisComm (g : ProcGrid) (a : Axis) (target : P → GridPos g)
    (st : DistState g P) : DistState g P :=
  if g.dim a = 1 then
    st
  else
    fun r =>
      let kept := (st r).filter (fun p =>
        !isOutgoing g a .lo target r p && !isOutgoing g a .hi target r p)
      match stepLo g a r, stepHi g a r with
      | some lo, some hi =>
        if lo = hi then
          -- `exchange_same_neighbor`: receive aggregated `[lo | hi]` from `lo` (= `hi`)
          kept ++ (faceOutgoing g a .lo target st lo ++ faceOutgoing g a .hi target st lo)
        else
          kept ++ faceOutgoing g a .lo target st hi ++ faceOutgoing g a .hi target st lo
      | some lo, none =>
        kept ++ [] ++ faceOutgoing g a .hi target st lo
      | none, some hi =>
        kept ++ faceOutgoing g a .lo target st hi ++ []
      | none, none =>
        kept ++ [] ++ []

/-- Exact 3-axis 6-face exchange protocol from `crates/soil_core/src/comm.rs`. -/
def exchange6FaceComm (g : ProcGrid) (target : P → GridPos g)
    (st : DistState g P) : DistState g P :=
  exchangeAxisComm g .z target (exchangeAxisComm g .y target (exchangeAxisComm g .x target st))

/-- Multi-hop sweep using the exact `comm.rs` protocol. -/
def exchangeMultiHopComm (g : ProcGrid) (target : P → GridPos g) :
    Nat → DistState g P → DistState g P
  | 0, st => st
  | k + 1, st => exchange6FaceComm g target (exchangeMultiHopComm g target k st)

/-- On a singleton axis (`g.dim a = 1`), single-face exchange is the identity. -/
theorem exchangeFace_eq_id_of_dim_eq_one (g : ProcGrid) (a : Axis) (f : Face)
    (h1 : g.dim a = 1) (target : P → GridPos g) (st : DistState g P) :
    exchangeFace g a f target st = st := by
  funext r
  have hkeep : ∀ (r' : GridPos g) (p : P),
      classify1D (g.dim a) (g.periodic a) (r'.coord a) ((target p).coord a) = .keep := by
    intro r' p
    have heq : r'.coord a = (target p).coord a := by
      apply Fin.ext
      have h1' := (r'.coord a).isLt
      have h2' := ((target p).coord a).isLt
      omega
    rw [heq, classify1D_self]
  unfold exchangeFace faceStayed faceIncoming faceOutgoing
  have hstayed : (st r).filter (fun p => !isOutgoing g a f target r p) = st r := by
    rw [List.filter_eq_self]
    intro p _
    unfold isOutgoing
    rw [hkeep r p]
    cases f <;> simp [Face.toDir]
  have hinc : (match recvNeighbor g a f r with
      | some src => (st src).filter (isOutgoing g a f target src)
      | none => []) = [] := by
    cases recvNeighbor g a f r with
    | none => rfl
    | some src =>
      rw [List.filter_eq_nil_iff]
      intro p _
      unfold isOutgoing
      rw [hkeep src p]
      cases f <;> simp [Face.toDir]
  rw [hstayed, hinc, List.append_nil]

/-- `exchangeAxisSimultaneous` is pointwise equal to `exchangeAxis`. -/
theorem exchangeAxis_eq_simultaneous (g : ProcGrid) (a : Axis)
    (target : P → GridPos g) (st : DistState g P) :
    exchangeAxis g a target st = exchangeAxisSimultaneous g a target st := by
  funext r
  have hno_hi_on_lo_inc : ∀ r' p, p ∈ faceIncoming g a .lo target st r' →
      isOutgoing g a .hi target r' p = false := by
    intro r' p hmem
    unfold faceIncoming at hmem
    cases hrecv : recvNeighbor g a .lo r' with
    | none => simp [hrecv] at hmem
    | some src =>
      simp only [hrecv] at hmem
      unfold faceOutgoing at hmem
      rw [List.mem_filter] at hmem
      unfold isOutgoing at hmem ⊢
      have hcls : classify1D (g.dim a) (g.periodic a) (src.coord a) ((target p).coord a) = .lo := by
        have := hmem.2
        simp only [Bool.and_eq_true, Face.toDir] at this
        exact of_decide_eq_true this.2
      have hstep : stepLo g a src = some r' :=
        (sendNeighbor_eq_some_iff_recvNeighbor_eq_some g a .lo src r').mpr hrecv
      unfold stepLo at hstep
      cases hstep1 : stepLo1D (g.dim a) (g.dim_pos a) (g.periodic a) (src.coord a) with
      | none => simp [hstep1] at hstep
      | some j =>
        simp only [hstep1, Option.map_some, Option.some.injEq] at hstep
        subst hstep
        rw [GridPos.coord_setCoord_same]
        have hne := classify1D_after_lo_ne_hi (g.dim a) (g.dim_pos a) (g.periodic a)
          (src.coord a) ((target p).coord a) j hcls hstep1
        simp [Face.toDir, hne]
  have hlo_hi_disj : ∀ r' p,
      isOutgoing g a .lo target r' p = true → isOutgoing g a .hi target r' p = false := by
    intro r' p hlo
    unfold isOutgoing at hlo ⊢
    simp only [Bool.and_eq_true, Face.toDir] at hlo
    have hcls : classify1D (g.dim a) (g.periodic a) (r'.coord a) ((target p).coord a) = .lo :=
      of_decide_eq_true hlo.2
    simp [Face.toDir, hcls]
  have hstayed : faceStayed g a .hi target (exchangeFace g a .lo target st) r =
      (st r).filter (fun p => !isOutgoing g a .lo target r p && !isOutgoing g a .hi target r p) ++
      faceIncoming g a .lo target st r := by
    unfold faceStayed exchangeFace faceStayed
    rw [List.filter_append, List.filter_filter]
    congr 1
    · apply List.filter_congr
      intro p _
      cases isOutgoing g a .lo target r p <;> cases isOutgoing g a .hi target r p <;> rfl
    · rw [List.filter_eq_self]
      intro p hp
      simp [hno_hi_on_lo_inc r p hp]
  have hincoming : faceIncoming g a .hi target (exchangeFace g a .lo target st) r =
      faceIncoming g a .hi target st r := by
    unfold faceIncoming
    cases hrecv : recvNeighbor g a .hi r with
    | none => rfl
    | some src =>
      dsimp only
      unfold faceOutgoing exchangeFace faceStayed
      rw [List.filter_append, List.filter_filter]
      have h1 : (faceIncoming g a .lo target st src).filter (isOutgoing g a .hi target src) = [] := by
        rw [List.filter_eq_nil_iff]
        intro p hp
        simp [hno_hi_on_lo_inc src p hp]
      rw [h1, List.append_nil]
      apply List.filter_congr
      intro p _
      by_cases hhi : isOutgoing g a .hi target src p = true
      · have hnotlo : isOutgoing g a .lo target src p = false := by
          cases hlo : isOutgoing g a .lo target src p
          · rfl
          · exfalso; have := hlo_hi_disj src p hlo; rw [hhi] at this; cases this
        simp [hhi, hnotlo]
      · simp at hhi
        simp [hhi]
  change faceStayed g a .hi target (exchangeFace g a .lo target st) r ++
    faceIncoming g a .hi target (exchangeFace g a .lo target st) r = _
  rw [hstayed, hincoming]
  rfl

/-- Exact equality between `comm.rs`'s `exchangeAxisComm` (including `decomp == 1` skip
    and `exchange_same_neighbor` aggregation) and `exchangeAxis`. -/
theorem exchangeAxisComm_eq_exchangeAxis (g : ProcGrid) (a : Axis)
    (target : P → GridPos g) (st : DistState g P) :
    exchangeAxisComm g a target st = exchangeAxis g a target st := by
  unfold exchangeAxisComm
  by_cases h1 : g.dim a = 1
  · simp only [h1, ↓reduceIte]
    unfold exchangeAxis
    rw [exchangeFace_eq_id_of_dim_eq_one g a .lo h1,
        exchangeFace_eq_id_of_dim_eq_one g a .hi h1]
  · simp only [h1, ↓reduceIte]
    rw [exchangeAxis_eq_simultaneous]
    funext r
    unfold exchangeAxisSimultaneous faceIncoming recvNeighbor
    cases hlo : stepLo g a r <;> cases hhi : stepHi g a r
    · simp
    · simp
    · simp
    · rename_i lo hi
      by_cases heq : lo = hi
      · subst heq; simp [List.append_assoc]
      · simp [heq]

/-- Exact equality between `comm.rs`'s 6-face loop (`exchange6FaceComm`) and `exchange6Face`. -/
theorem exchange6FaceComm_eq_exchange6Face (g : ProcGrid)
    (target : P → GridPos g) (st : DistState g P) :
    exchange6FaceComm g target st = exchange6Face g target st := by
  unfold exchange6FaceComm exchange6Face
  rw [exchangeAxisComm_eq_exchangeAxis,
      exchangeAxisComm_eq_exchangeAxis,
      exchangeAxisComm_eq_exchangeAxis]

/-- Exact equality between `comm.rs`'s multi-hop loop (`exchangeMultiHopComm`) and `exchangeMultiHop`. -/
theorem exchangeMultiHopComm_eq_exchangeMultiHop (g : ProcGrid)
    (target : P → GridPos g) (k : Nat) (st : DistState g P) :
    exchangeMultiHopComm g target k st = exchangeMultiHop g target k st := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [exchangeMultiHopComm, exchangeMultiHop, ih, exchange6FaceComm_eq_exchange6Face]

/-- Zero lost particles under 6-face exchange. -/
theorem no_lost_particles_exchange6Face (g : ProcGrid) [DecidableEq P]
    (target : P → GridPos g) (st : DistState g P) (p : P)
    (hp : p ∈ allParticles g st) :
    p ∈ allParticles g (exchange6Face g target st) :=
  (allParticles_perm_exchange6Face g target st).mem_iff.mpr hp

/-- Zero duplicated particles under 6-face exchange. -/
theorem no_duplicated_particles_exchange6Face (g : ProcGrid) [DecidableEq P]
    (target : P → GridPos g) (st : DistState g P)
    (hnd : (allParticles g st).Nodup) :
    (allParticles g (exchange6Face g target st)).Nodup :=
  (allParticles_perm_exchange6Face g target st).nodup_iff.mpr hnd

/-- Zero lost particles under multi-hop exchange. -/
theorem no_lost_particles_exchangeMultiHop (g : ProcGrid) [DecidableEq P]
    (target : P → GridPos g) (k : Nat) (st : DistState g P) (p : P)
    (hp : p ∈ allParticles g st) :
    p ∈ allParticles g (exchangeMultiHop g target k st) :=
  (allParticles_perm_exchangeMultiHop g target k st).mem_iff.mpr hp

/-- Zero duplicated particles under multi-hop exchange. -/
theorem no_duplicated_particles_exchangeMultiHop (g : ProcGrid) [DecidableEq P]
    (target : P → GridPos g) (k : Nat) (st : DistState g P)
    (hnd : (allParticles g st).Nodup) :
    (allParticles g (exchangeMultiHop g target k st)).Nodup :=
  (allParticles_perm_exchangeMultiHop g target k st).nodup_iff.mpr hnd

/-- Combined end-to-end theorem: if particle `p` has a unique owner initially, then
    after `k ≥ max(Px, Py, Pz)` sweeps of `exchangeMultiHopComm`, `target p` is the
    unique rank owning `p` (count 1 on `target p`, count 0 on all other ranks). -/
theorem uniqueOwner_target_exchangeMultiHopComm (g : ProcGrid) [DecidableEq P]
    (target : P → GridPos g) (st : DistState g P) (p : P)
    (hu : UniqueOwner g st p) {k : Nat} (hk : g.maxDim ≤ k) :
    let st' := exchangeMultiHopComm g target k st
    (st' (target p)).count p = 1 ∧ ∀ r' : GridPos g, r' ≠ target p → (st' r').count p = 0 := by
  dsimp only
  rw [exchangeMultiHopComm_eq_exchangeMultiHop]
  have hu' := uniqueOwner_exchangeMultiHop g target k st p hu
  have hex := exchangeMultiHop_converges g target st hk
  rcases hu' with ⟨r, hr1, hrest⟩
  have hmem : p ∈ exchangeMultiHop g target k st r :=
    List.count_pos_iff.mp (by omega)
  have hreq : r = target p := hex r p hmem
  subst hreq
  exact ⟨hr1, hrest⟩

/-- Combined end-to-end single-hop theorem: if particle `p` has a unique owner initially
    and every particle lies within `|dx|, |dy|, |dz| ≤ 1` of its target owner, then
    after a single `exchange6FaceComm`, `target p` is the unique rank owning `p`. -/
theorem uniqueOwner_target_exchange6FaceComm_single_hop (g : ProcGrid) [DecidableEq P]
    (target : P → GridPos g) (st : DistState g P) (p : P)
    (hu : UniqueOwner g st p)
    (h1hop : ∀ r q, q ∈ st r →
      ∃ dx dy dz : Int,
        (-1 ≤ dx ∧ dx ≤ 1) ∧ (-1 ≤ dy ∧ dy ≤ 1) ∧ (-1 ≤ dz ∧ dz ≤ 1) ∧
        AtGridOffset1D g.px g.periodicX r.x (target q).x dx ∧
        AtGridOffset1D g.py g.periodicY r.y (target q).y dy ∧
        AtGridOffset1D g.pz g.periodicZ r.z (target q).z dz) :
    let st' := exchange6FaceComm g target st
    (st' (target p)).count p = 1 ∧ ∀ r' : GridPos g, r' ≠ target p → (st' r').count p = 0 := by
  dsimp only
  rw [exchange6FaceComm_eq_exchange6Face]
  have hu' := uniqueOwner_exchange6Face g target st p hu
  have hex := exchange6Face_single_hop_correct g target st h1hop
  rcases hu' with ⟨r, hr1, hrest⟩
  have hmem : p ∈ exchange6Face g target st r :=
    List.count_pos_iff.mp (by omega)
  have hreq : r = target p := hex r p hmem
  subst hreq
  exact ⟨hr1, hrest⟩

/-! ## 11. 3D Domain Decomposition & PBC End-to-End Bridge -/

/-- Per-axis domain geometry: uniform periodic box when `per = true`,
    monotone split planes when `per = false`. -/
def AxisDecomp (n : Nat) (hn : 0 < n) : Bool → Type
  | true => UniformPeriodicAxis n hn
  | false => MonotonePlanes n hn

/-- Compute the owning rank along a non-periodic axis from monotone planes (clamped to
    the boundary rank if out-of-box; exact for all in-box coordinates `[plane 0, plane n)`). -/
def MonotonePlanes.ownerOf {n : Nat} {hn : 0 < n} (mp : MonotonePlanes n hn) (x : Int) : Fin n :=
  let rec go : (k : Nat) → k < n → Fin n
    | 0, h => ⟨0, h⟩
    | k + 1, h =>
      if mp.plane ⟨k + 1, by omega⟩ ≤ x then ⟨k + 1, h⟩
      else go k (by omega)
  go (n - 1) (by omega)

theorem MonotonePlanes.ownerOf_owns {n : Nat} {hn : 0 < n} (mp : MonotonePlanes n hn)
    (x : Int) (hlo : mp.plane ⟨0, by omega⟩ ≤ x) (hhi : x < mp.plane ⟨n, by omega⟩) :
    mp.owns (mp.ownerOf x) x := by
  suffices h : ∀ (k : Nat) (hk : k < n), x < mp.plane ⟨k + 1, by omega⟩ →
      mp.owns (MonotonePlanes.ownerOf.go mp x k hk) x by
    exact h (n - 1) (by omega) (by
      have : n - 1 + 1 = n := by omega
      simpa [this] using hhi)
  intro k
  induction k with
  | zero =>
    intro hk hlt
    exact ⟨hlo, hlt⟩
  | succ k ih =>
    intro hk hlt
    unfold MonotonePlanes.ownerOf.go
    by_cases hge : mp.plane ⟨k + 1, by omega⟩ ≤ x
    · simp only [hge, ↓reduceIte]
      exact ⟨hge, hlt⟩
    · simp only [hge, ↓reduceIte]
      exact ih (by omega) (by omega)

/-- Owning rank along an axis (periodic via `pbcWrap`, non-periodic via `MonotonePlanes`). -/
def axisOwner {n : Nat} {hn : 0 < n} : (per : Bool) → AxisDecomp n hn per → Int → Fin n
  | true, u, x => u.ownerOf x
  | false, mp, x => mp.ownerOf x

/-- 3D domain decomposition matching `Domain` in `crates/soil_core/src/domain.rs`. -/
structure DomainDecomp3D (g : ProcGrid) where
  dx : AxisDecomp g.px g.hpx g.periodicX
  dy : AxisDecomp g.py g.hpy g.periodicY
  dz : AxisDecomp g.pz g.hpz g.periodicZ

/-- Target owning rank in `GridPos g` for a 3D coordinate `(x, y, z)` after PBC. -/
def DomainDecomp3D.ownerOf {g : ProcGrid} (d : DomainDecomp3D g) (pos : Int × Int × Int) : GridPos g :=
  { x := axisOwner g.periodicX d.dx pos.1
    y := axisOwner g.periodicY d.dy pos.2.1
    z := axisOwner g.periodicZ d.dz pos.2.2 }

/-- End-to-end 3D geometric multi-hop exchange: for any particle type with 3D coordinates,
    `exchangeMultiHopComm` preserves the global particle multiset, preserves unique
    ownership, converges to exact geometric ownership in at most `max(Px, Py, Pz)` sweeps,
    and remains fixed thereafter. -/
theorem exchangeMultiHopComm_geometric_3D (g : ProcGrid) [DecidableEq P]
    (d : DomainDecomp3D g) (pos : P → Int × Int × Int) (st : DistState g P)
    {k : Nat} (hk : g.maxDim ≤ k) :
    let target := fun p => d.ownerOf (pos p)
    let st' := exchangeMultiHopComm g target k st
    (allParticles g st').Perm (allParticles g st) ∧
    totalParticles g st' = totalParticles g st ∧
    ExactOwnership g target st' ∧
    (∀ m, exchangeMultiHopComm g target (k + m) st = st') := by
  dsimp only
  rw [exchangeMultiHopComm_eq_exchangeMultiHop]
  refine ⟨allParticles_perm_exchangeMultiHop g _ k st,
          totalParticles_exchangeMultiHop g _ k st,
          exchangeMultiHop_converges g _ st hk,
          fun m => by
            rw [exchangeMultiHopComm_eq_exchangeMultiHop]
            exact exchangeMultiHop_fixed_after_maxDim g _ st hk m⟩

end SoilProof.Exchange
