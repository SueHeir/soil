/-
  SoilProof.Borders
  =================
  Formalization and machine-checked proofs of SOIL's LAMMPS-style 6-face
  sequential ghost border construction (`crates/soil_core/src/comm.rs`:
  `comm_setup`, `pack_border_atoms`, `borders`, `SwapData`, `forward_comm`).

  Pure Lean 4 (v4.36.0, Init/Std only) — zero `sorry`, zero `admit`, zero custom
  `axiom` declarations.
-/

namespace SoilProof.Borders

-- ============================================================================
-- 1. Axes, Directions, and 3D Integer Vectors
-- ============================================================================

/-- Coordinate axis (`dim = 0, 1, 2` in `comm.rs`). -/
inductive Axis where
  | x
  | y
  | z
  deriving DecidableEq, Repr

/-- Swap direction along an axis (`swap = 0` sends to `-`, `swap = 1` sends to `+`). -/
inductive Dir where
  | lo
  | hi
  deriving DecidableEq, Repr

/-- Opposite swap direction (`(swap + 1) % 2` in `comm.rs`). -/
def Dir.opp : Dir → Dir
  | .lo => .hi
  | .hi => .lo

@[simp] theorem Dir.opp_opp (d : Dir) : d.opp.opp = d := by
  cases d <;> rfl

/-- 3D integer vector (exact coordinates or periodic image shifts). -/
structure Vec3 where
  x : Int
  y : Int
  z : Int
  deriving DecidableEq, Repr

namespace Vec3

def zero : Vec3 := ⟨0, 0, 0⟩

def add (a b : Vec3) : Vec3 := ⟨a.x + b.x, a.y + b.y, a.z + b.z⟩

instance : Add Vec3 := ⟨Vec3.add⟩

@[simp] theorem add_x (a b : Vec3) : (a + b).x = a.x + b.x := rfl
@[simp] theorem add_y (a b : Vec3) : (a + b).y = a.y + b.y := rfl
@[simp] theorem add_z (a b : Vec3) : (a + b).z = a.z + b.z := rfl

theorem ext {u v : Vec3} (hx : u.x = v.x) (hy : u.y = v.y) (hz : u.z = v.z) : u = v := by
  cases u; cases v; simp_all

@[simp] theorem zero_add (a : Vec3) : Vec3.zero + a = a := by
  cases a; apply Vec3.ext <;> simp [Vec3.zero]

@[simp] theorem add_zero (a : Vec3) : a + Vec3.zero = a := by
  cases a; apply Vec3.ext <;> simp [Vec3.zero]

theorem add_assoc (a b c : Vec3) : (a + b) + c = a + (b + c) := by
  cases a; cases b; cases c
  apply Vec3.ext <;> simp [Int.add_assoc]

/-- Component accessor by axis. -/
def get (v : Vec3) : Axis → Int
  | .x => v.x
  | .y => v.y
  | .z => v.z

/-- Unit-axis vector with `k` along `a` and `0` on the other two axes. -/
def axisVec (a : Axis) (k : Int) : Vec3 :=
  match a with
  | .x => ⟨k, 0, 0⟩
  | .y => ⟨0, k, 0⟩
  | .z => ⟨0, 0, k⟩

@[simp] theorem get_zero (a : Axis) : Vec3.zero.get a = 0 := by
  cases a <;> rfl

@[simp] theorem get_add (u v : Vec3) (a : Axis) : (u + v).get a = u.get a + v.get a := by
  cases a <;> rfl

@[simp] theorem get_axisVec_self (a : Axis) (k : Int) : (axisVec a k).get a = k := by
  cases a <;> rfl

theorem get_axisVec_ne {a b : Axis} (h : a ≠ b) (k : Int) : (axisVec a k).get b = 0 := by
  cases a <;> cases b <;> first | rfl | exact absurd rfl h

end Vec3

-- ============================================================================
-- 2. 3D Cartesian Processor Grid and Subdomain Geometry
-- ============================================================================

/-- 3D Cartesian processor grid with uniform orthogonal subdomains, per-axis
    periodicity flags, and ghost cutoff `rc` (`0 ≤ rc ≤ subLen`). -/
structure Grid where
  px : Nat
  py : Nat
  pz : Nat
  hpx : 0 < px
  hpy : 0 < py
  hpz : 0 < pz
  lo : Vec3
  subLen : Vec3
  hsubX : 0 < subLen.x
  hsubY : 0 < subLen.y
  hsubZ : 0 < subLen.z
  periodicX : Bool
  periodicY : Bool
  periodicZ : Bool
  rc : Int
  hrc_nonneg : 0 ≤ rc
  hrc_le_x : rc ≤ subLen.x
  hrc_le_y : rc ≤ subLen.y
  hrc_le_z : rc ≤ subLen.z

namespace Grid

def procs (g : Grid) : Axis → Nat
  | .x => g.px
  | .y => g.py
  | .z => g.pz

theorem procs_pos (g : Grid) (a : Axis) : 0 < g.procs a := by
  cases a
  · exact g.hpx
  · exact g.hpy
  · exact g.hpz

def periodic (g : Grid) : Axis → Bool
  | .x => g.periodicX
  | .y => g.periodicY
  | .z => g.periodicZ

def loAxis (g : Grid) (a : Axis) : Int := g.lo.get a

def subLenAxis (g : Grid) (a : Axis) : Int := g.subLen.get a

theorem subLenAxis_pos (g : Grid) (a : Axis) : 0 < g.subLenAxis a := by
  cases a
  · exact g.hsubX
  · exact g.hsubY
  · exact g.hsubZ

theorem rc_le_subLen (g : Grid) (a : Axis) : g.rc ≤ g.subLenAxis a := by
  cases a
  · exact g.hrc_le_x
  · exact g.hrc_le_y
  · exact g.hrc_le_z

/-- Global box length along axis `a`: `P_a * sub_length[a]`. -/
def boxLen (g : Grid) (a : Axis) : Int :=
  (g.procs a : Int) * g.subLenAxis a

/-- Apply a periodic image shift `s` to position `p`: `p + (s.x*Lx, s.y*Ly, s.z*Lz)`. -/
def shiftPos (g : Grid) (p s : Vec3) : Vec3 :=
  ⟨p.x + s.x * g.boxLen .x,
   p.y + s.y * g.boxLen .y,
   p.z + s.z * g.boxLen .z⟩

@[simp] theorem shiftPos_get (g : Grid) (p s : Vec3) (a : Axis) :
    (g.shiftPos p s).get a = p.get a + s.get a * g.boxLen a := by
  cases a <;> rfl

@[simp] theorem shiftPos_zero (g : Grid) (p : Vec3) : g.shiftPos p Vec3.zero = p := by
  cases p
  simp [shiftPos, Vec3.zero]

theorem shiftPos_add (g : Grid) (p s1 s2 : Vec3) :
    g.shiftPos (g.shiftPos p s1) s2 = g.shiftPos p (s1 + s2) := by
  apply Vec3.ext <;> simp [shiftPos, Int.add_mul, Int.add_assoc]

/-- Valid periodic shift along a single axis: `{-1, 0, +1}` if periodic, `{0}` if not. -/
def validShiftAxis (g : Grid) (a : Axis) (s : Int) : Prop :=
  if g.periodic a then (s = -1 ∨ s = 0 ∨ s = 1) else s = 0

/-- Valid 3D periodic image shift `s ∈ {-1, 0, +1}^3` respecting per-axis periodicity. -/
def validShift (g : Grid) (s : Vec3) : Prop :=
  ∀ a : Axis, g.validShiftAxis a (s.get a)

theorem validShift_zero (g : Grid) : g.validShift Vec3.zero := by
  intro a
  simp only [validShiftAxis, Vec3.get_zero]
  split <;> simp

end Grid

/-- Valid 3D Cartesian rank coordinates `(rx, ry, rz)` on grid `g`. -/
structure Rank (g : Grid) where
  rx : Nat
  ry : Nat
  rz : Nat
  hrx : rx < g.px
  hry : ry < g.py
  hrz : rz < g.pz
  deriving DecidableEq

namespace Rank

def coord {g : Grid} (r : Rank g) : Axis → Nat
  | .x => r.rx
  | .y => r.ry
  | .z => r.rz

theorem coord_lt {g : Grid} (r : Rank g) (a : Axis) : r.coord a < g.procs a := by
  cases a
  · exact r.hrx
  · exact r.hry
  · exact r.hrz

/-- Update a single coordinate of a rank. -/
def setCoord {g : Grid} (r : Rank g) (a : Axis) (v : Nat) (hv : v < g.procs a) : Rank g :=
  match a with
  | .x => { r with rx := v, hrx := hv }
  | .y => { r with ry := v, hry := hv }
  | .z => { r with rz := v, hrz := hv }

@[simp] theorem coord_setCoord_self {g : Grid} (r : Rank g) (a : Axis) (v : Nat) (hv : v < g.procs a) :
    (r.setCoord a v hv).coord a = v := by
  cases a <;> rfl

theorem coord_setCoord_ne {g : Grid} (r : Rank g) {a b : Axis} (h : a ≠ b)
    (v : Nat) (hv : v < g.procs a) :
    (r.setCoord a v hv).coord b = r.coord b := by
  cases a <;> cases b <;> first | rfl | exact absurd rfl h

theorem ext {g : Grid} {r1 r2 : Rank g}
    (hx : r1.rx = r2.rx) (hy : r1.ry = r2.ry) (hz : r1.rz = r2.rz) : r1 = r2 := by
  cases r1; cases r2; simp_all

theorem ext_coord {g : Grid} {r1 r2 : Rank g}
    (h : ∀ a : Axis, r1.coord a = r2.coord a) : r1 = r2 :=
  ext (h .x) (h .y) (h .z)

/-- Linear MPI rank matching `pos_to_rank` in `comm.rs`. -/
def toLinear {g : Grid} (r : Rank g) : Nat :=
  r.rx * g.py * g.pz + r.ry * g.pz + r.rz

end Rank

/-- Lower subdomain face along axis `a` (`sub_domain_low[dim]`). -/
def subLo (g : Grid) (r : Rank g) (a : Axis) : Int :=
  g.loAxis a + (r.coord a : Int) * g.subLenAxis a

/-- Upper subdomain face along axis `a` (`sub_domain_high[dim]`). -/
def subHi (g : Grid) (r : Rank g) (a : Axis) : Int :=
  g.loAxis a + ((r.coord a : Int) + 1) * g.subLenAxis a

theorem subHi_eq_subLo_add (g : Grid) (r : Rank g) (a : Axis) :
    subHi g r a = subLo g r a + g.subLenAxis a := by
  simp only [subHi, subLo, Int.add_mul, Int.one_mul, Int.add_assoc]

/-- Half-open subdomain membership along axis `a`: `subLo ≤ q < subHi`. -/
def inSubdomainAxis (g : Grid) (r : Rank g) (a : Axis) (q : Int) : Prop :=
  subLo g r a ≤ q ∧ q < subHi g r a

/-- Half-open 3D subdomain membership for an owned atom. -/
def inSubdomain (g : Grid) (r : Rank g) (p : Vec3) : Prop :=
  ∀ a : Axis, inSubdomainAxis g r a (p.get a)

/-- Coordinate `x` lies within ghost cutoff `r_c` of `r`'s subdomain along axis `a`:
    there exists `q` in `[subLo, subHi)` with `|x - q| ≤ r_c`. -/
def withinCutoffAxis (g : Grid) (r : Rank g) (a : Axis) (x : Int) : Prop :=
  ∃ q : Int, inSubdomainAxis g r a q ∧ -g.rc ≤ x - q ∧ x - q ≤ g.rc

/-- Position `p` lies within ghost cutoff `r_c` of `r`'s subdomain along all 3 axes
    (`|dx| ≤ r_c`, `|dy| ≤ r_c`, `|dz| ≤ r_c`). -/
def withinCutoff (g : Grid) (r : Rank g) (p : Vec3) : Prop :=
  ∀ a : Axis, withinCutoffAxis g r a (p.get a)

/-- Exact characterization of `withinCutoffAxis` for half-open subdomains `[subLo, subHi)`:
    `subLo - r_c ≤ x < subHi + r_c`. This explains `comm.rs`'s asymmetric skin tests
    (`pos < lo_face + r_c` for `-` swap, `pos >= hi_face - r_c` for `+` swap). -/
theorem withinCutoffAxis_iff (g : Grid) (r : Rank g) (a : Axis) (x : Int) :
    withinCutoffAxis g r a x ↔ subLo g r a - g.rc ≤ x ∧ x < subHi g r a + g.rc := by
  have hlen : 0 < g.subLenAxis a := g.subLenAxis_pos a
  have hhi : subHi g r a = subLo g r a + g.subLenAxis a := subHi_eq_subLo_add g r a
  have hrc : 0 ≤ g.rc := g.hrc_nonneg
  constructor
  · rintro ⟨q, ⟨hq1, hq2⟩, hd1, hd2⟩
    omega
  · rintro ⟨hx1, hx2⟩
    by_cases h1 : x < subLo g r a
    · exact ⟨subLo g r a, ⟨by omega, by omega⟩, by omega, by omega⟩
    · by_cases h2 : x < subHi g r a
      · exact ⟨x, ⟨by omega, h2⟩, by omega, by omega⟩
      · exact ⟨subHi g r a - 1, ⟨by omega, by omega⟩, by omega, by omega⟩

-- ============================================================================
-- 3. Neighbor Topology (`comm_setup` in `comm.rs`)
-- ============================================================================

/-- Destination neighbor rank for `(a, d)` (`topo.swap_directions[swap][dim]`). -/
def neighborRank (g : Grid) (r : Rank g) (a : Axis) (d : Dir) : Option (Rank g) :=
  match d with
  | .lo =>
    if h : 1 ≤ r.coord a then
      some (r.setCoord a (r.coord a - 1) (by have := r.coord_lt a; omega))
    else if g.periodic a then
      some (r.setCoord a (g.procs a - 1) (by have := g.procs_pos a; omega))
    else
      none
  | .hi =>
    if h : r.coord a + 1 < g.procs a then
      some (r.setCoord a (r.coord a + 1) h)
    else if g.periodic a then
      some (r.setCoord a 0 (g.procs_pos a))
    else
      none

/-- Source neighbor rank we receive from during `(a, d)`
    (`topo.swap_directions[(swap + 1) % 2][dim]`). -/
def fromRank (g : Grid) (r : Rank g) (a : Axis) (d : Dir) : Option (Rank g) :=
  neighborRank g r a d.opp

/-- Periodic shift multiplier (`-1`, `0`, or `+1`) applied when `r` sends in `(a, d)`
    (`topo.periodic_swap[swap][dim]`). -/
def periodicSwap (g : Grid) (r : Rank g) (a : Axis) (d : Dir) : Int :=
  match d with
  | .lo => if r.coord a = 0 ∧ g.periodic a then 1 else 0
  | .hi => if r.coord a + 1 = g.procs a ∧ g.periodic a then -1 else 0

theorem periodicSwap_valid (g : Grid) (r : Rank g) (a : Axis) (d : Dir) :
    g.validShiftAxis a (periodicSwap g r a d) := by
  cases d <;> simp only [periodicSwap, Grid.validShiftAxis]
  · cases hper : g.periodic a
    · simp
    · by_cases h : r.coord a = 0 <;> simp [h]
  · cases hper : g.periodic a
    · simp
    · by_cases h : r.coord a + 1 = g.procs a <;> simp [h]

/-- Reciprocity of `neighborRank` and `fromRank`: `r1` sends to `r2` in `(a, d)`
    iff `r2` receives from `r1` in `(a, d)`. -/
theorem neighborRank_iff_fromRank (g : Grid) (r1 r2 : Rank g) (a : Axis) (d : Dir) :
    neighborRank g r1 a d = some r2 ↔ fromRank g r2 a d = some r1 := by
  have hlt1 := r1.coord_lt a
  have hlt2 := r2.coord_lt a
  have hpos := g.procs_pos a
  cases d
  · -- d = .lo, d.opp = .hi
    simp only [fromRank, Dir.opp, neighborRank]
    constructor
    · intro h
      split at h
      · injection h with h; subst h
        have hlt : r1.coord a - 1 + 1 < g.procs a := by omega
        simp only [Rank.coord_setCoord_self, hlt, ↓reduceDIte]
        congr 1; apply Rank.ext_coord; intro b
        by_cases hab : a = b
        · subst hab; simp; omega
        · simp [Rank.coord_setCoord_ne _ hab]
      · split at h
        · injection h with h; subst h
          have hnot : ¬ (g.procs a - 1 + 1 < g.procs a) := by omega
          have hper : g.periodic a = true := by assumption
          simp only [Rank.coord_setCoord_self, hnot, ↓reduceDIte, hper, ↓reduceIte]
          congr 1; apply Rank.ext_coord; intro b
          by_cases hab : a = b
          · subst hab; simp; omega
          · simp [Rank.coord_setCoord_ne _ hab]
        · contradiction
    · intro h
      split at h
      · injection h with h; subst h
        have hge : 1 ≤ r2.coord a + 1 := by omega
        simp only [Rank.coord_setCoord_self, hge, ↓reduceDIte]
        congr 1; apply Rank.ext_coord; intro b
        by_cases hab : a = b
        · subst hab; simp
        · simp [Rank.coord_setCoord_ne _ hab]
      · split at h
        · injection h with h; subst h
          have hnot : ¬ (1 ≤ 0) := by omega
          have hper : g.periodic a = true := by assumption
          simp only [Rank.coord_setCoord_self, hnot, ↓reduceDIte, hper, ↓reduceIte]
          congr 1; apply Rank.ext_coord; intro b
          by_cases hab : a = b
          · subst hab; simp; omega
          · simp [Rank.coord_setCoord_ne _ hab]
        · contradiction
  · -- d = .hi, d.opp = .lo
    simp only [fromRank, Dir.opp, neighborRank]
    constructor
    · intro h
      split at h
      · injection h with h; subst h
        have hge : 1 ≤ r1.coord a + 1 := by omega
        simp only [Rank.coord_setCoord_self, hge, ↓reduceDIte]
        congr 1; apply Rank.ext_coord; intro b
        by_cases hab : a = b
        · subst hab; simp
        · simp [Rank.coord_setCoord_ne _ hab]
      · split at h
        · injection h with h; subst h
          have hnot : ¬ (1 ≤ 0) := by omega
          have hper : g.periodic a = true := by assumption
          simp only [Rank.coord_setCoord_self, hnot, ↓reduceDIte, hper, ↓reduceIte]
          congr 1; apply Rank.ext_coord; intro b
          by_cases hab : a = b
          · subst hab; simp; omega
          · simp [Rank.coord_setCoord_ne _ hab]
        · contradiction
    · intro h
      split at h
      · injection h with h; subst h
        have hlt : r2.coord a - 1 + 1 < g.procs a := by omega
        simp only [Rank.coord_setCoord_self, hlt, ↓reduceDIte]
        congr 1; apply Rank.ext_coord; intro b
        by_cases hab : a = b
        · subst hab; simp; omega
        · simp [Rank.coord_setCoord_ne _ hab]
      · split at h
        · injection h with h; subst h
          have hnot : ¬ (g.procs a - 1 + 1 < g.procs a) := by omega
          have hper : g.periodic a = true := by assumption
          simp only [Rank.coord_setCoord_self, hnot, ↓reduceDIte, hper, ↓reduceIte]
          congr 1; apply Rank.ext_coord; intro b
          by_cases hab : a = b
          · subst hab; simp; omega
          · simp [Rank.coord_setCoord_ne _ hab]
        · contradiction

-- ============================================================================
-- 4. Border Pass State, SwapData, and 6-Face X -> Y -> Z Construction
-- ============================================================================

/-- An atom entry stored on a rank (either owned in `0..nlocal` or ghost in `nlocal..total`).
    `srcRank`, `srcIdx`, and `shift` are provenance metadata; `inSkin` and `forwardComm`
    depend ONLY on `pos` and `SwapData`. -/
structure AtomEntry (g : Grid) where
  pos : Vec3
  srcRank : Rank g
  srcIdx : Nat
  shift : Vec3
  deriving DecidableEq

/-- Saved per-swap sendlist metadata matching `SwapData` in `comm.rs`. -/
structure SwapData (g : Grid) where
  axis : Axis
  dir : Dir
  sendIndices : List Nat
  recvStart : Nat
  recvCount : Nat
  toProc : Option (Rank g)
  fromProc : Option (Rank g)
  periodicShift : Vec3
  deriving DecidableEq

/-- Global state across all ranks during/after `borders`. -/
structure BorderState (g : Grid) where
  atoms : Rank g → List (AtomEntry g)
  swaps : Rank g → List (SwapData g)

/-- Skin selection test matching `pack_border_atoms` in `comm.rs` (lines 492-496):
    - `swap = 0` (`Dir.lo`): `pos[dim] < sub_domain_low[dim] + ghost_cutoff`
    - `swap = 1` (`Dir.hi`): `pos[dim] >= sub_domain_high[dim] - ghost_cutoff` -/
def inSkin (g : Grid) (r : Rank g) (a : Axis) (d : Dir) (pos : Vec3) : Bool :=
  match d with
  | .lo => decide (pos.get a < subLo g r a + g.rc)
  | .hi => decide (pos.get a ≥ subHi g r a - g.rc)

/-- Initial state before `borders`: each rank holds only its owned atoms `0..nlocal-1`. -/
def initState (g : Grid) (owned : Rank g → List Vec3) : BorderState g where
  atoms r := (owned r).zipIdx.map fun (p, i) =>
    { pos := p, srcRank := r, srcIdx := i, shift := Vec3.zero }
  swaps _ := []

/-- Indices in `0..scanEnd-1` selected for packing on rank `r` during swap `(a, d)`. -/
def packIndices (g : Grid) (st : BorderState g) (r : Rank g)
    (a : Axis) (d : Dir) (scanEnd : Nat) : List Nat :=
  (List.range scanEnd).filter fun i =>
    match (st.atoms r)[i]? with
    | some e => inSkin g r a d e.pos
    | none => false

/-- Ghosts received by rank `r` during swap `(a, d)` with per-rank scan bound `scanEnd`. -/
def recvGhosts (g : Grid) (st : BorderState g) (r : Rank g)
    (a : Axis) (d : Dir) (scanEnd : Rank g → Nat) : List (AtomEntry g) :=
  match fromRank g r a d with
  | none => []
  | some sender =>
    let s := Vec3.axisVec a (periodicSwap g sender a d)
    (packIndices g st sender a d (scanEnd sender)).filterMap fun i =>
      ((st.atoms sender)[i]?).map fun e =>
        { pos := g.shiftPos e.pos s
          srcRank := e.srcRank
          srcIdx := e.srcIdx
          shift := e.shift + s }

/-- Execute one face swap `(a, d)` simultaneously across all ranks, scanning `0..scanEnd r`. -/
def runSwap (g : Grid) (a : Axis) (d : Dir) (scanEnd : Rank g → Nat)
    (st : BorderState g) : BorderState g where
  atoms r := st.atoms r ++ recvGhosts g st r a d scanEnd
  swaps r := st.swaps r ++
    [{ axis := a
       dir := d
       sendIndices := packIndices g st r a d (scanEnd r)
       recvStart := (st.atoms r).length
       recvCount := (recvGhosts g st r a d scanEnd).length
       toProc := neighborRank g r a d
       fromProc := fromRank g r a d
       periodicShift := Vec3.axisVec a (periodicSwap g r a d) }]

/-- Execute both `-a` (`Dir.lo`) and `+a` (`Dir.hi`) swaps along axis `a`,
    capturing the scan range once before the pair (matching the first hop of `borders`;
    `rc ≤ subLen` makes later hops unnecessary). -/
def runAxis (g : Grid) (a : Axis) (st : BorderState g) : BorderState g :=
  let dimScanEnd := fun r => (st.atoms r).length
  let stLo := runSwap g a .lo dimScanEnd st
  runSwap g a .hi dimScanEnd stLo

/-- Full LAMMPS-style 6-face sequential border construction: `X -> Y -> Z`.
    Y-swaps forward owned + X-ghosts; Z-swaps forward owned + X-ghosts + Y-ghosts. -/
def runBorders (g : Grid) (owned : Rank g → List Vec3) : BorderState g :=
  let st0 := initState g owned
  let stX := runAxis g .x st0
  let stY := runAxis g .y stX
  runAxis g .z stY

-- ============================================================================
-- 5. Helper Lemmas for List / Swap / Axis Transport
-- ============================================================================

private theorem mem_iff_exists_getElem? {α : Type} {xs : List α} {x : α} :
    x ∈ xs ↔ ∃ i : Nat, xs[i]? = some x := by
  constructor
  · intro h
    induction xs with
    | nil => cases h
    | cons a t ih =>
      cases h with
      | head => exact ⟨0, rfl⟩
      | tail _ ht =>
        obtain ⟨i, hi⟩ := ih ht
        exact ⟨i + 1, hi⟩
  · rintro ⟨i, hi⟩
    exact List.mem_of_getElem? hi

private theorem lt_length_of_getElem?_eq_some {α : Type} {xs : List α} {i : Nat} {x : α}
    (h : xs[i]? = some x) : i < xs.length := by
  cases Nat.lt_or_ge i xs.length with
  | inl hlt => exact hlt
  | inr hge =>
    have hnone : xs[i]? = none := List.getElem?_eq_none hge
    rw [hnone] at h; cases h

private theorem getElem?_append_left_of_some {α : Type} {xs ys : List α} {i : Nat} {x : α}
    (h : xs[i]? = some x) : (xs ++ ys)[i]? = some x := by
  rw [List.getElem?_append_left (lt_length_of_getElem?_eq_some h), h]

private theorem getElem?_append_right_of_some {α : Type} {xs ys : List α} {j : Nat} {y : α}
    (h : ys[j]? = some y) : (xs ++ ys)[xs.length + j]? = some y := by
  rw [List.getElem?_append_right (Nat.le_add_right xs.length j)]
  simp [h]

theorem initState_atoms_length (g : Grid) (owned : Rank g → List Vec3) (r : Rank g) :
    ((initState g owned).atoms r).length = (owned r).length := by
  simp [initState]

theorem initState_atoms_getElem? (g : Grid) (owned : Rank g → List Vec3)
    (r : Rank g) (i : Nat) (p : Vec3) (h : (owned r)[i]? = some p) :
    ((initState g owned).atoms r)[i]? =
      some { pos := p, srcRank := r, srcIdx := i, shift := Vec3.zero } := by
  simp only [initState, List.getElem?_map, List.getElem?_zipIdx]
  rw [h]
  simp

theorem runSwap_atoms_length_le (g : Grid) (a : Axis) (d : Dir)
    (scanEnd : Rank g → Nat) (st : BorderState g) (r : Rank g) :
    (st.atoms r).length ≤ ((runSwap g a d scanEnd st).atoms r).length := by
  simp [runSwap]

theorem runAxis_atoms_length_le (g : Grid) (a : Axis) (st : BorderState g) (r : Rank g) :
    (st.atoms r).length ≤ ((runAxis g a st).atoms r).length := by
  unfold runAxis
  exact Nat.le_trans (runSwap_atoms_length_le g a .lo _ st r)
    (runSwap_atoms_length_le g a .hi _ _ r)

theorem runSwap_preserves (g : Grid) (a : Axis) (d : Dir)
    (scanEnd : Rank g → Nat) (st : BorderState g)
    (r : Rank g) (i : Nat) (e : AtomEntry g)
    (h : (st.atoms r)[i]? = some e) :
    ((runSwap g a d scanEnd st).atoms r)[i]? = some e :=
  getElem?_append_left_of_some h

theorem runAxis_preserves (g : Grid) (a : Axis) (st : BorderState g)
    (r : Rank g) (i : Nat) (e : AtomEntry g)
    (h : (st.atoms r)[i]? = some e) :
    ((runAxis g a st).atoms r)[i]? = some e :=
  runSwap_preserves g a .hi _ _ r i e (runSwap_preserves g a .lo _ st r i e h)

theorem runSwap_delivers (g : Grid) (a : Axis) (d : Dir)
    (scanEnd : Rank g → Nat) (st : BorderState g)
    (r_from r_to : Rank g) (i : Nat) (e : AtomEntry g)
    (hfrom : neighborRank g r_from a d = some r_to)
    (hi : i < scanEnd r_from)
    (he : (st.atoms r_from)[i]? = some e)
    (hskin : inSkin g r_from a d e.pos = true) :
    ∃ idx : Nat,
      (st.atoms r_to).length ≤ idx ∧
      ((runSwap g a d scanEnd st).atoms r_to)[idx]? =
        some { pos := g.shiftPos e.pos (Vec3.axisVec a (periodicSwap g r_from a d))
               srcRank := e.srcRank
               srcIdx := e.srcIdx
               shift := e.shift + Vec3.axisVec a (periodicSwap g r_from a d) } := by
  have hrec : fromRank g r_to a d = some r_from :=
    (neighborRank_iff_fromRank g r_from r_to a d).mp hfrom
  have hmem_pack : i ∈ packIndices g st r_from a d (scanEnd r_from) := by
    simp only [packIndices, List.mem_filter, List.mem_range]
    exact ⟨hi, by rw [he]; exact hskin⟩
  have hmem_recv :
      { pos := g.shiftPos e.pos (Vec3.axisVec a (periodicSwap g r_from a d))
        srcRank := e.srcRank
        srcIdx := e.srcIdx
        shift := e.shift + Vec3.axisVec a (periodicSwap g r_from a d) } ∈
      recvGhosts g st r_to a d scanEnd := by
    simp only [recvGhosts, hrec, List.mem_filterMap]
    exact ⟨i, hmem_pack, by rw [he]; rfl⟩
  obtain ⟨j, hj⟩ := mem_iff_exists_getElem?.mp hmem_recv
  refine ⟨(st.atoms r_to).length + j, Nat.le_add_right _ _, ?_⟩
  exact getElem?_append_right_of_some hj

theorem runAxis_delivers_lo (g : Grid) (a : Axis) (st : BorderState g)
    (r_from r_to : Rank g) (i : Nat) (e : AtomEntry g)
    (hfrom : neighborRank g r_from a .lo = some r_to)
    (he : (st.atoms r_from)[i]? = some e)
    (hskin : inSkin g r_from a .lo e.pos = true) :
    ∃ idx : Nat,
      (st.atoms r_to).length ≤ idx ∧
      ((runAxis g a st).atoms r_to)[idx]? =
        some { pos := g.shiftPos e.pos (Vec3.axisVec a (periodicSwap g r_from a .lo))
               srcRank := e.srcRank
               srcIdx := e.srcIdx
               shift := e.shift + Vec3.axisVec a (periodicSwap g r_from a .lo) } := by
  have hi : i < (st.atoms r_from).length := lt_length_of_getElem?_eq_some he
  obtain ⟨idx, hge, hidx⟩ := runSwap_delivers g a .lo (fun r => (st.atoms r).length) st
    r_from r_to i e hfrom hi he hskin
  exact ⟨idx, hge, runSwap_preserves g a .hi _ _ r_to idx _ hidx⟩

theorem runAxis_delivers_hi (g : Grid) (a : Axis) (st : BorderState g)
    (r_from r_to : Rank g) (i : Nat) (e : AtomEntry g)
    (hfrom : neighborRank g r_from a .hi = some r_to)
    (he : (st.atoms r_from)[i]? = some e)
    (hskin : inSkin g r_from a .hi e.pos = true) :
    ∃ idx : Nat,
      (st.atoms r_to).length ≤ idx ∧
      ((runAxis g a st).atoms r_to)[idx]? =
        some { pos := g.shiftPos e.pos (Vec3.axisVec a (periodicSwap g r_from a .hi))
               srcRank := e.srcRank
               srcIdx := e.srcIdx
               shift := e.shift + Vec3.axisVec a (periodicSwap g r_from a .hi) } := by
  have hi : i < (st.atoms r_from).length := lt_length_of_getElem?_eq_some he
  let dimScanEnd := fun r => (st.atoms r).length
  let stLo := runSwap g a .lo dimScanEnd st
  have heLo : (stLo.atoms r_from)[i]? = some e := runSwap_preserves g a .lo dimScanEnd st r_from i e he
  obtain ⟨idx, hge, hidx⟩ := runSwap_delivers g a .hi dimScanEnd stLo
    r_from r_to i e hfrom hi heLo hskin
  exact ⟨idx, Nat.le_trans (runSwap_atoms_length_le g a .lo dimScanEnd st r_to) hge, hidx⟩

-- ============================================================================
-- 6. 1D Axis Transport Dichotomy & 26-Neighbor 3D Halo Completeness
-- ============================================================================

private theorem int_mul_lt_cancel_right {a b c : Int} (hc : 0 < c) (h : a * c < b * c) : a < b := by
  by_cases hlt : a < b
  · exact hlt
  · have hge : b ≤ a := by omega
    have hmul : b * c ≤ a * c := Int.mul_le_mul_of_nonneg_right hge (Int.le_of_lt hc)
    omega

/-- Exact 1D transport characterization along axis `a`:
    If `x` lies in `r_src`'s subdomain and its periodic image `x + s * L_a` lies
    within `r_c` of `r_dst`'s subdomain (`0 ≤ r_c ≤ subLen_a`), then either:
    - no hop is needed (`r_src.coord a = r_dst.coord a ∧ s = 0`), OR
    - the `-a` (`Dir.lo`) swap sends from `r_src` to `r_src[a := r_dst.coord a]`
      with exact periodic shift `s` and `x` passes the `Dir.lo` skin test, OR
    - the `+a` (`Dir.hi`) swap sends from `r_src` to `r_src[a := r_dst.coord a]`
      with exact periodic shift `s` and `x` passes the `Dir.hi` skin test. -/
theorem axis_step_trichotomy (g : Grid) (a : Axis)
    (r_src r_dst : Rank g) (s : Int) (x : Int)
    (hin : inSubdomainAxis g r_src a x)
    (hs : g.validShiftAxis a s)
    (hcut : withinCutoffAxis g r_dst a (x + s * g.boxLen a)) :
    let r_next := r_src.setCoord a (r_dst.coord a) (r_dst.coord_lt a)
    (r_src.coord a = r_dst.coord a ∧ s = 0) ∨
    (neighborRank g r_src a .lo = some r_next ∧
      periodicSwap g r_src a .lo = s ∧
      x < subLo g r_src a + g.rc) ∨
    (neighborRank g r_src a .hi = some r_next ∧
      periodicSwap g r_src a .hi = s ∧
      x ≥ subHi g r_src a - g.rc) := by
  intro r_next
  have hlen : 0 < g.subLenAxis a := g.subLenAxis_pos a
  have hrc_le : g.rc ≤ g.subLenAxis a := g.rc_le_subLen a
  have hrc_nn : 0 ≤ g.rc := g.hrc_nonneg
  have hr1 : r_src.coord a < g.procs a := r_src.coord_lt a
  have hr2 : r_dst.coord a < g.procs a := r_dst.coord_lt a
  have hpos : 0 < g.procs a := g.procs_pos a
  obtain ⟨hlo_in, hhi_in⟩ := hin
  obtain ⟨hlo_cut, hhi_cut⟩ := (withinCutoffAxis_iff g r_dst a (x + s * g.boxLen a)).mp hcut
  -- Unfold subdomain bounds and boxLen
  simp only [subLo, subHi, Grid.boxLen] at hlo_in hhi_in hlo_cut hhi_cut
  -- Virtual (unwrapped) rank coordinate k = r_src.coord a + s * P
  let L := g.subLenAxis a
  let P : Int := (g.procs a : Int)
  let r1 : Int := (r_src.coord a : Int)
  let r2 : Int := (r_dst.coord a : Int)
  let k : Int := r1 + s * P
  have hk_mul : s * (P * L) = (s * P) * L := (Int.mul_assoc s P L).symm
  -- Lower bound on k: r2 - 1 ≤ k
  have hk_lo : r2 - 1 ≤ k := by
    have h1 : (r2 - 1) * L < (k + 1) * L := by
      have hmul1 : (r2 - 1) * L = r2 * L - L := by
        rw [Int.sub_mul, Int.one_mul]
      have hmul2 : (k + 1) * L = (r1 + 1) * L + s * (P * L) := by
        dsimp only [k]
        rw [Int.add_mul, Int.add_mul, Int.one_mul, Int.add_mul, hk_mul]
        omega
      dsimp only [L, P, r1, r2] at hmul1 hmul2 ⊢
      omega
    have hlt := int_mul_lt_cancel_right hlen h1
    omega
  -- Upper bound on k: k ≤ r2 + 1
  have hk_hi : k ≤ r2 + 1 := by
    have h1 : k * L < (r2 + 2) * L := by
      have hmul1 : k * L = r1 * L + s * (P * L) := by
        dsimp only [k]; rw [Int.add_mul, hk_mul]
      have hmul2 : (r2 + 2) * L = (r2 + 1) * L + L := by
        have h2 : (r2 + 2 : Int) = (r2 + 1) + 1 := by omega
        rw [h2, Int.add_mul, Int.one_mul]
      dsimp only [L, P, r1, r2] at hmul1 hmul2 ⊢
      omega
    have hlt := int_mul_lt_cancel_right hlen h1
    omega
  -- Shift bounds from validShiftAxis
  have hs_cases : (s = 0) ∨ (s = 1 ∧ g.periodic a = true) ∨ (s = -1 ∧ g.periodic a = true) := by
    simp only [Grid.validShiftAxis] at hs
    cases hper : g.periodic a
    · rw [hper] at hs; simp at hs; exact Or.inl hs
    · rw [hper] at hs; simp at hs
      rcases hs with rfl | rfl | rfl
      · exact Or.inr (Or.inr ⟨rfl, rfl⟩)
      · exact Or.inl rfl
      · exact Or.inr (Or.inl ⟨rfl, rfl⟩)
  -- Three cases: k = r2, k = r2 + 1, k = r2 - 1
  have hk_tri : k = r2 ∨ k = r2 + 1 ∨ k = r2 - 1 := by omega
  rcases hk_tri with hk0 | hk_plus | hk_minus
  · -- Case 1: k = r2 => r_src.coord a = r_dst.coord a ∧ s = 0
    left
    rcases hs_cases with rfl | ⟨rfl, _⟩ | ⟨rfl, _⟩
    · simp only [k, r1, r2, P] at hk0; omega
    · simp only [k, r1, r2, P] at hk0; omega
    · simp only [k, r1, r2, P] at hk0; omega
  · -- Case 2: k = r2 + 1 => Dir.lo swap
    right; left
    have hskin : x < subLo g r_src a + g.rc := by
      simp only [subLo]
      have hmul : (r2 + 1) * L = r1 * L + s * (P * L) := by
        have : (r2 + 1) * L = k * L := by rw [hk_plus]
        rw [this]; dsimp only [k]; rw [Int.add_mul, hk_mul]
      dsimp only [L, P, r1, r2] at hmul
      omega
    rcases hs_cases with rfl | ⟨rfl, hper⟩ | ⟨rfl, _⟩
    · -- Interior -a swap: s = 0, r_src.coord a = r_dst.coord a + 1 ≥ 1
      have hcoord : r_src.coord a = r_dst.coord a + 1 := by
        simp only [k, r1, r2, P] at hk_plus; omega
      have hge1 : 1 ≤ r_src.coord a := by omega
      refine ⟨?_, ?_, hskin⟩
      · simp only [neighborRank, hge1, ↓reduceDIte]
        congr 1; apply Rank.ext_coord; intro b
        by_cases hab : a = b
        · subst hab; simp [r_next, hcoord]
        · simp [r_next, Rank.coord_setCoord_ne _ hab]
      · simp only [periodicSwap]
        have hne0 : r_src.coord a ≠ 0 := by omega
        simp [hne0]
    · -- Periodic -a wraparound: s = 1, r_src.coord a = 0, r_dst.coord a = P - 1
      have hsrc0 : r_src.coord a = 0 := by
        simp only [k, r1, r2, P] at hk_plus; omega
      have hdstP : r_dst.coord a = g.procs a - 1 := by
        simp only [k, r1, r2, P] at hk_plus; omega
      have hnot1 : ¬ (1 ≤ r_src.coord a) := by omega
      refine ⟨?_, ?_, hskin⟩
      · simp only [neighborRank, hnot1, ↓reduceDIte, hper, ↓reduceIte]
        congr 1; apply Rank.ext_coord; intro b
        by_cases hab : a = b
        · subst hab; simp [r_next, hdstP]
        · simp [r_next, Rank.coord_setCoord_ne _ hab]
      · simp [periodicSwap, hsrc0, hper]
    · -- s = -1 impossible for k = r2 + 1
      simp only [k, r1, r2, P] at hk_plus; omega
  · -- Case 3: k = r2 - 1 => Dir.hi swap
    right; right
    have hskin : x ≥ subHi g r_src a - g.rc := by
      simp only [subHi]
      have hmul : r2 * L = (r1 + 1) * L + s * (P * L) := by
        have : r2 * L = (k + 1) * L := by
          have : r2 = k + 1 := by omega
          rw [this]
        rw [this]; dsimp only [k]
        rw [Int.add_mul, Int.add_mul, Int.one_mul, Int.add_mul, hk_mul]; omega
      dsimp only [L, P, r1, r2] at hmul
      omega
    rcases hs_cases with rfl | ⟨rfl, _⟩ | ⟨rfl, hper⟩
    · -- Interior +a swap: s = 0, r_src.coord a + 1 = r_dst.coord a < P
      have hcoord : r_src.coord a + 1 = r_dst.coord a := by
        simp only [k, r1, r2, P] at hk_minus; omega
      have hltP : r_src.coord a + 1 < g.procs a := by omega
      refine ⟨?_, ?_, hskin⟩
      · simp only [neighborRank, hltP, ↓reduceDIte]
        congr 1; apply Rank.ext_coord; intro b
        by_cases hab : a = b
        · subst hab; simp [r_next, hcoord]
        · simp [r_next, Rank.coord_setCoord_ne _ hab]
      · simp only [periodicSwap]
        have hneP : r_src.coord a + 1 ≠ g.procs a := by omega
        simp [hneP]
    · -- s = 1 impossible for k = r2 - 1
      simp only [k, r1, r2, P] at hk_minus; omega
    · -- Periodic +a wraparound: s = -1, r_src.coord a + 1 = P, r_dst.coord a = 0
      have hsrcP : r_src.coord a + 1 = g.procs a := by
        simp only [k, r1, r2, P] at hk_minus; omega
      have hdst0 : r_dst.coord a = 0 := by
        simp only [k, r1, r2, P] at hk_minus; omega
      have hnotlt : ¬ (r_src.coord a + 1 < g.procs a) := by omega
      refine ⟨?_, ?_, hskin⟩
      · simp only [neighborRank, hnotlt, ↓reduceDIte, hper, ↓reduceIte]
        congr 1; apply Rank.ext_coord; intro b
        by_cases hab : a = b
        · subst hab; simp [r_next, hdst0]
        · simp [r_next, Rank.coord_setCoord_ne _ hab]
      · simp [periodicSwap, hsrcP, hper]

/-- Generic single-axis step for the X -> Y -> Z completeness induction:
    tracks both the delivered entry AND whether a swap fired on this axis. -/
private theorem runAxis_step (g : Grid) (a : Axis) (st : BorderState g)
    (r_cur r_dst : Rank g) (idx_cur : Nat) (e : AtomEntry g) (s_a : Int)
    (he : (st.atoms r_cur)[idx_cur]? = some e)
    (hin : inSubdomainAxis g r_cur a (e.pos.get a))
    (hs : g.validShiftAxis a s_a)
    (hcut : withinCutoffAxis g r_dst a (e.pos.get a + s_a * g.boxLen a)) :
    let r_next := r_cur.setCoord a (r_dst.coord a) (r_dst.coord_lt a)
    ∃ idx_next : Nat,
      ((runAxis g a st).atoms r_next)[idx_next]? =
        some { pos := g.shiftPos e.pos (Vec3.axisVec a s_a)
               srcRank := e.srcRank
               srcIdx := e.srcIdx
               shift := e.shift + Vec3.axisVec a s_a } ∧
      (r_cur.coord a = r_dst.coord a ∧ s_a = 0 → idx_next = idx_cur) ∧
      (r_cur.coord a ≠ r_dst.coord a ∨ s_a ≠ 0 → (st.atoms r_next).length ≤ idx_next) := by
  intro r_next
  have htri := axis_step_trichotomy g a r_cur r_dst s_a (e.pos.get a) hin hs hcut
  rcases htri with ⟨hceq, hs0⟩ | ⟨hnb, hper, hskin⟩ | ⟨hnb, hper, hskin⟩
  · -- No hop along axis a
    have hr_eq : r_next = r_cur := by
      apply Rank.ext_coord; intro b
      by_cases hab : a = b
      · subst hab; simp [r_next, hceq]
      · simp [r_next, Rank.coord_setCoord_ne _ hab]
    have hvec0 : Vec3.axisVec a s_a = Vec3.zero := by
      subst hs0; cases a <;> rfl
    refine ⟨idx_cur, ?_, fun _ => rfl, fun h => by omega⟩
    rw [hr_eq, hvec0, Grid.shiftPos_zero, Vec3.add_zero]
    exact runAxis_preserves g a st r_cur idx_cur e he
  · -- Dir.lo swap along axis a
    have hskin_b : inSkin g r_cur a .lo e.pos = true := by
      simp [inSkin, hskin]
    obtain ⟨idx_next, hge, hget⟩ := runAxis_delivers_lo g a st r_cur r_next idx_cur e hnb he hskin_b
    rw [hper] at hget
    -- Note: if r_cur.coord a = r_dst.coord a ∧ s_a = 0, then r_cur = r_next and s_a = 0,
    -- which is impossible for Dir.lo unless P = 1 and s_a = 1 (contradicting s_a = 0).
    have hnot_stay : ¬ (r_cur.coord a = r_dst.coord a ∧ s_a = 0) := by
      rintro ⟨hceq, rfl⟩
      simp only [neighborRank] at hnb
      split at hnb
      · injection hnb with hnb
        have := congrArg (fun r => r.coord a) hnb
        simp at this; omega
      · split at hnb
        · simp [periodicSwap] at hper
          have h0 : r_cur.coord a = 0 := by omega
          simp [h0, ‹g.periodic a = true›] at hper
        · contradiction
    exact ⟨idx_next, hget, fun h => absurd h hnot_stay, fun _ => hge⟩
  · -- Dir.hi swap along axis a
    have hskin_b : inSkin g r_cur a .hi e.pos = true := by
      simp [inSkin, hskin]
    obtain ⟨idx_next, hge, hget⟩ := runAxis_delivers_hi g a st r_cur r_next idx_cur e hnb he hskin_b
    rw [hper] at hget
    have hnot_stay : ¬ (r_cur.coord a = r_dst.coord a ∧ s_a = 0) := by
      rintro ⟨hceq, rfl⟩
      simp only [neighborRank] at hnb
      split at hnb
      · injection hnb with hnb
        have := congrArg (fun r => r.coord a) hnb
        simp at this; omega
      · split at hnb
        · simp [periodicSwap] at hper
          have hP : r_cur.coord a + 1 = g.procs a := by
            have := r_cur.coord_lt a; omega
          simp [hP, ‹g.periodic a = true›] at hper
        · contradiction
    exact ⟨idx_next, hget, fun h => absurd h hnot_stay, fun _ => hge⟩

/-- **Theorem 1 (26-Neighbor 3D Halo Completeness)**:
    For any owned particle `p` at index `i` on rank `r_src` (inside `r_src`'s subdomain)
    and any destination rank `r_dst` and valid periodic shift `s ∈ {-1, 0, +1}^3`
    (respecting per-axis periodicity) such that `p + s * L` lies within `r_c` of
    `r_dst`'s subdomain along all three axes (`|dx| ≤ r_c`, `|dy| ≤ r_c`, `|dz| ≤ r_c`),
    and `(r_src, 0) ≠ (r_dst, s)` (at least one axis crossed — covering all 6 faces,
    12 edges, and 8 3D corners, both interior and periodic wraparound):
    the sequential `X → Y → Z` 6-face border pass delivers a ghost copy of `p` to
    `r_dst` in the ghost region (`idx ≥ nlocal r_dst`) with exact periodic shift `s`
    and exact shifted position `g.shiftPos p s`. -/
theorem halo_completeness_26_neighbor
    (g : Grid) (owned : Rank g → List Vec3)
    (r_src r_dst : Rank g) (i : Nat) (p s : Vec3)
    (hown : (owned r_src)[i]? = some p)
    (hin : inSubdomain g r_src p)
    (hs : g.validShift s)
    (hcut : withinCutoff g r_dst (g.shiftPos p s))
    (hne : r_src ≠ r_dst ∨ s ≠ Vec3.zero) :
    let st := runBorders g owned
    ∃ idx : Nat,
      (owned r_dst).length ≤ idx ∧
      (st.atoms r_dst)[idx]? =
        some { pos := g.shiftPos p s
               srcRank := r_src
               srcIdx := i
               shift := s } := by
  -- Decompose the 3 sequential axis passes
  let st0 := initState g owned
  let stX := runAxis g .x st0
  let stY := runAxis g .y stX
  let stZ := runAxis g .z stY
  let r1 := r_src.setCoord .x (r_dst.coord .x) (r_dst.coord_lt .x)
  let r2 := r1.setCoord .y (r_dst.coord .y) (r_dst.coord_lt .y)
  let r3 := r2.setCoord .z (r_dst.coord .z) (r_dst.coord_lt .z)
  have hr3_eq : r3 = r_dst := by
    apply Rank.ext_coord; intro b
    cases b <;> rfl
  -- Initial owned entry
  let e0 : AtomEntry g := { pos := p, srcRank := r_src, srcIdx := i, shift := Vec3.zero }
  have he0 : (st0.atoms r_src)[i]? = some e0 := initState_atoms_getElem? g owned r_src i p hown
  -- Step 1: X-axis pass (owned -> X-ghosts on r1)
  have hcutX : withinCutoffAxis g r_dst .x (e0.pos.get .x + s.x * g.boxLen .x) := by
    have h := hcut .x
    simp only [Grid.shiftPos_get] at h
    exact h
  obtain ⟨idx1, he1, hstayX, hcrossX⟩ :=
    runAxis_step g .x st0 r_src r_dst i e0 s.x he0 (hin .x) (hs .x) hcutX
  let e1 : AtomEntry g :=
    { pos := g.shiftPos e0.pos (Vec3.axisVec .x s.x)
      srcRank := r_src
      srcIdx := i
      shift := Vec3.zero + Vec3.axisVec .x s.x }
  -- Y coordinate is preserved across X-pass, and r1.coord .y = r_src.coord .y
  have hposY : e1.pos.get .y = p.get .y := by
    simp [e1, e0, Grid.shiftPos, Vec3.axisVec, Vec3.get]
  have hinY : inSubdomainAxis g r1 .y (e1.pos.get .y) := by
    have hsubY : subLo g r1 .y = subLo g r_src .y ∧ subHi g r1 .y = subHi g r_src .y := by
      simp [subLo, subHi, r1, Rank.coord_setCoord_ne]
    simp only [inSubdomainAxis, hposY, hsubY.1, hsubY.2]
    exact hin .y
  have hcutY : withinCutoffAxis g r_dst .y (e1.pos.get .y + s.y * g.boxLen .y) := by
    rw [hposY]
    have h := hcut .y
    simp only [Grid.shiftPos_get] at h
    exact h
  -- Step 2: Y-axis pass (owned + X-ghosts -> Y-ghosts on r2)
  obtain ⟨idx2, he2, hstayY, hcrossY⟩ :=
    runAxis_step g .y stX r1 r_dst idx1 e1 s.y he1 hinY (hs .y) hcutY
  let e2 : AtomEntry g :=
    { pos := g.shiftPos e1.pos (Vec3.axisVec .y s.y)
      srcRank := r_src
      srcIdx := i
      shift := e1.shift + Vec3.axisVec .y s.y }
  -- Z coordinate is preserved across X- and Y-passes, and r2.coord .z = r_src.coord .z
  have hposZ : e2.pos.get .z = p.get .z := by
    simp [e2, e1, e0, Grid.shiftPos, Vec3.axisVec, Vec3.get]
  have hinZ : inSubdomainAxis g r2 .z (e2.pos.get .z) := by
    have hsubZ : subLo g r2 .z = subLo g r_src .z ∧ subHi g r2 .z = subHi g r_src .z := by
      simp [subLo, subHi, r2, r1, Rank.coord_setCoord_ne]
    simp only [inSubdomainAxis, hposZ, hsubZ.1, hsubZ.2]
    exact hin .z
  have hcutZ : withinCutoffAxis g r_dst .z (e2.pos.get .z + s.z * g.boxLen .z) := by
    rw [hposZ]
    have h := hcut .z
    simp only [Grid.shiftPos_get] at h
    exact h
  -- Step 3: Z-axis pass (owned + X-ghosts + Y-ghosts -> Z-ghosts on r3 = r_dst)
  obtain ⟨idx3, he3, hstayZ, hcrossZ⟩ :=
    runAxis_step g .z stY r2 r_dst idx2 e2 s.z he2 hinZ (hs .z) hcutZ
  -- Accumulated shift equals s and accumulated position equals g.shiftPos p s
  have hshift_eq : e2.shift + Vec3.axisVec .z s.z = s := by
    apply Vec3.ext <;> simp [e2, e1, Vec3.axisVec, Vec3.zero]
  have hpos_eq : g.shiftPos e2.pos (Vec3.axisVec .z s.z) = g.shiftPos p s := by
    simp only [e2, e1, e0, Grid.shiftPos_add]
    congr 1
    apply Vec3.ext <;> simp [Vec3.axisVec]
  -- At least one axis was crossed, so idx3 ≥ (owned r_dst).length
  have hghost_idx : (owned r_dst).length ≤ idx3 := by
    have hlen0_r3 : (owned r_dst).length = (st0.atoms r3).length := by
      rw [hr3_eq, initState_atoms_length]
    have hlen0_le_X : (st0.atoms r3).length ≤ (stX.atoms r3).length :=
      runAxis_atoms_length_le g .x st0 r3
    have hlenX_le_Y : (stX.atoms r3).length ≤ (stY.atoms r3).length :=
      runAxis_atoms_length_le g .y stX r3
    by_cases hcz : r2.coord .z ≠ r_dst.coord .z ∨ s.z ≠ 0
    · exact Nat.le_trans (by rw [hlen0_r3]; exact Nat.le_trans hlen0_le_X hlenX_le_Y) (hcrossZ hcz)
    · have hsz : r2.coord .z = r_dst.coord .z ∧ s.z = 0 := by
        constructor
        · by_cases h : r2.coord .z = r_dst.coord .z
          · exact h
          · exact absurd (Or.inl h) hcz
        · by_cases h : s.z = 0
          · exact h
          · exact absurd (Or.inr h) hcz
      have hidx3_eq : idx3 = idx2 := hstayZ hsz
      have hr2_eq_r3 : r2 = r3 := by
        apply Rank.ext_coord; intro b
        cases b
        · rfl
        · rfl
        · exact hsz.1
      rw [hidx3_eq, hlen0_r3, ← hr2_eq_r3]
      by_cases hcy : r1.coord .y ≠ r_dst.coord .y ∨ s.y ≠ 0
      · exact Nat.le_trans (runAxis_atoms_length_le g .x st0 r2) (hcrossY hcy)
      · have hsy : r1.coord .y = r_dst.coord .y ∧ s.y = 0 := by
          constructor
          · by_cases h : r1.coord .y = r_dst.coord .y
            · exact h
            · exact absurd (Or.inl h) hcy
          · by_cases h : s.y = 0
            · exact h
            · exact absurd (Or.inr h) hcy
        have hidx2_eq : idx2 = idx1 := hstayY hsy
        have hr1_eq_r2 : r1 = r2 := by
          apply Rank.ext_coord; intro b
          cases b
          · rfl
          · exact hsy.1
          · rfl
        rw [hidx2_eq, ← hr1_eq_r2]
        have hcx : r_src.coord .x ≠ r_dst.coord .x ∨ s.x ≠ 0 := by
          by_cases h1 : r_src.coord .x = r_dst.coord .x
          · by_cases h2 : s.x = 0
            · exfalso
              have hreq : r_src = r_dst := by
                apply Rank.ext_coord; intro b
                cases b
                · exact h1
                · exact hsy.1
                · exact hsz.1
              have hseq : s = Vec3.zero := by
                apply Vec3.ext
                · exact h2
                · exact hsy.2
                · exact hsz.2
              rcases hne with h | h
              · exact h hreq
              · exact h hseq
            · exact Or.inr h2
          · exact Or.inl h1
        exact hcrossX hcx
  refine ⟨idx3, hghost_idx, ?_⟩
  change (stZ.atoms r_dst)[idx3]? = _
  rw [← hr3_eq, he3, hpos_eq, hshift_eq]

/-- Number of axes crossed between `(r_src, 0)` and `(r_dst, s)`:
    - `1` = 6 face neighbors
    - `2` = 12 edge neighbors
    - `3` = 8 3D corner neighbors. -/
def axesCrossed {g : Grid} (r_src r_dst : Rank g) (s : Vec3) : Nat :=
  (if r_src.coord .x ≠ r_dst.coord .x ∨ s.x ≠ 0 then 1 else 0) +
  (if r_src.coord .y ≠ r_dst.coord .y ∨ s.y ≠ 0 then 1 else 0) +
  (if r_src.coord .z ≠ r_dst.coord .z ∨ s.z ≠ 0 then 1 else 0)

theorem axesCrossed_pos_imp_ne {g : Grid} {r_src r_dst : Rank g} {s : Vec3}
    (h : 0 < axesCrossed r_src r_dst s) : r_src ≠ r_dst ∨ s ≠ Vec3.zero := by
  by_cases hr : r_src = r_dst
  · by_cases hs : s = Vec3.zero
    · exfalso; subst hr; subst hs; simp [axesCrossed, Vec3.zero] at h
    · exact Or.inr hs
  · exact Or.inl hr

/-- **Corollary 1a (6 Face Neighbors — 1 axis crossed)**:
    Any particle within `r_c` of a face-adjacent rank (1 axis crossed, interior or periodic)
    is delivered as a ghost with exact periodic shift `s`. -/
theorem halo_completeness_face
    (g : Grid) (owned : Rank g → List Vec3)
    (r_src r_dst : Rank g) (i : Nat) (p s : Vec3)
    (hown : (owned r_src)[i]? = some p)
    (hin : inSubdomain g r_src p)
    (hs : g.validShift s)
    (hcut : withinCutoff g r_dst (g.shiftPos p s))
    (hface : axesCrossed r_src r_dst s = 1) :
    let st := runBorders g owned
    ∃ idx : Nat,
      (owned r_dst).length ≤ idx ∧
      (st.atoms r_dst)[idx]? =
        some { pos := g.shiftPos p s, srcRank := r_src, srcIdx := i, shift := s } :=
  halo_completeness_26_neighbor g owned r_src r_dst i p s hown hin hs hcut
    (axesCrossed_pos_imp_ne (by omega))

/-- **Corollary 1b (12 Edge Neighbors — 2 axes crossed)**:
    Any particle within `r_c` of an edge-adjacent rank (2 axes crossed, forwarded across
    X→Y, X→Z, or Y→Z, interior or periodic) is delivered as a ghost with exact periodic shift `s`. -/
theorem halo_completeness_edge
    (g : Grid) (owned : Rank g → List Vec3)
    (r_src r_dst : Rank g) (i : Nat) (p s : Vec3)
    (hown : (owned r_src)[i]? = some p)
    (hin : inSubdomain g r_src p)
    (hs : g.validShift s)
    (hcut : withinCutoff g r_dst (g.shiftPos p s))
    (hedge : axesCrossed r_src r_dst s = 2) :
    let st := runBorders g owned
    ∃ idx : Nat,
      (owned r_dst).length ≤ idx ∧
      (st.atoms r_dst)[idx]? =
        some { pos := g.shiftPos p s, srcRank := r_src, srcIdx := i, shift := s } :=
  halo_completeness_26_neighbor g owned r_src r_dst i p s hown hin hs hcut
    (axesCrossed_pos_imp_ne (by omega))

/-- **Corollary 1c (8 3D Corner Neighbors — all 3 axes crossed)**:
    Any particle within `r_c` of a 3D corner rank (all 3 axes crossed, forwarded through
    the full X → Y → Z multi-hop chain, interior or periodic) is delivered as a ghost
    with exact accumulated periodic shift `s`. -/
theorem halo_completeness_corner
    (g : Grid) (owned : Rank g → List Vec3)
    (r_src r_dst : Rank g) (i : Nat) (p s : Vec3)
    (hown : (owned r_src)[i]? = some p)
    (hin : inSubdomain g r_src p)
    (hs : g.validShift s)
    (hcut : withinCutoff g r_dst (g.shiftPos p s))
    (hcorner : axesCrossed r_src r_dst s = 3) :
    let st := runBorders g owned
    ∃ idx : Nat,
      (owned r_dst).length ≤ idx ∧
      (st.atoms r_dst)[idx]? =
        some { pos := g.shiftPos p s, srcRank := r_src, srcIdx := i, shift := s } :=
  halo_completeness_26_neighbor g owned r_src r_dst i p s hown hin hs hcut
    (axesCrossed_pos_imp_ne (by omega))

-- ============================================================================
-- 7. Soundness (Origin Provenance & Exact Accumulated Periodic Shift)
-- ============================================================================

/-- Stage-indexed soundness predicate: every atom on every rank originates from a real
    owned atom `(e.srcRank, e.srcIdx)` with exact shifted position `g.shiftPos p e.shift`,
    valid shift along already-processed axes, and zero shift along remaining axes. -/
def SoundUpTo (g : Grid) (owned : Rank g → List Vec3)
    (doneAxis : Axis → Bool) (st : BorderState g) : Prop :=
  ∀ (r : Rank g) (idx : Nat) (e : AtomEntry g),
    (st.atoms r)[idx]? = some e →
    ∃ p : Vec3,
      (owned e.srcRank)[e.srcIdx]? = some p ∧
      e.pos = g.shiftPos p e.shift ∧
      (∀ a : Axis, if doneAxis a then g.validShiftAxis a (e.shift.get a) else e.shift.get a = 0)

private theorem initState_sound (g : Grid) (owned : Rank g → List Vec3) :
    SoundUpTo g owned (fun _ => false) (initState g owned) := by
  intro r idx e he
  simp only [initState, List.getElem?_map, List.getElem?_zipIdx] at he
  cases hown : (owned r)[idx]? with
  | none => rw [hown] at he; cases he
  | some p =>
    rw [hown] at he
    simp only [Option.map_some, Option.some.injEq, Nat.zero_add] at he
    subst he
    refine ⟨p, hown, by simp, ?_⟩
    intro a; simp

private theorem recvGhosts_elem_origin (g : Grid) (st : BorderState g)
    (r : Rank g) (a : Axis) (d : Dir) (scanEnd : Rank g → Nat) (e : AtomEntry g)
    (hmem : e ∈ recvGhosts g st r a d scanEnd) :
    ∃ (sender : Rank g) (i : Nat) (e0 : AtomEntry g),
      fromRank g r a d = some sender ∧
      i < scanEnd sender ∧
      (st.atoms sender)[i]? = some e0 ∧
      e = { pos := g.shiftPos e0.pos (Vec3.axisVec a (periodicSwap g sender a d))
            srcRank := e0.srcRank
            srcIdx := e0.srcIdx
            shift := e0.shift + Vec3.axisVec a (periodicSwap g sender a d) } := by
  simp only [recvGhosts] at hmem
  cases hfr : fromRank g r a d with
  | none => rw [hfr] at hmem; cases hmem
  | some sender =>
    rw [hfr] at hmem
    simp only [List.mem_filterMap] at hmem
    obtain ⟨i, hi_pack, hmap⟩ := hmem
    simp only [packIndices, List.mem_filter, List.mem_range] at hi_pack
    cases he0 : (st.atoms sender)[i]? with
    | none => rw [he0] at hmap; cases hmap
    | some e0 =>
      rw [he0] at hmap
      simp only [Option.map_some, Option.some.injEq] at hmap
      exact ⟨sender, i, e0, rfl, hi_pack.1, he0, hmap.symm⟩

private theorem runAxis_sound (g : Grid) (owned : Rank g → List Vec3)
    (a : Axis) (doneAxis : Axis → Bool) (st : BorderState g)
    (hnot : doneAxis a = false)
    (hsound : SoundUpTo g owned doneAxis st) :
    SoundUpTo g owned (fun b => if b == a then true else doneAxis b) (runAxis g a st) := by
  intro r idx e he
  let dimScanEnd := fun r' => (st.atoms r').length
  let stLo := runSwap g a .lo dimScanEnd st
  have hmem : e ∈ (runAxis g a st).atoms r := List.mem_of_getElem? he
  simp only [runAxis, runSwap, List.mem_append] at hmem
  rcases hmem with (hprev | hlo) | hhi
  · -- Came from st.atoms r
    obtain ⟨j, hj⟩ := mem_iff_exists_getElem?.mp hprev
    obtain ⟨p, hown, hpos, hsh⟩ := hsound r j e hj
    refine ⟨p, hown, hpos, ?_⟩
    intro b
    have hsb := hsh b
    by_cases hba : b = a
    · subst hba
      simp only [beq_self_eq_true, ↓reduceIte, hnot] at hsb ⊢
      rw [hsb]
      simp only [Grid.validShiftAxis]
      split <;> simp
    · have hbeq : (b == a) = false := beq_false_of_ne hba
      simp only [hbeq]
      exact hsb
  · -- Came from Dir.lo swap
    obtain ⟨sender, i, e0, _, _, he0, rfl⟩ := recvGhosts_elem_origin g st r a .lo dimScanEnd e hlo
    obtain ⟨p, hown, hpos, hsh⟩ := hsound sender i e0 he0
    refine ⟨p, hown, ?_, ?_⟩
    · rw [hpos, Grid.shiftPos_add]
    · intro b
      have hsb := hsh b
      by_cases hba : b = a
      · subst hba
        simp only [beq_self_eq_true, ↓reduceIte, hnot] at hsb ⊢
        simp only [Bool.false_eq_true, ↓reduceIte] at hsb
        simp only [Vec3.get_add, Vec3.get_axisVec_self, hsb, Int.zero_add]
        exact periodicSwap_valid g sender b .lo
      · have hbeq : (b == a) = false := beq_false_of_ne hba
        simp only [hbeq, Vec3.get_add, Vec3.get_axisVec_ne (Ne.symm hba), Int.add_zero]
        exact hsb
  · -- Came from Dir.hi swap (scans only 0..dimScanEnd = st.atoms sender!)
    obtain ⟨sender, i, e0, _, hi_lt, he0_lo, rfl⟩ :=
      recvGhosts_elem_origin g stLo r a .hi dimScanEnd e hhi
    have he0 : (st.atoms sender)[i]? = some e0 := by
      simp only [stLo, runSwap] at he0_lo
      rw [List.getElem?_append_left hi_lt] at he0_lo
      exact he0_lo
    obtain ⟨p, hown, hpos, hsh⟩ := hsound sender i e0 he0
    refine ⟨p, hown, ?_, ?_⟩
    · rw [hpos, Grid.shiftPos_add]
    · intro b
      have hsb := hsh b
      by_cases hba : b = a
      · subst hba
        simp only [beq_self_eq_true, ↓reduceIte, hnot] at hsb ⊢
        simp only [Bool.false_eq_true, ↓reduceIte] at hsb
        simp only [Vec3.get_add, Vec3.get_axisVec_self, hsb, Int.zero_add]
        exact periodicSwap_valid g sender b .hi
      · have hbeq : (b == a) = false := beq_false_of_ne hba
        simp only [hbeq, Vec3.get_add, Vec3.get_axisVec_ne (Ne.symm hba), Int.add_zero]
        exact hsb

/-- **Theorem 2 (Soundness)**:
    Every atom (owned or ghost) on every rank `r` after `runBorders` originates from a
    real owned atom `(e.srcRank, e.srcIdx)` with a valid accumulated periodic shift
    `e.shift ∈ {-1, 0, +1}^3` (zero on non-periodic axes) and exact shifted position
    `e.pos = g.shiftPos p e.shift`. -/
theorem borders_soundness (g : Grid) (owned : Rank g → List Vec3)
    (r : Rank g) (idx : Nat) (e : AtomEntry g)
    (he : ((runBorders g owned).atoms r)[idx]? = some e) :
    ∃ p : Vec3,
      (owned e.srcRank)[e.srcIdx]? = some p ∧
      g.validShift e.shift ∧
      e.pos = g.shiftPos p e.shift := by
  have hs0 := initState_sound g owned
  have hsX := runAxis_sound g owned .x _ _ rfl hs0
  have hsY := runAxis_sound g owned .y _ _ rfl hsX
  have hsZ := runAxis_sound g owned .z _ _ rfl hsY
  obtain ⟨p, hown, hpos, hsh⟩ := hsZ r idx e he
  refine ⟨p, hown, ?_, hpos⟩
  intro a
  have := hsh a
  cases a <;> simpa using this

/-- **Corollary 2a (Owned Prefix Preservation)**:
    `runBorders` never modifies any owned atom in `0 .. (owned r).length - 1`. -/
theorem borders_preserves_owned (g : Grid) (owned : Rank g → List Vec3)
    (r : Rank g) (i : Nat) (p : Vec3)
    (hown : (owned r)[i]? = some p) :
    ((runBorders g owned).atoms r)[i]? =
      some { pos := p, srcRank := r, srcIdx := i, shift := Vec3.zero } := by
  have h0 := initState_atoms_getElem? g owned r i p hown
  have hX := runAxis_preserves g .x _ r i _ h0
  have hY := runAxis_preserves g .y _ r i _ hX
  exact runAxis_preserves g .z _ r i _ hY

-- ============================================================================
-- 8. Swap-List Fidelity and `forward_comm` Position-Update Equivalence
-- ============================================================================

/-- Overwrite the contiguous slice `[start, start + ys.length)` of `xs` with `ys`. -/
def replaceSlice {α : Type} (xs : List α) (start : Nat) (ys : List α) : List α :=
  xs.take start ++ ys ++ xs.drop (start + ys.length)

private theorem replaceSlice_length {α : Type} (xs ys : List α) (start : Nat)
    (h : start + ys.length ≤ xs.length) :
    (replaceSlice xs start ys).length = xs.length := by
  simp only [replaceSlice, List.length_append, List.length_take, List.length_drop]
  omega

private theorem replaceSlice_getElem?_lt {α : Type} (xs ys : List α) (start i : Nat)
    (h : start + ys.length ≤ xs.length) (hi : i < start) :
    (replaceSlice xs start ys)[i]? = xs[i]? := by
  have htake : (xs.take start).length = start := by
    rw [List.length_take]; omega
  simp only [replaceSlice]
  rw [List.getElem?_append_left (by simp [htake]; omega)]
  rw [List.getElem?_append_left (by omega)]
  rw [List.getElem?_take_of_lt hi]

private theorem replaceSlice_getElem?_mid {α : Type} (xs ys : List α) (start i : Nat)
    (h : start + ys.length ≤ xs.length) (hlo : start ≤ i) (hhi : i < start + ys.length) :
    (replaceSlice xs start ys)[i]? = ys[i - start]? := by
  have htake : (xs.take start).length = start := by
    rw [List.length_take]; omega
  simp only [replaceSlice]
  rw [List.getElem?_append_left (by simp [htake]; omega)]
  rw [List.getElem?_append_right (by omega)]
  simp [htake]

private theorem filterMap_length_and_getElem? {α β : Type} (xs : List α) (f : α → Option β)
    (h : ∀ x ∈ xs, (f x).isSome = true) :
    (xs.filterMap f).length = xs.length ∧
    ∀ (j : Nat) (x : α), xs[j]? = some x → (xs.filterMap f)[j]? = f x := by
  induction xs with
  | nil =>
    refine ⟨rfl, fun j x hj => by cases hj⟩
  | cons a t ih =>
    have ha : (f a).isSome = true := h a (List.Mem.head _)
    cases hfa : f a with
    | none => rw [hfa] at ha; cases ha
    | some b =>
      have ht : ∀ x ∈ t, (f x).isSome = true := fun x hx => h x (List.Mem.tail _ hx)
      obtain ⟨hlen, hget⟩ := ih ht
      refine ⟨?_, ?_⟩
      · simp [hfa, hlen]
      · intro j x hj
        cases j with
        | zero =>
          simp only [List.getElem?_cons_zero, Option.some.injEq] at hj
          subst hj
          simp [hfa]
        | succ j' =>
          simp only [List.getElem?_cons_succ] at hj
          simp only [List.filterMap_cons, hfa, List.getElem?_cons_succ]
          exact hget j' x hj

private theorem packIndices_lt_scanEnd (g : Grid) (st : BorderState g) (r : Rank g)
    (a : Axis) (d : Dir) (scanEnd : Nat) :
    ∀ i ∈ packIndices g st r a d scanEnd, i < scanEnd := by
  intro i hi
  simp only [packIndices, List.mem_filter, List.mem_range] at hi
  exact hi.1

/-- Exact correspondence between a swap's received ghosts and the sender's `sendIndices`. -/
theorem recvGhosts_spec (g : Grid) (st : BorderState g) (r sender : Rank g)
    (a : Axis) (d : Dir) (scanEnd : Rank g → Nat)
    (hscan : scanEnd sender ≤ (st.atoms sender).length)
    (hfrom : fromRank g r a d = some sender) :
    let indices := packIndices g st sender a d (scanEnd sender)
    let ghosts := recvGhosts g st r a d scanEnd
    let s := Vec3.axisVec a (periodicSwap g sender a d)
    ghosts.length = indices.length ∧
    ∀ (j : Nat) (ownerSlot : Nat), indices[j]? = some ownerSlot →
      ∃ e0 : AtomEntry g,
        ownerSlot < scanEnd sender ∧
        (st.atoms sender)[ownerSlot]? = some e0 ∧
        ghosts[j]? = some ({ pos := g.shiftPos e0.pos s
                             srcRank := e0.srcRank
                             srcIdx := e0.srcIdx
                             shift := e0.shift + s } : AtomEntry g) := by
  intro indices ghosts s
  let f : Nat → Option (AtomEntry g) := fun i =>
    ((st.atoms sender)[i]?).map fun e =>
      { pos := g.shiftPos e.pos s
        srcRank := e.srcRank
        srcIdx := e.srcIdx
        shift := e.shift + s }
  have hsome : ∀ i ∈ indices, (f i).isSome = true := by
    intro i hi
    have hlt : i < (st.atoms sender).length :=
      Nat.lt_of_lt_of_le (packIndices_lt_scanEnd g st sender a d (scanEnd sender) i hi) hscan
    have hget : ((st.atoms sender)[i]?).isSome = true := by
      simp [List.getElem?_eq_getElem hlt]
    cases h : (st.atoms sender)[i]? with
    | none => rw [h] at hget; cases hget
    | some e0 => simp [f, h]
  obtain ⟨hlen, hget⟩ := filterMap_length_and_getElem? indices f hsome
  have hghosts_eq : ghosts = indices.filterMap f := by
    simp [ghosts, recvGhosts, hfrom, indices, f, s]
  rw [hghosts_eq]
  refine ⟨hlen, ?_⟩
  intro j ownerSlot hj
  have hmem : ownerSlot ∈ indices := List.mem_of_getElem? hj
  have hlt_scan : ownerSlot < scanEnd sender :=
    packIndices_lt_scanEnd g st sender a d (scanEnd sender) ownerSlot hmem
  have hlt_atoms : ownerSlot < (st.atoms sender).length := Nat.lt_of_lt_of_le hlt_scan hscan
  have he0_eq : (st.atoms sender)[ownerSlot]? = some ((st.atoms sender)[ownerSlot]'hlt_atoms) :=
    List.getElem?_eq_getElem hlt_atoms
  refine ⟨(st.atoms sender)[ownerSlot]'hlt_atoms, hlt_scan, he0_eq, ?_⟩
  rw [hget j ownerSlot hj]
  simp [f, he0_eq]

/-- Execute one saved swap during `forward_comm` (`pack_forward_into` + `unpack_forward`
    in `comm.rs`). Reads ONLY `SwapData` and the current position arrays `pos`. -/
def applyForwardSwap (g : Grid) (swaps : Rank g → SwapData g)
    (pos : Rank g → List Vec3) : Rank g → List Vec3 :=
  fun r =>
    let sw := swaps r
    match sw.fromProc with
    | none => pos r
    | some sender =>
      let senderSw := swaps sender
      let payload := senderSw.sendIndices.map fun idx =>
        g.shiftPos ((pos sender)[idx]?.getD Vec3.zero) senderSw.periodicShift
      replaceSlice (pos r) sw.recvStart payload

/-- Default empty `SwapData` (never reached for `k < 6` on `runBorders` output). -/
def emptySwap (g : Grid) : SwapData g where
  axis := .x
  dir := .lo
  sendIndices := []
  recvStart := 0
  recvCount := 0
  toProc := none
  fromProc := none
  periodicShift := Vec3.zero

/-- Full 6-swap `forward_comm` pass executing the saved swaps `0..5` in order
    (`-X, +X, -Y, +Y, -Z, +Z`). -/
def runForwardComm (g : Grid) (swaps : Rank g → List (SwapData g))
    (initPos : Rank g → List Vec3) : Rank g → List Vec3 :=
  let s0 := applyForwardSwap g (fun r => (swaps r)[0]?.getD (emptySwap g)) initPos
  let s1 := applyForwardSwap g (fun r => (swaps r)[1]?.getD (emptySwap g)) s0
  let s2 := applyForwardSwap g (fun r => (swaps r)[2]?.getD (emptySwap g)) s1
  let s3 := applyForwardSwap g (fun r => (swaps r)[3]?.getD (emptySwap g)) s2
  let s4 := applyForwardSwap g (fun r => (swaps r)[4]?.getD (emptySwap g)) s3
  applyForwardSwap g (fun r => (swaps r)[5]?.getD (emptySwap g)) s4

/-- Prefix agreement invariant for `forward_comm` at intermediate border stage `st`:
    every position slot `i < (st.atoms r).length` holds the exact updated position
    `g.shiftPos (newOwned e.srcRank)[e.srcIdx] e.shift`. -/
def ForwardInvariant (g : Grid) (newOwned : Rank g → List Vec3)
    (st : BorderState g) (pos : Rank g → List Vec3) : Prop :=
  (∀ r : Rank g, (st.atoms r).length ≤ (pos r).length) ∧
  (∀ (r : Rank g) (i : Nat) (e : AtomEntry g),
    (st.atoms r)[i]? = some e →
    (pos r)[i]? = some (g.shiftPos ((newOwned e.srcRank)[e.srcIdx]?.getD Vec3.zero) e.shift))

/-- Single-step induction lemma: applying `applyForwardSwap` using the `SwapData`
    recorded by `runSwap` advances `ForwardInvariant` from `st` to `runSwap ... st`,
    preserving array lengths. -/
theorem applyForwardSwap_step (g : Grid) (newOwned : Rank g → List Vec3)
    (a : Axis) (d : Dir) (scanEnd : Rank g → Nat)
    (st : BorderState g) (pos : Rank g → List Vec3)
    (hscan : ∀ r : Rank g, scanEnd r ≤ (st.atoms r).length)
    (htotal : ∀ r : Rank g, ((runSwap g a d scanEnd st).atoms r).length ≤ (pos r).length)
    (hinv : ForwardInvariant g newOwned st pos) :
    let st' := runSwap g a d scanEnd st
    let sw : Rank g → SwapData g := fun r =>
      { axis := a
        dir := d
        sendIndices := packIndices g st r a d (scanEnd r)
        recvStart := (st.atoms r).length
        recvCount := (recvGhosts g st r a d scanEnd).length
        toProc := neighborRank g r a d
        fromProc := fromRank g r a d
        periodicShift := Vec3.axisVec a (periodicSwap g r a d) }
    let pos' := applyForwardSwap g sw pos
    (∀ r : Rank g, (pos' r).length = (pos r).length) ∧
    ForwardInvariant g newOwned st' pos' := by
  intro st' sw pos'
  have hlen_pos' : ∀ r : Rank g, (pos' r).length = (pos r).length := by
    intro r
    simp only [pos', applyForwardSwap, sw]
    cases hfrom : fromRank g r a d with
    | none => rfl
    | some sender =>
      have ⟨hglen, _⟩ := recvGhosts_spec g st r sender a d scanEnd (hscan sender) hfrom
      have hfit : (st.atoms r).length + (packIndices g st sender a d (scanEnd sender)).length ≤ (pos r).length := by
        have htot := htotal r
        simp only [runSwap, List.length_append] at htot
        omega
      rw [replaceSlice_length (pos r) _ (st.atoms r).length (by simp [hfit])]
  refine ⟨hlen_pos', ?_, ?_⟩
  · intro r
    rw [hlen_pos' r]
    exact htotal r
  · intro r i e he
    have hhi : i < (st'.atoms r).length := lt_length_of_getElem?_eq_some he
    simp only [st', runSwap] at he hhi
    simp only [List.length_append] at hhi
    by_cases hlt : i < (st.atoms r).length
    · -- Existing slot i < recvStart: untouched by applyForwardSwap
      rw [List.getElem?_append_left hlt] at he
      have hprev := hinv.2 r i e he
      simp only [pos', applyForwardSwap, sw]
      cases hfrom : fromRank g r a d with
      | none => exact hprev
      | some sender =>
        have ⟨hglen, _⟩ := recvGhosts_spec g st r sender a d scanEnd (hscan sender) hfrom
        have hfit : (st.atoms r).length + (packIndices g st sender a d (scanEnd sender)).length ≤ (pos r).length := by
          have htot := htotal r
          simp only [runSwap, List.length_append] at htot
          omega
        rw [replaceSlice_getElem?_lt (pos r) _ (st.atoms r).length i (by simp [hfit]) hlt]
        exact hprev
    · -- Newly received ghost slot recvStart ≤ i < recvStart + recvCount
      have hge : (st.atoms r).length ≤ i := Nat.le_of_not_lt hlt
      rw [List.getElem?_append_right hge] at he
      let j := i - (st.atoms r).length
      have hj_lt : j < (recvGhosts g st r a d scanEnd).length := by omega
      simp only [pos', applyForwardSwap, sw]
      cases hfrom : fromRank g r a d with
      | none =>
        simp [recvGhosts, hfrom] at hj_lt
      | some sender =>
        obtain ⟨hglen, hgspec⟩ := recvGhosts_spec g st r sender a d scanEnd (hscan sender) hfrom
        have hj_ind : j < (packIndices g st sender a d (scanEnd sender)).length := by omega
        let ownerSlot := (packIndices g st sender a d (scanEnd sender))[j]'hj_ind
        have howner_get : (packIndices g st sender a d (scanEnd sender))[j]? = some ownerSlot :=
          List.getElem?_eq_getElem hj_ind
        obtain ⟨e0, _, he0, hghost_eq⟩ := hgspec j ownerSlot howner_get
        -- Match e with the shifted e0
        have he_eq : e = { pos := g.shiftPos e0.pos (Vec3.axisVec a (periodicSwap g sender a d))
                           srcRank := e0.srcRank
                           srcIdx := e0.srcIdx
                           shift := e0.shift + Vec3.axisVec a (periodicSwap g sender a d) } := by
          rw [hghost_eq] at he
          injection he with he
          exact he.symm
        have hfit : (st.atoms r).length + (packIndices g st sender a d (scanEnd sender)).length ≤ (pos r).length := by
          have htot := htotal r
          simp only [runSwap, List.length_append] at htot
          omega
        rw [replaceSlice_getElem?_mid (pos r) _ (st.atoms r).length i (by simp [hfit]) hge (by simp; omega)]
        simp only [List.getElem?_map]
        rw [howner_get]
        simp only [Option.map_some]
        have hpos_e0 := hinv.2 sender ownerSlot e0 he0
        rw [hpos_e0, Option.getD_some, Grid.shiftPos_add, he_eq]

/-- **Theorem 3a (Swap-List Partition and Ghost-Slot Fidelity)**:
    In `st := runBorders g owned`, every rank records exactly 6 swaps (`-X, +X, -Y, +Y, -Z, +Z`)
    whose receive ranges `[recvStart, recvStart + recvCount)` partition the ghost region
    `[(owned r).length, (st.atoms r).length)` contiguously and disjointly, and every ghost
    slot `idx` records its unique originating swap `k < 6`, sender rank `sender`, and
    sender slot `ownerSlot = senderSwap_k.sendIndices[idx - recvStart]` from which it was
    copied with `senderSwap_k.periodicShift`. -/
theorem swap_list_fidelity (g : Grid) (owned : Rank g → List Vec3) (r : Rank g) :
    let st := runBorders g owned
    (st.swaps r).length = 6 ∧
    (∀ (k : Nat) (sw : SwapData g), (st.swaps r)[k]? = some sw →
      (k = 0 → sw.recvStart = (owned r).length) ∧
      (∀ (swNext : SwapData g), (st.swaps r)[k + 1]? = some swNext →
        swNext.recvStart = sw.recvStart + sw.recvCount) ∧
      (k = 5 → sw.recvStart + sw.recvCount = (st.atoms r).length)) ∧
    (∀ (idx : Nat) (e : AtomEntry g), (owned r).length ≤ idx → (st.atoms r)[idx]? = some e →
      ∃ (k : Nat) (sw : SwapData g) (sender : Rank g) (senderSw : SwapData g)
        (ownerSlot : Nat) (e0 : AtomEntry g),
        k < 6 ∧
        (st.swaps r)[k]? = some sw ∧
        (st.swaps sender)[k]? = some senderSw ∧
        sw.recvStart ≤ idx ∧ idx < sw.recvStart + sw.recvCount ∧
        sw.fromProc = some sender ∧
        senderSw.sendIndices[idx - sw.recvStart]? = some ownerSlot ∧
        (st.atoms sender)[ownerSlot]? = some e0 ∧
        e.srcRank = e0.srcRank ∧
        e.srcIdx = e0.srcIdx ∧
        e.shift = e0.shift + senderSw.periodicShift ∧
        e.pos = g.shiftPos e0.pos senderSw.periodicShift) := by
  let st0 := initState g owned
  let scX := fun r' => (st0.atoms r').length
  let st1 := runSwap g .x .lo scX st0
  let st2 := runSwap g .x .hi scX st1
  let scY := fun r' => (st2.atoms r').length
  let st3 := runSwap g .y .lo scY st2
  let st4 := runSwap g .y .hi scY st3
  let scZ := fun r' => (st4.atoms r').length
  let st5 := runSwap g .z .lo scZ st4
  let st6 := runSwap g .z .hi scZ st5
  have hswaps_len : ∀ r', (st6.swaps r').length = 6 := fun r' => by
    simp [st6, st5, st4, st3, st2, st1, st0, runSwap, initState]
  have hsw0 : ∀ r', (st6.swaps r')[0]? = some
      { axis := .x, dir := .lo, sendIndices := packIndices g st0 r' .x .lo (scX r'),
        recvStart := (st0.atoms r').length, recvCount := (recvGhosts g st0 r' .x .lo scX).length,
        toProc := neighborRank g r' .x .lo, fromProc := fromRank g r' .x .lo,
        periodicShift := Vec3.axisVec .x (periodicSwap g r' .x .lo) } := fun r' => by
    simp [st6, st5, st4, st3, st2, st1, st0, runSwap, initState]
  have hsw1 : ∀ r', (st6.swaps r')[1]? = some
      { axis := .x, dir := .hi, sendIndices := packIndices g st1 r' .x .hi (scX r'),
        recvStart := (st1.atoms r').length, recvCount := (recvGhosts g st1 r' .x .hi scX).length,
        toProc := neighborRank g r' .x .hi, fromProc := fromRank g r' .x .hi,
        periodicShift := Vec3.axisVec .x (periodicSwap g r' .x .hi) } := fun r' => by
    simp [st6, st5, st4, st3, st2, st1, st0, runSwap, initState]
  have hsw2 : ∀ r', (st6.swaps r')[2]? = some
      { axis := .y, dir := .lo, sendIndices := packIndices g st2 r' .y .lo (scY r'),
        recvStart := (st2.atoms r').length, recvCount := (recvGhosts g st2 r' .y .lo scY).length,
        toProc := neighborRank g r' .y .lo, fromProc := fromRank g r' .y .lo,
        periodicShift := Vec3.axisVec .y (periodicSwap g r' .y .lo) } := fun r' => by
    simp [st6, st5, st4, st3, st2, st1, st0, runSwap, initState]
  have hsw3 : ∀ r', (st6.swaps r')[3]? = some
      { axis := .y, dir := .hi, sendIndices := packIndices g st3 r' .y .hi (scY r'),
        recvStart := (st3.atoms r').length, recvCount := (recvGhosts g st3 r' .y .hi scY).length,
        toProc := neighborRank g r' .y .hi, fromProc := fromRank g r' .y .hi,
        periodicShift := Vec3.axisVec .y (periodicSwap g r' .y .hi) } := fun r' => by
    simp [st6, st5, st4, st3, st2, st1, st0, runSwap, initState]
  have hsw4 : ∀ r', (st6.swaps r')[4]? = some
      { axis := .z, dir := .lo, sendIndices := packIndices g st4 r' .z .lo (scZ r'),
        recvStart := (st4.atoms r').length, recvCount := (recvGhosts g st4 r' .z .lo scZ).length,
        toProc := neighborRank g r' .z .lo, fromProc := fromRank g r' .z .lo,
        periodicShift := Vec3.axisVec .z (periodicSwap g r' .z .lo) } := fun r' => by
    simp [st6, st5, st4, st3, st2, st1, st0, runSwap, initState]
  have hsw5 : ∀ r', (st6.swaps r')[5]? = some
      { axis := .z, dir := .hi, sendIndices := packIndices g st5 r' .z .hi (scZ r'),
        recvStart := (st5.atoms r').length, recvCount := (recvGhosts g st5 r' .z .hi scZ).length,
        toProc := neighborRank g r' .z .hi, fromProc := fromRank g r' .z .hi,
        periodicShift := Vec3.axisVec .z (periodicSwap g r' .z .hi) } := fun r' => by
    simp [st6, st5, st4, st3, st2, st1, st0, runSwap, initState]
  have hlen01 : ∀ r', (st0.atoms r').length ≤ (st1.atoms r').length :=
    fun r' => runSwap_atoms_length_le g .x .lo scX st0 r'
  have hlen12 : ∀ r', (st1.atoms r').length ≤ (st2.atoms r').length :=
    fun r' => runSwap_atoms_length_le g .x .hi scX st1 r'
  have hlen23 : ∀ r', (st2.atoms r').length ≤ (st3.atoms r').length :=
    fun r' => runSwap_atoms_length_le g .y .lo scY st2 r'
  have hlen34 : ∀ r', (st3.atoms r').length ≤ (st4.atoms r').length :=
    fun r' => runSwap_atoms_length_le g .y .hi scY st3 r'
  have hlen45 : ∀ r', (st4.atoms r').length ≤ (st5.atoms r').length :=
    fun r' => runSwap_atoms_length_le g .z .lo scZ st4 r'
  have hlen56 : ∀ r', (st5.atoms r').length ≤ (st6.atoms r').length :=
    fun r' => runSwap_atoms_length_le g .z .hi scZ st5 r'
  refine ⟨hswaps_len r, ?_, ?_⟩
  · intro k sw hsw
    change (st6.swaps r)[k]? = some sw at hsw
    have hk : k < 6 := by
      have := lt_length_of_getElem?_eq_some hsw
      rw [hswaps_len r] at this; exact this
    have hk_cases : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 := by omega
    rcases hk_cases with rfl | rfl | rfl | rfl | rfl | rfl
    · rw [hsw0 r] at hsw; injection hsw with hsw; subst hsw
      refine ⟨fun _ => initState_atoms_length g owned r, fun swNext hnext => ?_, fun h => by omega⟩
      change (st6.swaps r)[1]? = some swNext at hnext
      rw [hsw1 r] at hnext; injection hnext with hnext; subst hnext
      simp [st1, runSwap]
    · rw [hsw1 r] at hsw; injection hsw with hsw; subst hsw
      refine ⟨fun h => by omega, fun swNext hnext => ?_, fun h => by omega⟩
      change (st6.swaps r)[2]? = some swNext at hnext
      rw [hsw2 r] at hnext; injection hnext with hnext; subst hnext
      simp [st2, runSwap]
    · rw [hsw2 r] at hsw; injection hsw with hsw; subst hsw
      refine ⟨fun h => by omega, fun swNext hnext => ?_, fun h => by omega⟩
      change (st6.swaps r)[3]? = some swNext at hnext
      rw [hsw3 r] at hnext; injection hnext with hnext; subst hnext
      simp [st3, runSwap]
    · rw [hsw3 r] at hsw; injection hsw with hsw; subst hsw
      refine ⟨fun h => by omega, fun swNext hnext => ?_, fun h => by omega⟩
      change (st6.swaps r)[4]? = some swNext at hnext
      rw [hsw4 r] at hnext; injection hnext with hnext; subst hnext
      simp [st4, runSwap]
    · rw [hsw4 r] at hsw; injection hsw with hsw; subst hsw
      refine ⟨fun h => by omega, fun swNext hnext => ?_, fun h => by omega⟩
      change (st6.swaps r)[5]? = some swNext at hnext
      rw [hsw5 r] at hnext; injection hnext with hnext; subst hnext
      simp [st5, runSwap]
    · rw [hsw5 r] at hsw; injection hsw with hsw; subst hsw
      refine ⟨fun h => by omega, fun swNext hnext => ?_, fun _ => ?_⟩
      · change (st6.swaps r)[6]? = some swNext at hnext
        have := lt_length_of_getElem?_eq_some hnext
        rw [hswaps_len r] at this; omega
      · change (st5.atoms r).length + (recvGhosts g st5 r .z .hi scZ).length = (st6.atoms r).length
        simp [st6, runSwap]
  · intro idx e hge_own he
    change (st6.atoms r)[idx]? = some e at he
    have hlt6 : idx < (st6.atoms r).length := lt_length_of_getElem?_eq_some he
    have hge0 : (st0.atoms r).length ≤ idx := by
      rw [initState_atoms_length]; exact hge_own
    have unlift : ∀ a d sc st' (hlt : idx < (st'.atoms r).length),
        ((runSwap g a d sc st').atoms r)[idx]? = some e → (st'.atoms r)[idx]? = some e := by
      intro a d sc st' hlt h
      simp only [runSwap] at h
      rw [List.getElem?_append_left hlt] at h
      exact h
    have lift0 : ∀ r' i' e', (st0.atoms r')[i']? = some e' → (st6.atoms r')[i']? = some e' :=
      fun r' i' e' h =>
        runSwap_preserves g .z .hi scZ st5 r' i' e' <|
        runSwap_preserves g .z .lo scZ st4 r' i' e' <|
        runSwap_preserves g .y .hi scY st3 r' i' e' <|
        runSwap_preserves g .y .lo scY st2 r' i' e' <|
        runSwap_preserves g .x .hi scX st1 r' i' e' <|
        runSwap_preserves g .x .lo scX st0 r' i' e' h
    have lift1 : ∀ r' i' e', (st1.atoms r')[i']? = some e' → (st6.atoms r')[i']? = some e' :=
      fun r' i' e' h =>
        runSwap_preserves g .z .hi scZ st5 r' i' e' <|
        runSwap_preserves g .z .lo scZ st4 r' i' e' <|
        runSwap_preserves g .y .hi scY st3 r' i' e' <|
        runSwap_preserves g .y .lo scY st2 r' i' e' <|
        runSwap_preserves g .x .hi scX st1 r' i' e' h
    have lift2 : ∀ r' i' e', (st2.atoms r')[i']? = some e' → (st6.atoms r')[i']? = some e' :=
      fun r' i' e' h =>
        runSwap_preserves g .z .hi scZ st5 r' i' e' <|
        runSwap_preserves g .z .lo scZ st4 r' i' e' <|
        runSwap_preserves g .y .hi scY st3 r' i' e' <|
        runSwap_preserves g .y .lo scY st2 r' i' e' h
    have lift3 : ∀ r' i' e', (st3.atoms r')[i']? = some e' → (st6.atoms r')[i']? = some e' :=
      fun r' i' e' h =>
        runSwap_preserves g .z .hi scZ st5 r' i' e' <|
        runSwap_preserves g .z .lo scZ st4 r' i' e' <|
        runSwap_preserves g .y .hi scY st3 r' i' e' h
    have lift4 : ∀ r' i' e', (st4.atoms r')[i']? = some e' → (st6.atoms r')[i']? = some e' :=
      fun r' i' e' h =>
        runSwap_preserves g .z .hi scZ st5 r' i' e' <|
        runSwap_preserves g .z .lo scZ st4 r' i' e' h
    have lift5 : ∀ r' i' e', (st5.atoms r')[i']? = some e' → (st6.atoms r')[i']? = some e' :=
      fun r' i' e' h =>
        runSwap_preserves g .z .hi scZ st5 r' i' e' h
    by_cases h1 : idx < (st1.atoms r).length
    · -- Swap 0: X.lo
      have hlt2 := Nat.lt_of_lt_of_le h1 (hlen12 r)
      have hlt3 := Nat.lt_of_lt_of_le hlt2 (hlen23 r)
      have hlt4 := Nat.lt_of_lt_of_le hlt3 (hlen34 r)
      have hlt5 := Nat.lt_of_lt_of_le hlt4 (hlen45 r)
      have he1 : (st1.atoms r)[idx]? = some e :=
        unlift .x .hi scX st1 h1 <|
        unlift .y .lo scY st2 hlt2 <|
        unlift .y .hi scY st3 hlt3 <|
        unlift .z .lo scZ st4 hlt4 <|
        unlift .z .hi scZ st5 hlt5 he
      simp only [st1, runSwap] at he1 h1
      rw [List.getElem?_append_right hge0] at he1
      simp only [List.length_append] at h1
      cases hfrom : fromRank g r .x .lo with
      | none => simp [recvGhosts, hfrom] at h1; omega
      | some sender =>
        obtain ⟨hglen, hgspec⟩ := recvGhosts_spec g st0 r sender .x .lo scX (Nat.le_refl _) hfrom
        have hj : idx - (st0.atoms r).length < (packIndices g st0 sender .x .lo (scX sender)).length := by omega
        let ownerSlot := (packIndices g st0 sender .x .lo (scX sender))[idx - (st0.atoms r).length]'hj
        have hget : (packIndices g st0 sender .x .lo (scX sender))[idx - (st0.atoms r).length]? = some ownerSlot :=
          List.getElem?_eq_getElem hj
        obtain ⟨e0, _, he0, hgh⟩ := hgspec _ ownerSlot hget
        rw [hgh] at he1; injection he1 with he1
        refine ⟨0, _, sender, _, ownerSlot, e0, by omega, hsw0 r, hsw0 sender,
          hge0, h1, hfrom, hget, lift0 sender ownerSlot e0 he0, ?_, ?_, ?_, ?_⟩ <;>
          simp [← he1]
    · by_cases h2 : idx < (st2.atoms r).length
      · -- Swap 1: X.hi
        have hge1 : (st1.atoms r).length ≤ idx := Nat.le_of_not_lt h1
        have hlt3 := Nat.lt_of_lt_of_le h2 (hlen23 r)
        have hlt4 := Nat.lt_of_lt_of_le hlt3 (hlen34 r)
        have hlt5 := Nat.lt_of_lt_of_le hlt4 (hlen45 r)
        have he2 : (st2.atoms r)[idx]? = some e :=
          unlift .y .lo scY st2 h2 <|
          unlift .y .hi scY st3 hlt3 <|
          unlift .z .lo scZ st4 hlt4 <|
          unlift .z .hi scZ st5 hlt5 he
        simp only [st2, runSwap] at he2 h2
        rw [List.getElem?_append_right hge1] at he2
        simp only [List.length_append] at h2
        cases hfrom : fromRank g r .x .hi with
        | none => simp [recvGhosts, hfrom] at h2; omega
        | some sender =>
          obtain ⟨hglen, hgspec⟩ := recvGhosts_spec g st1 r sender .x .hi scX (hlen01 sender) hfrom
          have hj : idx - (st1.atoms r).length < (packIndices g st1 sender .x .hi (scX sender)).length := by omega
          let ownerSlot := (packIndices g st1 sender .x .hi (scX sender))[idx - (st1.atoms r).length]'hj
          have hget : (packIndices g st1 sender .x .hi (scX sender))[idx - (st1.atoms r).length]? = some ownerSlot :=
            List.getElem?_eq_getElem hj
          obtain ⟨e0, _, he0, hgh⟩ := hgspec _ ownerSlot hget
          rw [hgh] at he2; injection he2 with he2
          refine ⟨1, _, sender, _, ownerSlot, e0, by omega, hsw1 r, hsw1 sender,
            hge1, h2, hfrom, hget, lift1 sender ownerSlot e0 he0, ?_, ?_, ?_, ?_⟩ <;>
            simp [← he2]
      · by_cases h3 : idx < (st3.atoms r).length
        · -- Swap 2: Y.lo
          have hge2 : (st2.atoms r).length ≤ idx := Nat.le_of_not_lt h2
          have hlt4 := Nat.lt_of_lt_of_le h3 (hlen34 r)
          have hlt5 := Nat.lt_of_lt_of_le hlt4 (hlen45 r)
          have he3 : (st3.atoms r)[idx]? = some e :=
            unlift .y .hi scY st3 h3 <|
            unlift .z .lo scZ st4 hlt4 <|
            unlift .z .hi scZ st5 hlt5 he
          simp only [st3, runSwap] at he3 h3
          rw [List.getElem?_append_right hge2] at he3
          simp only [List.length_append] at h3
          cases hfrom : fromRank g r .y .lo with
          | none => simp [recvGhosts, hfrom] at h3; omega
          | some sender =>
            obtain ⟨hglen, hgspec⟩ := recvGhosts_spec g st2 r sender .y .lo scY (Nat.le_refl _) hfrom
            have hj : idx - (st2.atoms r).length < (packIndices g st2 sender .y .lo (scY sender)).length := by omega
            let ownerSlot := (packIndices g st2 sender .y .lo (scY sender))[idx - (st2.atoms r).length]'hj
            have hget : (packIndices g st2 sender .y .lo (scY sender))[idx - (st2.atoms r).length]? = some ownerSlot :=
              List.getElem?_eq_getElem hj
            obtain ⟨e0, _, he0, hgh⟩ := hgspec _ ownerSlot hget
            rw [hgh] at he3; injection he3 with he3
            refine ⟨2, _, sender, _, ownerSlot, e0, by omega, hsw2 r, hsw2 sender,
              hge2, h3, hfrom, hget, lift2 sender ownerSlot e0 he0, ?_, ?_, ?_, ?_⟩ <;>
              simp [← he3]
        · by_cases h4 : idx < (st4.atoms r).length
          · -- Swap 3: Y.hi
            have hge3 : (st3.atoms r).length ≤ idx := Nat.le_of_not_lt h3
            have hlt5 := Nat.lt_of_lt_of_le h4 (hlen45 r)
            have he4 : (st4.atoms r)[idx]? = some e :=
              unlift .z .lo scZ st4 h4 <|
              unlift .z .hi scZ st5 hlt5 he
            simp only [st4, runSwap] at he4 h4
            rw [List.getElem?_append_right hge3] at he4
            simp only [List.length_append] at h4
            cases hfrom : fromRank g r .y .hi with
            | none => simp [recvGhosts, hfrom] at h4; omega
            | some sender =>
              obtain ⟨hglen, hgspec⟩ := recvGhosts_spec g st3 r sender .y .hi scY (hlen23 sender) hfrom
              have hj : idx - (st3.atoms r).length < (packIndices g st3 sender .y .hi (scY sender)).length := by omega
              let ownerSlot := (packIndices g st3 sender .y .hi (scY sender))[idx - (st3.atoms r).length]'hj
              have hget : (packIndices g st3 sender .y .hi (scY sender))[idx - (st3.atoms r).length]? = some ownerSlot :=
                List.getElem?_eq_getElem hj
              obtain ⟨e0, _, he0, hgh⟩ := hgspec _ ownerSlot hget
              rw [hgh] at he4; injection he4 with he4
              refine ⟨3, _, sender, _, ownerSlot, e0, by omega, hsw3 r, hsw3 sender,
                hge3, h4, hfrom, hget, lift3 sender ownerSlot e0 he0, ?_, ?_, ?_, ?_⟩ <;>
                simp [← he4]
          · by_cases h5 : idx < (st5.atoms r).length
            · -- Swap 4: Z.lo
              have hge4 : (st4.atoms r).length ≤ idx := Nat.le_of_not_lt h4
              have he5 : (st5.atoms r)[idx]? = some e :=
                unlift .z .hi scZ st5 h5 he
              simp only [st5, runSwap] at he5 h5
              rw [List.getElem?_append_right hge4] at he5
              simp only [List.length_append] at h5
              cases hfrom : fromRank g r .z .lo with
              | none => simp [recvGhosts, hfrom] at h5; omega
              | some sender =>
                obtain ⟨hglen, hgspec⟩ := recvGhosts_spec g st4 r sender .z .lo scZ (Nat.le_refl _) hfrom
                have hj : idx - (st4.atoms r).length < (packIndices g st4 sender .z .lo (scZ sender)).length := by omega
                let ownerSlot := (packIndices g st4 sender .z .lo (scZ sender))[idx - (st4.atoms r).length]'hj
                have hget : (packIndices g st4 sender .z .lo (scZ sender))[idx - (st4.atoms r).length]? = some ownerSlot :=
                  List.getElem?_eq_getElem hj
                obtain ⟨e0, _, he0, hgh⟩ := hgspec _ ownerSlot hget
                rw [hgh] at he5; injection he5 with he5
                refine ⟨4, _, sender, _, ownerSlot, e0, by omega, hsw4 r, hsw4 sender,
                  hge4, h5, hfrom, hget, lift4 sender ownerSlot e0 he0, ?_, ?_, ?_, ?_⟩ <;>
                  simp [← he5]
            · -- Swap 5: Z.hi
              have hge5 : (st5.atoms r).length ≤ idx := Nat.le_of_not_lt h5
              have he6 : (st6.atoms r)[idx]? = some e := he
              simp only [st6, runSwap] at he6 hlt6
              rw [List.getElem?_append_right hge5] at he6
              simp only [List.length_append] at hlt6
              cases hfrom : fromRank g r .z .hi with
              | none => simp [recvGhosts, hfrom] at hlt6; omega
              | some sender =>
                obtain ⟨hglen, hgspec⟩ := recvGhosts_spec g st5 r sender .z .hi scZ (hlen45 sender) hfrom
                have hj : idx - (st5.atoms r).length < (packIndices g st5 sender .z .hi (scZ sender)).length := by omega
                let ownerSlot := (packIndices g st5 sender .z .hi (scZ sender))[idx - (st5.atoms r).length]'hj
                have hget : (packIndices g st5 sender .z .hi (scZ sender))[idx - (st5.atoms r).length]? = some ownerSlot :=
                  List.getElem?_eq_getElem hj
                obtain ⟨e0, _, he0, hgh⟩ := hgspec _ ownerSlot hget
                rw [hgh] at he6; injection he6 with he6
                refine ⟨5, _, sender, _, ownerSlot, e0, by omega, hsw5 r, hsw5 sender,
                  hge5, hlt6, hfrom, hget, lift5 sender ownerSlot e0 he0, ?_, ?_, ?_, ?_⟩ <;>
                  simp [← he6]

/-- **Theorem 3b (`forward_comm` Exact Position-Update Equivalence)**:
    Given the `SwapData` recorded by `runBorders g owned` and ANY updated owned positions
    `newOwned` (same per-rank owned counts) placed in `initPos[0..nlocal-1]` (with arbitrary
    stale values in ghost slots `nlocal..total-1`), running `runForwardComm` updates EVERY
    slot `idx` on EVERY rank `r` to the exact position `g.shiftPos p_new e.shift`, where
    `p_new = (newOwned e.srcRank)[e.srcIdx]` is the updated position of the originating
    owned atom and `e.shift` is the exact accumulated periodic shift recorded during `borders`.
    This holds uniformly for owned atoms, 6 face ghosts, 12 edge ghosts, and 8 3D corner ghosts. -/
theorem forward_comm_exact_update
    (g : Grid) (owned newOwned : Rank g → List Vec3)
    (initPos : Rank g → List Vec3)
    (hlen_new : ∀ r : Rank g, (newOwned r).length = (owned r).length)
    (hlen_init : ∀ r : Rank g, (initPos r).length = ((runBorders g owned).atoms r).length)
    (hinit_owned : ∀ (r : Rank g) (i : Nat), i < (owned r).length →
      (initPos r)[i]? = (newOwned r)[i]?) :
    let st := runBorders g owned
    let finalPos := runForwardComm g st.swaps initPos
    (∀ r : Rank g, (finalPos r).length = (st.atoms r).length) ∧
    (∀ (r : Rank g) (idx : Nat) (e : AtomEntry g) (p_new : Vec3),
      (st.atoms r)[idx]? = some e →
      (newOwned e.srcRank)[e.srcIdx]? = some p_new →
      (finalPos r)[idx]? = some (g.shiftPos p_new e.shift)) := by
  let st0 := initState g owned
  let scX := fun r' => (st0.atoms r').length
  let st1 := runSwap g .x .lo scX st0
  let st2 := runSwap g .x .hi scX st1
  let scY := fun r' => (st2.atoms r').length
  let st3 := runSwap g .y .lo scY st2
  let st4 := runSwap g .y .hi scY st3
  let scZ := fun r' => (st4.atoms r').length
  let st5 := runSwap g .z .lo scZ st4
  let st6 := runSwap g .z .hi scZ st5
  have hlen01 : ∀ r', (st0.atoms r').length ≤ (st1.atoms r').length :=
    fun r' => runSwap_atoms_length_le g .x .lo scX st0 r'
  have hlen12 : ∀ r', (st1.atoms r').length ≤ (st2.atoms r').length :=
    fun r' => runSwap_atoms_length_le g .x .hi scX st1 r'
  have hlen23 : ∀ r', (st2.atoms r').length ≤ (st3.atoms r').length :=
    fun r' => runSwap_atoms_length_le g .y .lo scY st2 r'
  have hlen34 : ∀ r', (st3.atoms r').length ≤ (st4.atoms r').length :=
    fun r' => runSwap_atoms_length_le g .y .hi scY st3 r'
  have hlen45 : ∀ r', (st4.atoms r').length ≤ (st5.atoms r').length :=
    fun r' => runSwap_atoms_length_le g .z .lo scZ st4 r'
  have hlen56 : ∀ r', (st5.atoms r').length ≤ (st6.atoms r').length :=
    fun r' => runSwap_atoms_length_le g .z .hi scZ st5 r'
  -- Initial invariant at st0 (owned atoms)
  have hinv0 : ForwardInvariant g newOwned st0 initPos := by
    refine ⟨fun r => ?_, fun r i e he => ?_⟩
    · rw [hlen_init r]
      exact Nat.le_trans (hlen01 r) (Nat.le_trans (hlen12 r)
        (Nat.le_trans (hlen23 r) (Nat.le_trans (hlen34 r) (Nat.le_trans (hlen45 r) (hlen56 r)))))
    · simp only [st0, initState, List.getElem?_map, List.getElem?_zipIdx] at he
      cases hown : (owned r)[i]? with
      | none => rw [hown] at he; cases he
      | some p =>
        rw [hown] at he
        simp only [Option.map_some, Option.some.injEq, Nat.zero_add] at he
        subst he
        have hi : i < (owned r).length := lt_length_of_getElem?_eq_some hown
        have hi_new : i < (newOwned r).length := by rw [hlen_new r]; exact hi
        rw [hinit_owned r i hi, List.getElem?_eq_getElem hi_new]
        simp
  -- Extract the 6 recorded SwapData functions from st6.swaps
  have hsw0 : (fun r => (st6.swaps r)[0]?.getD (emptySwap g)) =
      (fun r => { axis := .x, dir := .lo, sendIndices := packIndices g st0 r .x .lo (scX r),
                  recvStart := (st0.atoms r).length, recvCount := (recvGhosts g st0 r .x .lo scX).length,
                  toProc := neighborRank g r .x .lo, fromProc := fromRank g r .x .lo,
                  periodicShift := Vec3.axisVec .x (periodicSwap g r .x .lo) }) := by
    funext r; simp [st6, st5, st4, st3, st2, st1, st0, runSwap, initState]
  have hsw1 : (fun r => (st6.swaps r)[1]?.getD (emptySwap g)) =
      (fun r => { axis := .x, dir := .hi, sendIndices := packIndices g st1 r .x .hi (scX r),
                  recvStart := (st1.atoms r).length, recvCount := (recvGhosts g st1 r .x .hi scX).length,
                  toProc := neighborRank g r .x .hi, fromProc := fromRank g r .x .hi,
                  periodicShift := Vec3.axisVec .x (periodicSwap g r .x .hi) }) := by
    funext r; simp [st6, st5, st4, st3, st2, st1, st0, runSwap, initState]
  have hsw2 : (fun r => (st6.swaps r)[2]?.getD (emptySwap g)) =
      (fun r => { axis := .y, dir := .lo, sendIndices := packIndices g st2 r .y .lo (scY r),
                  recvStart := (st2.atoms r).length, recvCount := (recvGhosts g st2 r .y .lo scY).length,
                  toProc := neighborRank g r .y .lo, fromProc := fromRank g r .y .lo,
                  periodicShift := Vec3.axisVec .y (periodicSwap g r .y .lo) }) := by
    funext r; simp [st6, st5, st4, st3, st2, st1, st0, runSwap, initState]
  have hsw3 : (fun r => (st6.swaps r)[3]?.getD (emptySwap g)) =
      (fun r => { axis := .y, dir := .hi, sendIndices := packIndices g st3 r .y .hi (scY r),
                  recvStart := (st3.atoms r).length, recvCount := (recvGhosts g st3 r .y .hi scY).length,
                  toProc := neighborRank g r .y .hi, fromProc := fromRank g r .y .hi,
                  periodicShift := Vec3.axisVec .y (periodicSwap g r .y .hi) }) := by
    funext r; simp [st6, st5, st4, st3, st2, st1, st0, runSwap, initState]
  have hsw4 : (fun r => (st6.swaps r)[4]?.getD (emptySwap g)) =
      (fun r => { axis := .z, dir := .lo, sendIndices := packIndices g st4 r .z .lo (scZ r),
                  recvStart := (st4.atoms r).length, recvCount := (recvGhosts g st4 r .z .lo scZ).length,
                  toProc := neighborRank g r .z .lo, fromProc := fromRank g r .z .lo,
                  periodicShift := Vec3.axisVec .z (periodicSwap g r .z .lo) }) := by
    funext r; simp [st6, st5, st4, st3, st2, st1, st0, runSwap, initState]
  have hsw5 : (fun r => (st6.swaps r)[5]?.getD (emptySwap g)) =
      (fun r => { axis := .z, dir := .hi, sendIndices := packIndices g st5 r .z .hi (scZ r),
                  recvStart := (st5.atoms r).length, recvCount := (recvGhosts g st5 r .z .hi scZ).length,
                  toProc := neighborRank g r .z .hi, fromProc := fromRank g r .z .hi,
                  periodicShift := Vec3.axisVec .z (periodicSwap g r .z .hi) }) := by
    funext r; simp [st6, st5, st4, st3, st2, st1, st0, runSwap, initState]
  -- Chain the 6 forward_comm steps using applyForwardSwap_step
  obtain ⟨hp1_len, hinv1⟩ := applyForwardSwap_step g newOwned .x .lo scX st0 initPos
    (fun _ => Nat.le_refl _)
    (fun r => by rw [hlen_init r]; exact Nat.le_trans (hlen12 r) (Nat.le_trans (hlen23 r) (Nat.le_trans (hlen34 r) (Nat.le_trans (hlen45 r) (hlen56 r)))))
    hinv0
  let p1 := applyForwardSwap g (fun r => (st6.swaps r)[0]?.getD (emptySwap g)) initPos
  rw [← hsw0] at hp1_len hinv1
  obtain ⟨hp2_len, hinv2⟩ := applyForwardSwap_step g newOwned .x .hi scX st1 p1
    hlen01
    (fun r => by rw [hp1_len r, hlen_init r]; exact Nat.le_trans (hlen23 r) (Nat.le_trans (hlen34 r) (Nat.le_trans (hlen45 r) (hlen56 r))))
    hinv1
  let p2 := applyForwardSwap g (fun r => (st6.swaps r)[1]?.getD (emptySwap g)) p1
  rw [← hsw1] at hp2_len hinv2
  obtain ⟨hp3_len, hinv3⟩ := applyForwardSwap_step g newOwned .y .lo scY st2 p2
    (fun _ => Nat.le_refl _)
    (fun r => by rw [hp2_len r, hp1_len r, hlen_init r]; exact Nat.le_trans (hlen34 r) (Nat.le_trans (hlen45 r) (hlen56 r)))
    hinv2
  let p3 := applyForwardSwap g (fun r => (st6.swaps r)[2]?.getD (emptySwap g)) p2
  rw [← hsw2] at hp3_len hinv3
  obtain ⟨hp4_len, hinv4⟩ := applyForwardSwap_step g newOwned .y .hi scY st3 p3
    hlen23
    (fun r => by rw [hp3_len r, hp2_len r, hp1_len r, hlen_init r]; exact Nat.le_trans (hlen45 r) (hlen56 r))
    hinv3
  let p4 := applyForwardSwap g (fun r => (st6.swaps r)[3]?.getD (emptySwap g)) p3
  rw [← hsw3] at hp4_len hinv4
  obtain ⟨hp5_len, hinv5⟩ := applyForwardSwap_step g newOwned .z .lo scZ st4 p4
    (fun _ => Nat.le_refl _)
    (fun r => by rw [hp4_len r, hp3_len r, hp2_len r, hp1_len r, hlen_init r]; exact hlen56 r)
    hinv4
  let p5 := applyForwardSwap g (fun r => (st6.swaps r)[4]?.getD (emptySwap g)) p4
  rw [← hsw4] at hp5_len hinv5
  obtain ⟨hp6_len, hinv6⟩ := applyForwardSwap_step g newOwned .z .hi scZ st5 p5
    hlen45
    (fun r => by rw [hp5_len r, hp4_len r, hp3_len r, hp2_len r, hp1_len r, hlen_init r]; exact Nat.le_refl _)
    hinv5
  rw [← hsw5] at hp6_len hinv6
  refine ⟨?_, ?_⟩
  · intro r
    change (applyForwardSwap g (fun r => (st6.swaps r)[5]?.getD (emptySwap g)) p5 r).length = (st6.atoms r).length
    rw [hp6_len r, hp5_len r, hp4_len r, hp3_len r, hp2_len r, hp1_len r, hlen_init r]
    rfl
  · intro r idx e p_new he hpnew
    have h := hinv6.2 r idx e he
    rw [hpnew, Option.getD_some] at h
    exact h

end SoilProof.Borders
