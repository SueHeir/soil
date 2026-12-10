/-!
# SoilProof.ParticleStore

Machine-checked Lean 4 formalization of SOIL's struct-of-arrays `ParticleStore`
(`crates/soil_core/src/atom.rs`: `Atom`, `AtomDataRegistry`, `ParticleStore`).

Proves:
1. Structural invariant `WellFormed` preservation across `pushLocal`, `swapRemoveLocal`,
   `pushGhost`, `removeGhosts`, `permuteLocals`, and `replaceFromRestartRows`.
2. Permutation semantics: `permuteLocals` preserves the multiset (`List.Perm`) of coupled
   local particles (all base + extension columns together) and leaves ghost indices untouched.
3. Transactional rollback exactness: when a fallible extension update fails at extension `k`
   mid-transaction (or fails post-transaction layout validation), rollback restores the exact
   pre-transaction `ParticleStore` state, preserving `WellFormed`.
-/

namespace SoilProof.ParticleStore

-- ── Core Value Types ─────────────────────────────────────────────────────────

/-- 3D vector value for `pos`, `vel`, `force` columns. -/
structure Vec3 where
  x : Int
  y : Int
  z : Int
  deriving DecidableEq, Repr, Inhabited

/-- 3D integer periodic-image counter for `image` column. -/
structure Int3 where
  x : Int
  y : Int
  z : Int
  deriving DecidableEq, Repr, Inhabited

/-- Single particle's 11 core fields (matching `for_each_atom_vec!` in `atom.rs`). -/
structure BaseRow where
  tag : Nat
  atomType : Nat
  originIndex : Int
  isGhost : Bool
  pos : Vec3
  vel : Vec3
  force : Vec3
  cutoffRadius : Int
  mass : Int
  invMass : Int
  image : Int3
  deriving DecidableEq, Repr, Inhabited

/-- Coupled particle row: core base fields together with all registered extension values. -/
structure ParticleRow (ExtVal : Type u) where
  base : BaseRow
  exts : List ExtVal
  deriving DecidableEq, Repr

/-- The 11 core SoA columns of `Atom` (`for_each_atom_vec!` in `atom.rs`). -/
structure BaseColumns where
  tag : List Nat
  atomType : List Nat
  originIndex : List Int
  isGhost : List Bool
  pos : List Vec3
  vel : List Vec3
  force : List Vec3
  cutoffRadius : List Int
  mass : List Int
  invMass : List Int
  image : List Int3
  deriving DecidableEq, Repr

/-- Empty base columns (matching `Atom::new`). -/
def BaseColumns.empty : BaseColumns where
  tag := []
  atomType := []
  originIndex := []
  isGhost := []
  pos := []
  vel := []
  force := []
  cutoffRadius := []
  mass := []
  invMass := []
  image := []

/-- All 11 base columns have length `n` (matching `Atom::validate_rows`). -/
structure BaseColumns.HasLen (b : BaseColumns) (n : Nat) : Prop where
  tag_len : b.tag.length = n
  atomType_len : b.atomType.length = n
  originIndex_len : b.originIndex.length = n
  isGhost_len : b.isGhost.length = n
  pos_len : b.pos.length = n
  vel_len : b.vel.length = n
  force_len : b.force.length = n
  cutoffRadius_len : b.cutoffRadius.length = n
  mass_len : b.mass.length = n
  invMass_len : b.invMass.length = n
  image_len : b.image.length = n

/-- Decidable length check on `BaseColumns`. -/
def BaseColumns.checkLen (b : BaseColumns) (n : Nat) : Bool :=
  b.tag.length == n &&
  b.atomType.length == n &&
  b.originIndex.length == n &&
  b.isGhost.length == n &&
  b.pos.length == n &&
  b.vel.length == n &&
  b.force.length == n &&
  b.cutoffRadius.length == n &&
  b.mass.length == n &&
  b.invMass.length == n &&
  b.image.length == n

theorem BaseColumns.checkLen_eq_true_iff (b : BaseColumns) (n : Nat) :
    b.checkLen n = true ↔ b.HasLen n := by
  unfold BaseColumns.checkLen
  simp only [Bool.and_eq_true, beq_iff_eq]
  constructor
  · rintro ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩, h8⟩, h9⟩, h10⟩, h11⟩
    exact ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11⟩
  · intro h
    exact ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨h.tag_len, h.atomType_len⟩, h.originIndex_len⟩, h.isGhost_len⟩,
      h.pos_len⟩, h.vel_len⟩, h.force_len⟩, h.cutoffRadius_len⟩, h.mass_len⟩,
      h.invMass_len⟩, h.image_len⟩

/-- Off-store decoded restart columns (matching `LocalAtomRows` in `atom.rs`). -/
structure LocalAtomRows where
  tag : List Nat
  atomType : List Nat
  pos : List Vec3
  vel : List Vec3
  force : List Vec3
  mass : List Int
  cutoffRadius : List Int
  deriving DecidableEq, Repr

/-- Error kind matching `ParticleStoreError` in `atom.rs`. -/
inductive ParticleStoreError where
  | truncatedCoreRecord
  | malformedExtensionRecord
  | invalidStructuralOperation
  deriving DecidableEq, Repr

/-- SoA `ParticleStore` state: 11 base columns, an arbitrary list of extension columns
    (modeling `AtomDataRegistry`), `nlocal`, and `nghost`. -/
structure ParticleStore (ExtVal : Type u) where
  base : BaseColumns
  extensions : List (List ExtVal)
  nlocal : Nat
  nghost : Nat
  deriving DecidableEq, Repr

/-- Empty particle store with `k` empty extension columns. -/
def ParticleStore.empty (numExts : Nat) : ParticleStore ExtVal where
  base := BaseColumns.empty
  extensions := List.replicate numExts []
  nlocal := 0
  nghost := 0

/-- Total row count `nlocal + nghost`. -/
def ParticleStore.totalRows (s : ParticleStore ExtVal) : Nat :=
  s.nlocal + s.nghost

/-- Structural invariant `WellFormed` for `ParticleStore`:
    - Every base column has length `nlocal + nghost`.
    - Every registered extension column has length `nlocal + nghost`.
    - Local indices `0 ..< nlocal` are marked `isGhost = false`.
    - Ghost indices `nlocal ..< nlocal + nghost` are marked `isGhost = true`. -/
structure ParticleStore.WellFormed (s : ParticleStore ExtVal) : Prop where
  base_len : s.base.HasLen (s.nlocal + s.nghost)
  ext_len : ∀ col ∈ s.extensions, col.length = s.nlocal + s.nghost
  local_partition : ∀ i (hi : i < s.nlocal),
    s.base.isGhost[i]'(Nat.lt_of_lt_of_le hi (by rw [base_len.isGhost_len]; exact Nat.le_add_right _ _)) = false
  ghost_partition : ∀ i, s.nlocal ≤ i → (hi : i < s.nlocal + s.nghost) →
    s.base.isGhost[i]'(by rw [base_len.isGhost_len]; exact hi) = true

theorem ParticleStore.empty_wellFormed (numExts : Nat) :
    (ParticleStore.empty (ExtVal := ExtVal) numExts).WellFormed where
  base_len := ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
  ext_len := by
    intro col hcol
    simp [ParticleStore.empty] at hcol
    rw [hcol.2]
    rfl
  local_partition := fun i hi => absurd hi (Nat.not_lt_zero i)
  ghost_partition := fun i _ hi => absurd hi (Nat.not_lt_zero i)

-- ── Bijections & Column Primitives ───────────────────────────────────────────

/-- Bijection on `Fin n` (modeling a validated permutation `perm[0..n]` in `atom.rs`). -/
structure Bijection (n : Nat) where
  toFun : Fin n → Fin n
  invFun : Fin n → Fin n
  left_inv : ∀ i : Fin n, invFun (toFun i) = i
  right_inv : ∀ i : Fin n, toFun (invFun i) = i

theorem Bijection.injective {n : Nat} (π : Bijection n) : Function.Injective π.toFun := by
  intro a b h
  have := congrArg π.invFun h
  rwa [π.left_inv, π.left_inv] at this

/-- Swap-remove at `idx` on a list column (matching Rust `Vec::swap_remove`):
    replaces index `idx` with the last element and drops the last element. -/
def swapRemoveCol {α : Type u} (xs : List α) (idx : Nat) : List α :=
  if h : idx < xs.length then
    (xs.set idx (xs[xs.length - 1]'(Nat.sub_lt (Nat.lt_of_le_of_lt (Nat.zero_le idx) h) Nat.zero_lt_one))).take (xs.length - 1)
  else
    xs

theorem swapRemoveCol_length {α : Type u} (xs : List α) (idx : Nat) (h : idx < xs.length) :
    (swapRemoveCol xs idx).length = xs.length - 1 := by
  unfold swapRemoveCol
  rw [dite_eq_left h]
  simp only [List.length_take, List.length_set]
  exact Nat.min_eq_left (Nat.sub_le xs.length 1)

theorem swapRemoveCol_getElem {α : Type u} (xs : List α) (idx : Nat) (h : idx < xs.length)
    (i : Nat) (hi : i < (swapRemoveCol xs idx).length) :
    (swapRemoveCol xs idx)[i] =
      if i = idx then
        xs[xs.length - 1]'(Nat.sub_lt (Nat.lt_of_le_of_lt (Nat.zero_le idx) h) Nat.zero_lt_one)
      else
        xs[i]'(Nat.lt_of_lt_of_le (by rwa [swapRemoveCol_length xs idx h] at hi) (Nat.sub_le xs.length 1)) := by
  have hi' : i < xs.length - 1 := by rwa [swapRemoveCol_length xs idx h] at hi
  have hi_len : i < xs.length := Nat.lt_of_lt_of_le hi' (Nat.sub_le xs.length 1)
  simp only [swapRemoveCol, dite_eq_left h, List.getElem_take, List.getElem_set]
  split
  · rename_i heq
    rw [ite_eq_left heq.symm]
  · rename_i hne
    rw [ite_eq_right (Ne.symm hne)]

/-- Permute the prefix `0 ..< n` of `xs` by `f : Fin n → Fin n`, leaving indices `≥ n`
    untouched (matching `apply_permutation_in_place(values, perm, n)` in `atom.rs`). -/
def permutePrefix {α : Type u} (xs : List α) (n : Nat) (f : Fin n → Fin n) : List α :=
  if h : n ≤ xs.length then
    (List.finRange n).map (fun i => xs[(f i).val]'(Nat.lt_of_lt_of_le (f i).isLt h))
    ++ xs.drop n
  else
    xs

theorem permutePrefix_length {α : Type u} (xs : List α) (n : Nat) (f : Fin n → Fin n) :
    (permutePrefix xs n f).length = xs.length := by
  unfold permutePrefix
  split
  · rename_i h
    simp only [List.length_append, List.length_map, List.length_finRange, List.length_drop]
    omega
  · rfl

theorem permutePrefix_getElem_lt {α : Type u} (xs : List α) (n : Nat) (f : Fin n → Fin n)
    (hn : n ≤ xs.length) (i : Nat) (hi : i < n) :
    (permutePrefix xs n f)[i]'(by rw [permutePrefix_length]; exact Nat.lt_of_lt_of_le hi hn) =
      xs[(f ⟨i, hi⟩).val]'(Nat.lt_of_lt_of_le (f ⟨i, hi⟩).isLt hn) := by
  simp only [permutePrefix, dite_eq_left hn]
  have hlen : i < ((List.finRange n).map (fun j => xs[(f j).val]'(Nat.lt_of_lt_of_le (f j).isLt hn))).length := by
    simp [hi]
  rw [List.getElem_append_left hlen, List.getElem_map, List.getElem_finRange]
  rfl

theorem permutePrefix_getElem_ge {α : Type u} (xs : List α) (n : Nat) (f : Fin n → Fin n)
    (hn : n ≤ xs.length) (i : Nat) (hge : n ≤ i) (hi : i < xs.length) :
    (permutePrefix xs n f)[i]'(by rw [permutePrefix_length]; exact hi) = xs[i]'hi := by
  simp only [permutePrefix, dite_eq_left hn]
  have hlen : ((List.finRange n).map (fun j => xs[(f j).val]'(Nat.lt_of_lt_of_le (f j).isLt hn))).length = n := by
    simp
  rw [List.getElem_append_right (by omega), List.getElem_drop]
  congr 1
  omega

/-- Zip-append one extension value to each extension column. -/
def pushExtCols {ExtVal : Type u} (exts : List (List ExtVal)) (vals : List ExtVal) :
    List (List ExtVal) :=
  List.zipWith (fun col v => col ++ [v]) exts vals

theorem pushExtCols_length {ExtVal : Type u} (exts : List (List ExtVal)) (vals : List ExtVal)
    (h : vals.length = exts.length) :
    (pushExtCols exts vals).length = exts.length := by
  unfold pushExtCols
  rw [List.length_zipWith, h, Nat.min_self]

theorem mem_pushExtCols_len {ExtVal : Type u} (exts : List (List ExtVal)) (vals : List ExtVal)
    (n : Nat) (hexts : ∀ col ∈ exts, col.length = n) :
    ∀ col ∈ pushExtCols exts vals, col.length = n + 1 := by
  induction exts generalizing vals with
  | nil =>
    intro col hcol
    simp [pushExtCols] at hcol
  | cons c cs ih =>
    cases vals with
    | nil =>
      intro col hcol
      simp [pushExtCols] at hcol
    | cons v vs =>
      intro col hcol
      simp only [pushExtCols, List.zipWith_cons_cons, List.mem_cons] at hcol
      rcases hcol with rfl | hmem
      · rw [List.length_append, hexts c List.mem_cons_self]
        rfl
      · exact ih vs (fun c' hc' => hexts c' (List.mem_cons_of_mem c hc')) col hmem

-- ── Row Accessors ────────────────────────────────────────────────────────────

/-- Extract the base row at index `i` (returning `default` if out of bounds). -/
def BaseColumns.rowAt (b : BaseColumns) (i : Nat) : BaseRow where
  tag := b.tag[i]?.getD 0
  atomType := b.atomType[i]?.getD 0
  originIndex := b.originIndex[i]?.getD 0
  isGhost := b.isGhost[i]?.getD false
  pos := b.pos[i]?.getD default
  vel := b.vel[i]?.getD default
  force := b.force[i]?.getD default
  cutoffRadius := b.cutoffRadius[i]?.getD 0
  mass := b.mass[i]?.getD 0
  invMass := b.invMass[i]?.getD 0
  image := b.image[i]?.getD default

/-- Extract the full coupled particle row (base fields + all extension column entries)
    at index `i` (with proof `hi : i < s.nlocal + s.nghost` and `s.WellFormed`). -/
def ParticleStore.rowAt {ExtVal : Type u} (s : ParticleStore ExtVal) (i : Nat) :
    ParticleRow ExtVal where
  base := s.base.rowAt i
  exts := s.extensions.filterMap (fun col => col[i]?)

/-- Ordered list of all local particles (`0 ..< s.nlocal`). -/
def ParticleStore.localRows {ExtVal : Type u} (s : ParticleStore ExtVal) :
    List (ParticleRow ExtVal) :=
  (List.finRange s.nlocal).map (fun i => s.rowAt i.val)

/-- Ordered list of all ghost particles (`s.nlocal ..< s.nlocal + s.nghost`). -/
def ParticleStore.ghostRows {ExtVal : Type u} (s : ParticleStore ExtVal) :
    List (ParticleRow ExtVal) :=
  (List.finRange s.nghost).map (fun j => s.rowAt (s.nlocal + j.val))

-- ── Structural Operations ────────────────────────────────────────────────────

/-- Append one base row to every core column. -/
def BaseColumns.push (b : BaseColumns) (r : BaseRow) : BaseColumns where
  tag := b.tag ++ [r.tag]
  atomType := b.atomType ++ [r.atomType]
  originIndex := b.originIndex ++ [r.originIndex]
  isGhost := b.isGhost ++ [r.isGhost]
  pos := b.pos ++ [r.pos]
  vel := b.vel ++ [r.vel]
  force := b.force ++ [r.force]
  cutoffRadius := b.cutoffRadius ++ [r.cutoffRadius]
  mass := b.mass ++ [r.mass]
  invMass := b.invMass ++ [r.invMass]
  image := b.image ++ [r.image]

/-- Swap-remove index `idx` from every core column. -/
def BaseColumns.swapRemove (b : BaseColumns) (idx : Nat) : BaseColumns where
  tag := swapRemoveCol b.tag idx
  atomType := swapRemoveCol b.atomType idx
  originIndex := swapRemoveCol b.originIndex idx
  isGhost := swapRemoveCol b.isGhost idx
  pos := swapRemoveCol b.pos idx
  vel := swapRemoveCol b.vel idx
  force := swapRemoveCol b.force idx
  cutoffRadius := swapRemoveCol b.cutoffRadius idx
  mass := swapRemoveCol b.mass idx
  invMass := swapRemoveCol b.invMass idx
  image := swapRemoveCol b.image idx

/-- Truncate every core column to `n` rows. -/
def BaseColumns.truncate (b : BaseColumns) (n : Nat) : BaseColumns where
  tag := b.tag.take n
  atomType := b.atomType.take n
  originIndex := b.originIndex.take n
  isGhost := b.isGhost.take n
  pos := b.pos.take n
  vel := b.vel.take n
  force := b.force.take n
  cutoffRadius := b.cutoffRadius.take n
  mass := b.mass.take n
  invMass := b.invMass.take n
  image := b.image.take n

/-- Permute prefix `0 ..< n` of every core column using `f`. -/
def BaseColumns.permutePrefix (b : BaseColumns) (n : Nat) (f : Fin n → Fin n) : BaseColumns where
  tag := SoilProof.ParticleStore.permutePrefix b.tag n f
  atomType := SoilProof.ParticleStore.permutePrefix b.atomType n f
  originIndex := SoilProof.ParticleStore.permutePrefix b.originIndex n f
  isGhost := SoilProof.ParticleStore.permutePrefix b.isGhost n f
  pos := SoilProof.ParticleStore.permutePrefix b.pos n f
  vel := SoilProof.ParticleStore.permutePrefix b.vel n f
  force := SoilProof.ParticleStore.permutePrefix b.force n f
  cutoffRadius := SoilProof.ParticleStore.permutePrefix b.cutoffRadius n f
  mass := SoilProof.ParticleStore.permutePrefix b.mass n f
  invMass := SoilProof.ParticleStore.permutePrefix b.invMass n f
  image := SoilProof.ParticleStore.permutePrefix b.image n f

/-- (1a) Append a locally owned particle (matching `push_default_local` / `append_migrant`).
    Requires `nghost = 0`, `row.isGhost = false`, and one value per registered extension. -/
def pushLocal {ExtVal : Type u} (s : ParticleStore ExtVal) (row : BaseRow)
    (extVals : List ExtVal) : ParticleStore ExtVal where
  base := s.base.push row
  extensions := pushExtCols s.extensions extVals
  nlocal := s.nlocal + 1
  nghost := s.nghost

/-- (1b) Swap-remove a locally owned particle at `idx` (matching `ParticleStore::swap_remove`).
    Requires `nghost = 0` and `idx < nlocal`. -/
def swapRemoveLocal {ExtVal : Type u} (s : ParticleStore ExtVal) (idx : Nat) :
    ParticleStore ExtVal where
  base := s.base.swapRemove idx
  extensions := s.extensions.map (fun col => swapRemoveCol col idx)
  nlocal := s.nlocal - 1
  nghost := s.nghost

/-- (1c) Append a ghost particle to the ghost suffix (matching `ParticleStore::append_ghost`).
    Requires `row.isGhost = true` and one value per registered extension. -/
def pushGhost {ExtVal : Type u} (s : ParticleStore ExtVal) (row : BaseRow)
    (extVals : List ExtVal) : ParticleStore ExtVal where
  base := s.base.push row
  extensions := pushExtCols s.extensions extVals
  nlocal := s.nlocal
  nghost := s.nghost + 1

/-- (1d) Drop the ghost suffix from all core and extension columns
    (matching `ParticleStore::discard_ghosts`). -/
def removeGhosts {ExtVal : Type u} (s : ParticleStore ExtVal) : ParticleStore ExtVal where
  base := s.base.truncate s.nlocal
  extensions := s.extensions.map (List.take s.nlocal)
  nlocal := s.nlocal
  nghost := 0

/-- (1e) Permute local particles `0 ..< nlocal` by a bijection `π : Bijection s.nlocal`,
    leaving ghost indices `nlocal ..< nlocal + nghost` untouched
    (matching `ParticleStore::apply_permutation`). -/
def permuteLocals {ExtVal : Type u} (s : ParticleStore ExtVal) (π : Bijection s.nlocal) :
    ParticleStore ExtVal where
  base := s.base.permutePrefix s.nlocal π.toFun
  extensions := s.extensions.map (fun col => permutePrefix col s.nlocal π.toFun)
  nlocal := s.nlocal
  nghost := s.nghost

/-- (1f) Replace the store atomically from decoded restart rows and extension buffers
    (matching `ParticleStore::replace_from_restart_rows` / `Atom::from_local_rows`). -/
def replaceFromRestartRows {ExtVal : Type u} (s : ParticleStore ExtVal)
    (rows : LocalAtomRows) (invMassFn : Int → Int) (extRows : List (List ExtVal)) :
    Except ParticleStoreError (ParticleStore ExtVal) :=
  let n := rows.tag.length
  if rows.atomType.length == n &&
     rows.pos.length == n &&
     rows.vel.length == n &&
     rows.force.length == n &&
     rows.mass.length == n &&
     rows.cutoffRadius.length == n then
    if extRows.length == s.extensions.length && extRows.all (fun col => col.length == n) then
      .ok {
        base := {
          tag := rows.tag
          atomType := rows.atomType
          originIndex := List.replicate n 0
          isGhost := List.replicate n false
          pos := rows.pos
          vel := rows.vel
          force := rows.force
          cutoffRadius := rows.cutoffRadius
          mass := rows.mass
          invMass := rows.mass.map invMassFn
          image := List.replicate n ⟨0, 0, 0⟩
        }
        extensions := extRows
        nlocal := n
        nghost := 0
      }
    else
      .error .malformedExtensionRecord
  else
    .error .invalidStructuralOperation

-- ── Requirement (1): Invariant Preservation Theorems ─────────────────────────

theorem pushLocal_wellFormed {ExtVal : Type u} (s : ParticleStore ExtVal) (row : BaseRow)
    (extVals : List ExtVal)
    (hwf : s.WellFormed)
    (hng : s.nghost = 0)
    (hlocal : row.isGhost = false)
    (_hext : extVals.length = s.extensions.length) :
    (pushLocal s row extVals).WellFormed := by
  have hb := hwf.base_len
  refine ⟨?_, ?_, ?_, ?_⟩
  · refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
      simp [pushLocal, BaseColumns.push, hb.tag_len, hb.atomType_len, hb.originIndex_len,
        hb.isGhost_len, hb.pos_len, hb.vel_len, hb.force_len, hb.cutoffRadius_len,
        hb.mass_len, hb.invMass_len, hb.image_len, Nat.add_right_comm]
  · intro col hcol
    have hlen := mem_pushExtCols_len s.extensions extVals (s.nlocal + s.nghost) hwf.ext_len col hcol
    simpa [pushLocal, Nat.add_right_comm] using hlen
  · intro i hi
    simp only [pushLocal, BaseColumns.push] at hi ⊢
    have hlen : s.base.isGhost.length = s.nlocal := by rw [hb.isGhost_len, hng, Nat.add_zero]
    by_cases hlt : i < s.nlocal
    · rw [List.getElem_append_left (by omega)]
      exact hwf.local_partition i hlt
    · have heq : i = s.nlocal := by omega
      rw [List.getElem_append_right (by omega)]
      have hidx : i - s.base.isGhost.length = 0 := by omega
      simp [hidx, hlocal]
  · intro i hge hi
    simp only [pushLocal, hng, Nat.add_zero] at hge hi
    omega

theorem swapRemoveLocal_wellFormed {ExtVal : Type u} (s : ParticleStore ExtVal) (idx : Nat)
    (hwf : s.WellFormed)
    (hng : s.nghost = 0)
    (hidx : idx < s.nlocal) :
    (swapRemoveLocal s idx).WellFormed := by
  have hb := hwf.base_len
  have htot : s.nlocal + s.nghost = s.nlocal := by omega
  have hsub : s.nlocal - 1 + s.nghost = s.nlocal - 1 := by omega
  refine ⟨?_, ?_, ?_, ?_⟩
  · refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
      simp [swapRemoveLocal, BaseColumns.swapRemove, swapRemoveCol_length,
        hb.tag_len, hb.atomType_len, hb.originIndex_len, hb.isGhost_len,
        hb.pos_len, hb.vel_len, hb.force_len, hb.cutoffRadius_len,
        hb.mass_len, hb.invMass_len, hb.image_len, htot, hsub, hidx]
  · intro col hcol
    simp only [swapRemoveLocal, List.mem_map] at hcol ⊢
    rcases hcol with ⟨orig, horig, rfl⟩
    have hlen : orig.length = s.nlocal := by rw [hwf.ext_len orig horig, htot]
    rw [swapRemoveCol_length orig idx (by omega), hlen, hsub]
  · intro i hi
    simp only [swapRemoveLocal, BaseColumns.swapRemove] at hi ⊢
    have hlen : s.base.isGhost.length = s.nlocal := by rw [hb.isGhost_len, htot]
    have hidx' : idx < s.base.isGhost.length := by omega
    rw [swapRemoveCol_getElem s.base.isGhost idx hidx' i]
    split
    · have hlast : s.base.isGhost.length - 1 < s.nlocal := by omega
      exact hwf.local_partition (s.base.isGhost.length - 1) hlast
    · exact hwf.local_partition i (by omega)
  · intro i hge hi
    simp only [swapRemoveLocal, hng, Nat.add_zero] at hge hi
    omega

theorem pushGhost_wellFormed {ExtVal : Type u} (s : ParticleStore ExtVal) (row : BaseRow)
    (extVals : List ExtVal)
    (hwf : s.WellFormed)
    (hghost : row.isGhost = true)
    (_hext : extVals.length = s.extensions.length) :
    (pushGhost s row extVals).WellFormed := by
  have hb := hwf.base_len
  refine ⟨?_, ?_, ?_, ?_⟩
  · refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
      simp [pushGhost, BaseColumns.push, hb.tag_len, hb.atomType_len, hb.originIndex_len,
        hb.isGhost_len, hb.pos_len, hb.vel_len, hb.force_len, hb.cutoffRadius_len,
        hb.mass_len, hb.invMass_len, hb.image_len, Nat.add_assoc]
  · intro col hcol
    have hlen := mem_pushExtCols_len s.extensions extVals (s.nlocal + s.nghost) hwf.ext_len col hcol
    simpa [pushGhost, Nat.add_assoc] using hlen
  · intro i hi
    simp only [pushGhost, BaseColumns.push] at hi ⊢
    rw [List.getElem_append_left (by rw [hb.isGhost_len]; omega)]
    exact hwf.local_partition i hi
  · intro i hge hi
    simp only [pushGhost, BaseColumns.push] at hge hi ⊢
    by_cases hlt : i < s.nlocal + s.nghost
    · rw [List.getElem_append_left (by rw [hb.isGhost_len]; exact hlt)]
      exact hwf.ghost_partition i hge hlt
    · rw [List.getElem_append_right (by rw [hb.isGhost_len]; omega)]
      have hidx : i - s.base.isGhost.length = 0 := by rw [hb.isGhost_len]; omega
      simp [hidx, hghost]

theorem removeGhosts_wellFormed {ExtVal : Type u} (s : ParticleStore ExtVal)
    (hwf : s.WellFormed) :
    (removeGhosts s).WellFormed := by
  have hb := hwf.base_len
  refine ⟨?_, ?_, ?_, ?_⟩
  · refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
      simp [removeGhosts, BaseColumns.truncate, hb.tag_len, hb.atomType_len, hb.originIndex_len,
        hb.isGhost_len, hb.pos_len, hb.vel_len, hb.force_len, hb.cutoffRadius_len,
        hb.mass_len, hb.invMass_len, hb.image_len]
  · intro col hcol
    simp only [removeGhosts, List.mem_map] at hcol ⊢
    rcases hcol with ⟨orig, horig, rfl⟩
    simp [hwf.ext_len orig horig]
  · intro i hi
    simp only [removeGhosts, BaseColumns.truncate, List.getElem_take] at hi ⊢
    exact hwf.local_partition i hi
  · intro i hge hi
    simp only [removeGhosts, Nat.add_zero] at hge hi
    omega

theorem removeGhosts_nghost_zero {ExtVal : Type u} (s : ParticleStore ExtVal) :
    (removeGhosts s).nghost = 0 := rfl

theorem permuteLocals_wellFormed {ExtVal : Type u} (s : ParticleStore ExtVal)
    (π : Bijection s.nlocal) (hwf : s.WellFormed) :
    (permuteLocals s π).WellFormed := by
  have hb := hwf.base_len
  have hle : s.nlocal ≤ s.base.isGhost.length := by rw [hb.isGhost_len]; exact Nat.le_add_right _ _
  refine ⟨?_, ?_, ?_, ?_⟩
  · refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
      simp [permuteLocals, BaseColumns.permutePrefix, permutePrefix_length,
        hb.tag_len, hb.atomType_len, hb.originIndex_len, hb.isGhost_len,
        hb.pos_len, hb.vel_len, hb.force_len, hb.cutoffRadius_len,
        hb.mass_len, hb.invMass_len, hb.image_len]
  · intro col hcol
    simp only [permuteLocals, List.mem_map] at hcol ⊢
    rcases hcol with ⟨orig, horig, rfl⟩
    rw [permutePrefix_length, hwf.ext_len orig horig]
  · intro i hi
    simp only [permuteLocals, BaseColumns.permutePrefix] at hi ⊢
    rw [permutePrefix_getElem_lt s.base.isGhost s.nlocal π.toFun hle i hi]
    exact hwf.local_partition (π.toFun ⟨i, hi⟩).val (π.toFun ⟨i, hi⟩).isLt
  · intro i hge hi
    simp only [permuteLocals, BaseColumns.permutePrefix] at hge hi ⊢
    rw [permutePrefix_getElem_ge s.base.isGhost s.nlocal π.toFun hle i hge (by rw [hb.isGhost_len]; exact hi)]
    exact hwf.ghost_partition i hge hi

theorem replaceFromRestartRows_wellFormed {ExtVal : Type u} (s s' : ParticleStore ExtVal)
    (rows : LocalAtomRows) (invMassFn : Int → Int) (extRows : List (List ExtVal))
    (hok : replaceFromRestartRows s rows invMassFn extRows = .ok s') :
    s'.WellFormed := by
  unfold replaceFromRestartRows at hok
  dsimp only at hok
  split at hok
  · rename_i hcore
    split at hok
    · rename_i hext
      cases hok
      simp only [Bool.and_eq_true, beq_iff_eq, List.all_eq_true] at hcore hext
      rcases hcore with ⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩
      rcases hext with ⟨_, hextlen⟩
      refine ⟨?_, ?_, ?_, ?_⟩
      · refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
          simp [h1, h2, h3, h4, h5, h6]
      · intro col hcol
        simpa using hextlen col hcol
      · intro i hi
        simp
      · intro i hge hi
        simp only [Nat.add_zero] at hge hi
        omega
    · cases hok
  · cases hok

theorem replaceFromRestartRows_nghost_zero {ExtVal : Type u} (s s' : ParticleStore ExtVal)
    (rows : LocalAtomRows) (invMassFn : Int → Int) (extRows : List (List ExtVal))
    (hok : replaceFromRestartRows s rows invMassFn extRows = .ok s') :
    s'.nghost = 0 := by
  unfold replaceFromRestartRows at hok
  dsimp only at hok
  split at hok
  · split at hok
    · cases hok; rfl
    · cases hok
  · cases hok

theorem pushLocal_extensions_length {ExtVal : Type u} (s : ParticleStore ExtVal) (row : BaseRow)
    (extVals : List ExtVal) (hext : extVals.length = s.extensions.length) :
    (pushLocal s row extVals).extensions.length = s.extensions.length :=
  pushExtCols_length s.extensions extVals hext

theorem swapRemoveLocal_extensions_length {ExtVal : Type u} (s : ParticleStore ExtVal) (idx : Nat) :
    (swapRemoveLocal s idx).extensions.length = s.extensions.length := by
  simp [swapRemoveLocal]

theorem pushGhost_extensions_length {ExtVal : Type u} (s : ParticleStore ExtVal) (row : BaseRow)
    (extVals : List ExtVal) (hext : extVals.length = s.extensions.length) :
    (pushGhost s row extVals).extensions.length = s.extensions.length :=
  pushExtCols_length s.extensions extVals hext

theorem removeGhosts_extensions_length {ExtVal : Type u} (s : ParticleStore ExtVal) :
    (removeGhosts s).extensions.length = s.extensions.length := by
  simp [removeGhosts]

theorem permuteLocals_extensions_length {ExtVal : Type u} (s : ParticleStore ExtVal)
    (π : Bijection s.nlocal) :
    (permuteLocals s π).extensions.length = s.extensions.length := by
  simp [permuteLocals]

theorem replaceFromRestartRows_extensions_length {ExtVal : Type u} (s s' : ParticleStore ExtVal)
    (rows : LocalAtomRows) (invMassFn : Int → Int) (extRows : List (List ExtVal))
    (hok : replaceFromRestartRows s rows invMassFn extRows = .ok s') :
    s'.extensions.length = s.extensions.length := by
  unfold replaceFromRestartRows at hok
  dsimp only at hok
  split at hok
  · split at hok
    · rename_i hext
      cases hok
      simp only [Bool.and_eq_true, beq_iff_eq] at hext
      exact hext.1
    · cases hok
  · cases hok

-- ── Requirement (2): Permutation Semantics ───────────────────────────────────

/-- A bijection on `Fin n` permutes `List.finRange n`. -/
theorem finRange_map_bijection_perm {n : Nat} (π : Bijection n) :
    ((List.finRange n).map π.toFun).Perm (List.finRange n) := by
  have hnd1 : ((List.finRange n).map π.toFun).Nodup :=
    (List.nodup_finRange n).map π.toFun (fun _ _ hne h => hne (π.injective h))
  have hnd2 : (List.finRange n).Nodup := List.nodup_finRange n
  rw [List.perm_ext_iff_of_nodup hnd1 hnd2]
  intro x
  simp only [List.mem_map, List.mem_finRange, iff_true]
  exact ⟨π.invFun x, trivial, π.right_inv x⟩

/-- Helper: `getElem?` on `permutePrefix` for an index `i < n ≤ xs.length`. -/
theorem permutePrefix_getElem?_lt {α : Type u} (xs : List α) (n : Nat) (f : Fin n → Fin n)
    (hn : n ≤ xs.length) (i : Nat) (hi : i < n) :
    (permutePrefix xs n f)[i]? = xs[(f ⟨i, hi⟩).val]? := by
  have h1 : i < (permutePrefix xs n f).length := by
    rw [permutePrefix_length]; exact Nat.lt_of_lt_of_le hi hn
  have h2 : (f ⟨i, hi⟩).val < xs.length := Nat.lt_of_lt_of_le (f ⟨i, hi⟩).isLt hn
  rw [List.getElem?_eq_getElem h1, List.getElem?_eq_getElem h2,
      permutePrefix_getElem_lt xs n f hn i hi]

/-- Helper: `getElem?` on `permutePrefix` for an index `n ≤ i < xs.length`. -/
theorem permutePrefix_getElem?_ge {α : Type u} (xs : List α) (n : Nat) (f : Fin n → Fin n)
    (hn : n ≤ xs.length) (i : Nat) (hge : n ≤ i) (hi : i < xs.length) :
    (permutePrefix xs n f)[i]? = xs[i]? := by
  have h1 : i < (permutePrefix xs n f).length := by
    rw [permutePrefix_length]; exact hi
  rw [List.getElem?_eq_getElem h1, List.getElem?_eq_getElem hi,
      permutePrefix_getElem_ge xs n f hn i hge hi]

/-- Helper: `rowAt` after `permuteLocals` at a local index `i < nlocal` equals
    the pre-permutation row at `π.toFun ⟨i, hi⟩`. -/
theorem permuteLocals_rowAt_local {ExtVal : Type u} (s : ParticleStore ExtVal)
    (π : Bijection s.nlocal) (hwf : s.WellFormed) (i : Nat) (hi : i < s.nlocal) :
    (permuteLocals s π).rowAt i = s.rowAt (π.toFun ⟨i, hi⟩).val := by
  have hb := hwf.base_len
  have hle : s.nlocal ≤ s.nlocal + s.nghost := Nat.le_add_right _ _
  have hbase : (permuteLocals s π).base.rowAt i = s.base.rowAt (π.toFun ⟨i, hi⟩).val := by
    simp only [permuteLocals, BaseColumns.permutePrefix, BaseColumns.rowAt]
    rw [permutePrefix_getElem?_lt s.base.tag s.nlocal π.toFun (by rw [hb.tag_len]; exact hle) i hi,
        permutePrefix_getElem?_lt s.base.atomType s.nlocal π.toFun (by rw [hb.atomType_len]; exact hle) i hi,
        permutePrefix_getElem?_lt s.base.originIndex s.nlocal π.toFun (by rw [hb.originIndex_len]; exact hle) i hi,
        permutePrefix_getElem?_lt s.base.isGhost s.nlocal π.toFun (by rw [hb.isGhost_len]; exact hle) i hi,
        permutePrefix_getElem?_lt s.base.pos s.nlocal π.toFun (by rw [hb.pos_len]; exact hle) i hi,
        permutePrefix_getElem?_lt s.base.vel s.nlocal π.toFun (by rw [hb.vel_len]; exact hle) i hi,
        permutePrefix_getElem?_lt s.base.force s.nlocal π.toFun (by rw [hb.force_len]; exact hle) i hi,
        permutePrefix_getElem?_lt s.base.cutoffRadius s.nlocal π.toFun (by rw [hb.cutoffRadius_len]; exact hle) i hi,
        permutePrefix_getElem?_lt s.base.mass s.nlocal π.toFun (by rw [hb.mass_len]; exact hle) i hi,
        permutePrefix_getElem?_lt s.base.invMass s.nlocal π.toFun (by rw [hb.invMass_len]; exact hle) i hi,
        permutePrefix_getElem?_lt s.base.image s.nlocal π.toFun (by rw [hb.image_len]; exact hle) i hi]
  have hexts : (permuteLocals s π).extensions.filterMap (fun col => col[i]?) =
      s.extensions.filterMap (fun col => col[(π.toFun ⟨i, hi⟩).val]?) := by
    simp only [permuteLocals, List.filterMap_map]
    have hexts_len := hwf.ext_len
    generalize s.extensions = exts at hexts_len ⊢
    induction exts with
    | nil => rfl
    | cons c cs ih =>
      have hc : s.nlocal ≤ c.length := by
        rw [hexts_len c List.mem_cons_self]; exact hle
      have hcs : ∀ col ∈ cs, col.length = s.nlocal + s.nghost :=
        fun col hcol => hexts_len col (List.mem_cons_of_mem c hcol)
      simp only [List.filterMap_cons, Function.comp_apply,
        permutePrefix_getElem?_lt c s.nlocal π.toFun hc i hi]
      cases c[(π.toFun ⟨i, hi⟩).val]? with
      | none => exact ih hcs
      | some v => exact congrArg (v :: ·) (ih hcs)
  unfold ParticleStore.rowAt
  rw [hbase, hexts]

/-- (2a) `permuteLocals` preserves the multiset (`List.Perm`) of all coupled local particles
    (every base column and every extension column together). -/
theorem permuteLocals_localRows_perm {ExtVal : Type u} (s : ParticleStore ExtVal)
    (π : Bijection s.nlocal) (hwf : s.WellFormed) :
    (permuteLocals s π).localRows.Perm s.localRows := by
  have heq : (permuteLocals s π).localRows =
      ((List.finRange s.nlocal).map π.toFun).map (fun j => s.rowAt j.val) := by
    unfold ParticleStore.localRows
    rw [List.map_map]
    apply List.map_congr_left
    intro i _
    exact permuteLocals_rowAt_local s π hwf i.val i.isLt
  rw [heq]
  exact (finRange_map_bijection_perm π).map (fun j => s.rowAt j.val)

/-- (2b) `permuteLocals` leaves every ghost index `nlocal ≤ i < nlocal + nghost` untouched
    in all base and extension columns. -/
theorem permuteLocals_rowAt_ghost {ExtVal : Type u} (s : ParticleStore ExtVal)
    (π : Bijection s.nlocal) (hwf : s.WellFormed)
    (i : Nat) (hge : s.nlocal ≤ i) (hi : i < s.nlocal + s.nghost) :
    (permuteLocals s π).rowAt i = s.rowAt i := by
  have hb := hwf.base_len
  have hle : s.nlocal ≤ s.nlocal + s.nghost := Nat.le_add_right _ _
  have hbase : (permuteLocals s π).base.rowAt i = s.base.rowAt i := by
    simp only [permuteLocals, BaseColumns.permutePrefix, BaseColumns.rowAt]
    rw [permutePrefix_getElem?_ge s.base.tag s.nlocal π.toFun (by rw [hb.tag_len]; exact hle) i hge (by rw [hb.tag_len]; exact hi),
        permutePrefix_getElem?_ge s.base.atomType s.nlocal π.toFun (by rw [hb.atomType_len]; exact hle) i hge (by rw [hb.atomType_len]; exact hi),
        permutePrefix_getElem?_ge s.base.originIndex s.nlocal π.toFun (by rw [hb.originIndex_len]; exact hle) i hge (by rw [hb.originIndex_len]; exact hi),
        permutePrefix_getElem?_ge s.base.isGhost s.nlocal π.toFun (by rw [hb.isGhost_len]; exact hle) i hge (by rw [hb.isGhost_len]; exact hi),
        permutePrefix_getElem?_ge s.base.pos s.nlocal π.toFun (by rw [hb.pos_len]; exact hle) i hge (by rw [hb.pos_len]; exact hi),
        permutePrefix_getElem?_ge s.base.vel s.nlocal π.toFun (by rw [hb.vel_len]; exact hle) i hge (by rw [hb.vel_len]; exact hi),
        permutePrefix_getElem?_ge s.base.force s.nlocal π.toFun (by rw [hb.force_len]; exact hle) i hge (by rw [hb.force_len]; exact hi),
        permutePrefix_getElem?_ge s.base.cutoffRadius s.nlocal π.toFun (by rw [hb.cutoffRadius_len]; exact hle) i hge (by rw [hb.cutoffRadius_len]; exact hi),
        permutePrefix_getElem?_ge s.base.mass s.nlocal π.toFun (by rw [hb.mass_len]; exact hle) i hge (by rw [hb.mass_len]; exact hi),
        permutePrefix_getElem?_ge s.base.invMass s.nlocal π.toFun (by rw [hb.invMass_len]; exact hle) i hge (by rw [hb.invMass_len]; exact hi),
        permutePrefix_getElem?_ge s.base.image s.nlocal π.toFun (by rw [hb.image_len]; exact hle) i hge (by rw [hb.image_len]; exact hi)]
  have hexts : (permuteLocals s π).extensions.filterMap (fun col => col[i]?) =
      s.extensions.filterMap (fun col => col[i]?) := by
    simp only [permuteLocals, List.filterMap_map]
    have hexts_len := hwf.ext_len
    generalize s.extensions = exts at hexts_len ⊢
    induction exts with
    | nil => rfl
    | cons c cs ih =>
      have hc : c.length = s.nlocal + s.nghost := hexts_len c List.mem_cons_self
      have hcs : ∀ col ∈ cs, col.length = s.nlocal + s.nghost :=
        fun col hcol => hexts_len col (List.mem_cons_of_mem c hcol)
      simp only [List.filterMap_cons, Function.comp_apply,
        permutePrefix_getElem?_ge c s.nlocal π.toFun (by omega) i hge (by omega)]
      cases c[i]? with
      | none => exact ih hcs
      | some v => exact congrArg (v :: ·) (ih hcs)
  unfold ParticleStore.rowAt
  rw [hbase, hexts]

/-- (2c) `permuteLocals` preserves the ordered list of ghost particles identically. -/
theorem permuteLocals_ghostRows_eq {ExtVal : Type u} (s : ParticleStore ExtVal)
    (π : Bijection s.nlocal) (hwf : s.WellFormed) :
    (permuteLocals s π).ghostRows = s.ghostRows := by
  unfold ParticleStore.ghostRows
  apply List.map_congr_left
  intro j _
  exact permuteLocals_rowAt_ghost s π hwf (s.nlocal + j.val) (Nat.le_add_right _ _)
    (Nat.add_lt_add_left j.isLt s.nlocal)

/-- Bonus: `removeGhosts` preserves all local particles identically. -/
theorem removeGhosts_localRows_eq {ExtVal : Type u} (s : ParticleStore ExtVal) :
    (removeGhosts s).localRows = s.localRows := by
  unfold ParticleStore.localRows
  apply List.map_congr_left
  intro i _
  have hi : i.val < s.nlocal := i.isLt
  have hbase : (removeGhosts s).base.rowAt i.val = s.base.rowAt i.val := by
    simp only [removeGhosts, BaseColumns.truncate, BaseColumns.rowAt,
      List.getElem?_take_of_lt hi]
  have hexts : (removeGhosts s).extensions.filterMap (fun col => col[i.val]?) =
      s.extensions.filterMap (fun col => col[i.val]?) := by
    simp only [removeGhosts, List.filterMap_map]
    induction s.extensions with
    | nil => rfl
    | cons c cs ih =>
      simp only [List.filterMap_cons, Function.comp_apply, List.getElem?_take_of_lt hi]
      cases c[i.val]? with
      | none => exact ih
      | some v => exact congrArg (v :: ·) ih
  unfold ParticleStore.rowAt
  rw [hbase, hexts]

-- ── Requirement (3): Transactional Rollback Exactness ────────────────────────

/-- Decidable check of the complete `ParticleStore.WellFormed` invariant
    (matching `ParticleStore::has_valid_layout` + ownership partition). -/
def checkWellFormed {ExtVal : Type u} (s : ParticleStore ExtVal) : Bool :=
  let total := s.nlocal + s.nghost
  s.base.checkLen total &&
  s.extensions.all (fun col => col.length == total) &&
  (s.base.isGhost.take s.nlocal).all (fun g => g == false) &&
  (s.base.isGhost.drop s.nlocal).all (fun g => g == true)

theorem checkWellFormed_eq_true_iff {ExtVal : Type u} (s : ParticleStore ExtVal) :
    checkWellFormed s = true ↔ s.WellFormed := by
  unfold checkWellFormed
  simp only [Bool.and_eq_true, BaseColumns.checkLen_eq_true_iff, List.all_eq_true, beq_iff_eq]
  constructor
  · rintro ⟨⟨⟨hbase, hext⟩, hloc⟩, hgh⟩
    refine ⟨hbase, hext, ?_, ?_⟩
    · intro i hi
      have hlen : i < (s.base.isGhost.take s.nlocal).length := by
        rw [List.length_take, hbase.isGhost_len]
        omega
      have hmem : (s.base.isGhost.take s.nlocal)[i]'hlen ∈ s.base.isGhost.take s.nlocal :=
        List.getElem_mem hlen
      have := hloc _ hmem
      simpa [List.getElem_take] using this
    · intro i hge hi
      have hlen : i - s.nlocal < (s.base.isGhost.drop s.nlocal).length := by
        rw [List.length_drop, hbase.isGhost_len]
        omega
      have hmem : (s.base.isGhost.drop s.nlocal)[i - s.nlocal]'hlen ∈ s.base.isGhost.drop s.nlocal :=
        List.getElem_mem hlen
      have := hgh _ hmem
      simp only [List.getElem_drop] at this
      have hidx : s.nlocal + (i - s.nlocal) = i := by omega
      simpa [hidx] using this
  · intro hwf
    refine ⟨⟨⟨hwf.base_len, hwf.ext_len⟩, ?_⟩, ?_⟩
    · intro g hg
      rw [List.mem_iff_getElem] at hg
      rcases hg with ⟨i, hi, rfl⟩
      have hilt : i < s.nlocal := by
        rw [List.length_take] at hi; omega
      simp only [List.getElem_take]
      exact hwf.local_partition i hilt
    · intro g hg
      rw [List.mem_iff_getElem] at hg
      rcases hg with ⟨j, hj, rfl⟩
      have hjlt : s.nlocal + j < s.nlocal + s.nghost := by
        rw [List.length_drop, hwf.base_len.isGhost_len] at hj; omega
      simp only [List.getElem_drop]
      exact hwf.ghost_partition (s.nlocal + j) (Nat.le_add_right _ _) hjlt

/-- Snapshot captured before a fallible structural transaction
    (matching `self.atoms.clone()` + `self.registry.snapshot()` in `atom.rs`). -/
structure StoreSnapshot (ExtVal : Type u) where
  base : BaseColumns
  extensions : List (List ExtVal)
  nlocal : Nat
  nghost : Nat
  deriving DecidableEq, Repr

/-- Capture a pre-transaction snapshot. -/
def snapshotStore {ExtVal : Type u} (s : ParticleStore ExtVal) : StoreSnapshot ExtVal where
  base := s.base
  extensions := s.extensions
  nlocal := s.nlocal
  nghost := s.nghost

/-- Restore a `ParticleStore` from a snapshot, discarding any partially mutated state
    (matching `*self.atoms = core_before; self.registry.restore(snapshot)`). -/
def restoreStore {ExtVal : Type u} (_corrupted : ParticleStore ExtVal)
    (snap : StoreSnapshot ExtVal) : ParticleStore ExtVal where
  base := snap.base
  extensions := snap.extensions
  nlocal := snap.nlocal
  nghost := snap.nghost

theorem restoreStore_snapshotStore {ExtVal : Type u}
    (corrupted s : ParticleStore ExtVal) :
    restoreStore corrupted (snapshotStore s) = s := by
  cases s
  rfl

/-- A single fallible extension-column update (modeling an `AtomData` callback that may
    panic, over-read, corrupt rows, or return a misaligned column). -/
abbrev ExtStep (ExtVal : Type u) :=
  List ExtVal → Except ParticleStoreError (List ExtVal)

/-- Result of sequentially updating extensions `0, 1, ..., m - 1`.
    If extension `k` fails, `failedAt k partialExts err` carries the partially mutated
    extensions (`0 ..< k` already updated, `k ..` un-updated) and the error. -/
inductive ExtApplyResult (ExtVal : Type u) where
  | ok (newExts : List (List ExtVal))
  | failedAt (k : Nat) (partialExts : List (List ExtVal)) (err : ParticleStoreError)

/-- Apply fallible extension steps sequentially, accumulating updated columns and stopping
    at the first failing extension `k` (preserving the partially mutated state). -/
def applyExtStepsAux {ExtVal : Type u}
    (idx : Nat) (acc : List (List ExtVal)) :
    List (List ExtVal) → List (ExtStep ExtVal) → ExtApplyResult ExtVal
  | [], [] => .ok acc.reverse
  | col :: cols, step :: steps =>
    match step col with
    | .ok col' => applyExtStepsAux (idx + 1) (col' :: acc) cols steps
    | .error err => .failedAt idx (acc.reverse ++ col :: cols) err
  | cols, _ => .failedAt idx (acc.reverse ++ cols) .malformedExtensionRecord

/-- Run sequential fallible extension updates starting from index `0`. -/
def applyExtSteps {ExtVal : Type u}
    (exts : List (List ExtVal)) (steps : List (ExtStep ExtVal)) :
    ExtApplyResult ExtVal :=
  applyExtStepsAux 0 [] exts steps

/-- Core mutation step inside a structural transaction. -/
abbrev CoreStep :=
  BaseColumns → Nat → Nat → Except ParticleStoreError (BaseColumns × Nat × Nat)

/-- All-or-nothing structural transaction (matching `ParticleStore::structural_transaction`):
    1. Captures `snap := snapshotStore s`.
    2. Applies `coreOp` to the base columns and ownership counters.
    3. Applies `extSteps` sequentially to the extension columns (which may fail at any `k`).
    4. Validates `expectedRows` and `checkWellFormed`.
    5. On any failure (core error, mid-transaction extension `k` failure, or post-validation
       failure), rolls back via `restoreStore` to `snap`. -/
def runTransaction {ExtVal : Type u} (s : ParticleStore ExtVal)
    (expectedRows : Nat) (coreOp : CoreStep) (extSteps : List (ExtStep ExtVal)) :
    ParticleStore ExtVal × Except ParticleStoreError Unit :=
  let snap := snapshotStore s
  match coreOp s.base s.nlocal s.nghost with
  | .error err => (restoreStore s snap, .error err)
  | .ok (base', nlocal', nghost') =>
    let afterCore : ParticleStore ExtVal := {
      base := base'
      extensions := s.extensions
      nlocal := nlocal'
      nghost := nghost'
    }
    match applyExtSteps s.extensions extSteps with
    | .failedAt _ partialExts err =>
      let corrupted : ParticleStore ExtVal := { afterCore with extensions := partialExts }
      (restoreStore corrupted snap, .error err)
    | .ok exts' =>
      let candidate : ParticleStore ExtVal := { afterCore with extensions := exts' }
      if candidate.nlocal + candidate.nghost == expectedRows && checkWellFormed candidate then
        (candidate, .ok ())
      else
        (restoreStore candidate snap, .error .malformedExtensionRecord)

/-- (3a) Mid-transaction failure at extension `k`: if `applyExtSteps` fails at any extension `k`,
    `runTransaction` restores the exact pre-transaction store state. -/
theorem runTransaction_rollback_on_ext_failure {ExtVal : Type u}
    (s : ParticleStore ExtVal) (expectedRows : Nat)
    (coreOp : CoreStep) (extSteps : List (ExtStep ExtVal))
    (base' : BaseColumns) (nlocal' nghost' : Nat)
    (k : Nat) (partialExts : List (List ExtVal)) (err : ParticleStoreError)
    (hcore : coreOp s.base s.nlocal s.nghost = .ok (base', nlocal', nghost'))
    (hfail : applyExtSteps s.extensions extSteps = .failedAt k partialExts err) :
    runTransaction s expectedRows coreOp extSteps = (s, .error err) := by
  unfold runTransaction
  rw [hcore, hfail]
  simp [restoreStore_snapshotStore]

/-- (3b) Post-validation failure (e.g., an extension succeeded without erroring but produced
    misaligned row counts, like `BrokenDefaults` in `atom.rs`): `runTransaction` restores the
    exact pre-transaction store state. -/
theorem runTransaction_rollback_on_validation_failure {ExtVal : Type u}
    (s : ParticleStore ExtVal) (expectedRows : Nat)
    (coreOp : CoreStep) (extSteps : List (ExtStep ExtVal))
    (base' : BaseColumns) (nlocal' nghost' : Nat) (exts' : List (List ExtVal))
    (hcore : coreOp s.base s.nlocal s.nghost = .ok (base', nlocal', nghost'))
    (hok : applyExtSteps s.extensions extSteps = .ok exts')
    (hbad : (nlocal' + nghost' == expectedRows &&
             checkWellFormed ⟨base', exts', nlocal', nghost'⟩) = false) :
    runTransaction s expectedRows coreOp extSteps = (s, .error .malformedExtensionRecord) := by
  unfold runTransaction
  rw [hcore, hok]
  simp [hbad, restoreStore_snapshotStore]

/-- (3c) Universal rollback exactness: whenever `runTransaction` returns an error for any
    reason, the resulting store is propositionally equal to the pre-transaction store
    (`store_after = s`), and therefore preserves `WellFormed`. -/
theorem runTransaction_rollback_exact {ExtVal : Type u}
    (s : ParticleStore ExtVal) (expectedRows : Nat)
    (coreOp : CoreStep) (extSteps : List (ExtStep ExtVal))
    (err : ParticleStoreError)
    (herr : (runTransaction s expectedRows coreOp extSteps).2 = .error err) :
    (runTransaction s expectedRows coreOp extSteps).1 = s := by
  unfold runTransaction at herr ⊢
  cases hcore : coreOp s.base s.nlocal s.nghost with
  | error e =>
    simp [restoreStore_snapshotStore]
  | ok res =>
    rcases res with ⟨base', nlocal', nghost'⟩
    cases hext : applyExtSteps s.extensions extSteps with
    | failedAt k partialExts e =>
      simp [restoreStore_snapshotStore]
    | ok exts' =>
      simp only [hcore, hext] at herr ⊢
      split at herr
      · cases herr
      · split
        · contradiction
        · simp only [restoreStore_snapshotStore]

/-- (3c') Combined rollback exactness + `WellFormed` preservation on any transaction failure. -/
theorem runTransaction_rollback_exact_and_wellFormed {ExtVal : Type u}
    (s : ParticleStore ExtVal) (expectedRows : Nat)
    (coreOp : CoreStep) (extSteps : List (ExtStep ExtVal))
    (err : ParticleStoreError)
    (hwf : s.WellFormed)
    (herr : (runTransaction s expectedRows coreOp extSteps).2 = .error err) :
    (runTransaction s expectedRows coreOp extSteps).1 = s ∧
    (runTransaction s expectedRows coreOp extSteps).1.WellFormed := by
  have heq := runTransaction_rollback_exact s expectedRows coreOp extSteps err herr
  exact ⟨heq, by rw [heq]; exact hwf⟩

/-- (3d) All-or-nothing invariant preservation: for ANY `coreOp` and ANY `extSteps`
    (even hostile or partially failing ones), `runTransaction` preserves `WellFormed`. -/
theorem runTransaction_preserves_wellFormed {ExtVal : Type u}
    (s : ParticleStore ExtVal) (expectedRows : Nat)
    (coreOp : CoreStep) (extSteps : List (ExtStep ExtVal))
    (hwf : s.WellFormed) :
    (runTransaction s expectedRows coreOp extSteps).1.WellFormed := by
  unfold runTransaction
  cases hcore : coreOp s.base s.nlocal s.nghost with
  | error e =>
    simpa [restoreStore_snapshotStore] using hwf
  | ok res =>
    rcases res with ⟨base', nlocal', nghost'⟩
    cases hext : applyExtSteps s.extensions extSteps with
    | failedAt k partialExts e =>
      simpa [restoreStore_snapshotStore] using hwf
    | ok exts' =>
      simp only
      split
      · rename_i hvalid
        simp only [Bool.and_eq_true] at hvalid
        exact (checkWellFormed_eq_true_iff _).mp hvalid.2
      · simpa [restoreStore_snapshotStore] using hwf

-- ── Batch Receive Transaction (matching `append_records` in `atom.rs`) ───────

/-- A single fallible record-append step in a batch receive (`append_records`). -/
abbrev RecordStep (ExtVal : Type u) :=
  ParticleStore ExtVal → Except ParticleStoreError (ParticleStore ExtVal)

/-- Sequentially apply a batch of record-append steps, returning the partially mutated
    store if record `r` fails. -/
def applyBatchAux {ExtVal : Type u} (s : ParticleStore ExtVal) :
    List (RecordStep ExtVal) → Except (ParticleStore ExtVal × ParticleStoreError) (ParticleStore ExtVal)
  | [] => .ok s
  | step :: rest =>
    match step s with
    | .ok s' => applyBatchAux s' rest
    | .error err => .error (s, err)

/-- All-or-nothing batch transaction (matching `ParticleStore::append_records`):
    snapshots before the batch, runs each record step, validates `expectedRows` and
    `checkWellFormed`, and rolls back the entire batch on any failure. -/
def runBatchTransaction {ExtVal : Type u} (s : ParticleStore ExtVal)
    (expectedRows : Nat) (steps : List (RecordStep ExtVal)) :
    ParticleStore ExtVal × Except ParticleStoreError Unit :=
  let snap := snapshotStore s
  match applyBatchAux s steps with
  | .error (partialStore, err) => (restoreStore partialStore snap, .error err)
  | .ok candidate =>
    if candidate.nlocal + candidate.nghost == expectedRows && checkWellFormed candidate then
      (candidate, .ok ())
    else
      (restoreStore candidate snap, .error .malformedExtensionRecord)

/-- Batch rollback exactness: if any record in the batch fails or post-batch validation
    fails, the entire store is restored to its exact pre-batch state. -/
theorem runBatchTransaction_rollback_exact {ExtVal : Type u}
    (s : ParticleStore ExtVal) (expectedRows : Nat) (steps : List (RecordStep ExtVal))
    (err : ParticleStoreError)
    (herr : (runBatchTransaction s expectedRows steps).2 = .error err) :
    (runBatchTransaction s expectedRows steps).1 = s := by
  unfold runBatchTransaction at herr ⊢
  cases hbatch : applyBatchAux s steps with
  | error pair =>
    simp [restoreStore_snapshotStore]
  | ok candidate =>
    simp only [hbatch] at herr ⊢
    split at herr
    · cases herr
    · split
      · contradiction
      · simp only [restoreStore_snapshotStore]

/-- Batch transaction preserves `WellFormed` for any list of fallible record steps. -/
theorem runBatchTransaction_preserves_wellFormed {ExtVal : Type u}
    (s : ParticleStore ExtVal) (expectedRows : Nat) (steps : List (RecordStep ExtVal))
    (hwf : s.WellFormed) :
    (runBatchTransaction s expectedRows steps).1.WellFormed := by
  unfold runBatchTransaction
  cases hbatch : applyBatchAux s steps with
  | error pair =>
    simpa [restoreStore_snapshotStore] using hwf
  | ok candidate =>
    simp only
    split
    · rename_i hvalid
      simp only [Bool.and_eq_true] at hvalid
      exact (checkWellFormed_eq_true_iff _).mp hvalid.2
    · simpa [restoreStore_snapshotStore] using hwf

end SoilProof.ParticleStore
