/-!
# Formal Proof of Distributed Force Equivalence (`SoilProof.ForceEquiv`)

Machine-checked Lean 4 (pure `Init`/`Std`, zero `sorry`, zero custom axioms)
formalization of SOIL's distributed Newton's third-law force computation:

- Rust anchors:
  - `crates/soil_core/src/comm.rs`: `borders`, `forward_comm`, `forward_comm_overlap`,
    `reverse_send_force` (`reverse_send_force_impl`, `reverse_accumulate`).
  - `crates/soil_core/src/neighbor/pair_list.rs`: Newton half-list vs full-list.

- Main theorems:
  1. **Reverse-comm adjointness** (`reverseComm_eq_sum_origin`, `reverseComm_xyz_eq_sum_origin`,
     `reverseComm_adjoint`): running `reverse_comm` in reverse swap order (`Z → Y → X`)
     accumulates every ghost contribution — including multi-hop face, edge, and corner
     ghosts — back onto its exact unique owner rank and local index, and is the exact
     adjoint of `forward_comm`.
  2. **P-rank MPI == 1-rank serial force equivalence** (`mpi_newton_eq_serial`):
     for any antisymmetric pair force `F(i, j) = -F(j, i)` over an arbitrary commutative
     additive group `CommAddGroup` and any complete half-neighbor partition, the
     post-`reverse_comm` force on every owned atom equals the exact 1-rank serial
     full-pair sum `∑_{j ≠ i} F(i, j)`.
  3. **Overlap communication equivalence** (`overlap_comm_equiv`,
     `distributed_overlap_eq_sync`): splitting local atoms into interior (no ghost
     neighbors) and boundary (at least one ghost neighbor) and computing interior forces
     while `forward_comm` is in flight yields identical forces to synchronous
     `forward_comm` followed by all forces.
-/

namespace SoilProof.ForceEquiv

/-! ## Section 1: Commutative Additive Group and Exact 3-Vector Force Space -/

/-- Commutative additive group abstracting exact force spaces (e.g. `Int`, `Vec3 Int`,
    exact rationals) without requiring floating-point non-associativity axioms. -/
class CommAddGroup (F : Type u) where
  zero : F
  add : F → F → F
  neg : F → F
  add_assoc : ∀ a b c : F, add (add a b) c = add a (add b c)
  zero_add : ∀ a : F, add zero a = a
  add_zero : ∀ a : F, add a zero = a
  add_comm : ∀ a b : F, add a b = add b a
  add_left_neg : ∀ a : F, add (neg a) a = zero

section GroupLemmas

variable {F : Type u} [CommAddGroup F]

theorem add_right_neg (a : F) : CommAddGroup.add a (CommAddGroup.neg a) = CommAddGroup.zero := by
  rw [CommAddGroup.add_comm, CommAddGroup.add_left_neg]

theorem add_left_comm (a b c : F) :
    CommAddGroup.add a (CommAddGroup.add b c) = CommAddGroup.add b (CommAddGroup.add a c) := by
  rw [← CommAddGroup.add_assoc, CommAddGroup.add_comm a b, CommAddGroup.add_assoc]

theorem add_right_comm (a b c : F) :
    CommAddGroup.add (CommAddGroup.add a b) c = CommAddGroup.add (CommAddGroup.add a c) b := by
  rw [CommAddGroup.add_assoc, CommAddGroup.add_comm b c, ← CommAddGroup.add_assoc]

theorem add_add_add_comm (a b c d : F) :
    CommAddGroup.add (CommAddGroup.add a b) (CommAddGroup.add c d) =
    CommAddGroup.add (CommAddGroup.add a c) (CommAddGroup.add b d) := by
  rw [CommAddGroup.add_assoc, add_left_comm b c d, ← CommAddGroup.add_assoc]

theorem neg_zero : CommAddGroup.neg (CommAddGroup.zero : F) = CommAddGroup.zero := by
  have h := CommAddGroup.add_zero (CommAddGroup.neg (CommAddGroup.zero : F))
  rw [← h, CommAddGroup.add_left_neg]

theorem neg_add (a b : F) :
    CommAddGroup.neg (CommAddGroup.add a b) =
    CommAddGroup.add (CommAddGroup.neg a) (CommAddGroup.neg b) := by
  have h1 : CommAddGroup.add (CommAddGroup.add (CommAddGroup.neg a) (CommAddGroup.neg b))
      (CommAddGroup.add a b) = CommAddGroup.zero := by
    rw [add_add_add_comm, CommAddGroup.add_left_neg, CommAddGroup.add_left_neg, CommAddGroup.zero_add]
  calc CommAddGroup.neg (CommAddGroup.add a b)
      = CommAddGroup.add (CommAddGroup.neg (CommAddGroup.add a b)) CommAddGroup.zero :=
          (CommAddGroup.add_zero _).symm
    _ = CommAddGroup.add (CommAddGroup.neg (CommAddGroup.add a b))
          (CommAddGroup.add (CommAddGroup.add a b)
            (CommAddGroup.add (CommAddGroup.neg a) (CommAddGroup.neg b))) := by
          rw [CommAddGroup.add_comm (CommAddGroup.add a b), h1]
    _ = CommAddGroup.add (CommAddGroup.add (CommAddGroup.neg (CommAddGroup.add a b))
          (CommAddGroup.add a b))
          (CommAddGroup.add (CommAddGroup.neg a) (CommAddGroup.neg b)) := by
          rw [← CommAddGroup.add_assoc]
    _ = CommAddGroup.add (CommAddGroup.neg a) (CommAddGroup.neg b) := by
          rw [CommAddGroup.add_left_neg, CommAddGroup.zero_add]

end GroupLemmas

/-- Exact 3-component vector over any `CommAddGroup` (e.g., 3D force vectors `[fx, fy, fz]`). -/
structure Vec3 (F : Type u) where
  x : F
  y : F
  z : F
  deriving DecidableEq, Repr

instance : CommAddGroup Int where
  zero := 0
  add := (· + ·)
  neg := (- ·)
  add_assoc := Int.add_assoc
  zero_add := Int.zero_add
  add_zero := Int.add_zero
  add_comm := Int.add_comm
  add_left_neg := Int.add_left_neg

instance [CommAddGroup F] : CommAddGroup (Vec3 F) where
  zero := ⟨CommAddGroup.zero, CommAddGroup.zero, CommAddGroup.zero⟩
  add a b := ⟨CommAddGroup.add a.x b.x, CommAddGroup.add a.y b.y, CommAddGroup.add a.z b.z⟩
  neg a := ⟨CommAddGroup.neg a.x, CommAddGroup.neg a.y, CommAddGroup.neg a.z⟩
  add_assoc a b c := by
    cases a; cases b; cases c
    simp [CommAddGroup.add_assoc]
  zero_add a := by
    cases a
    simp [CommAddGroup.zero_add]
  add_zero a := by
    cases a
    simp [CommAddGroup.add_zero]
  add_comm a b := by
    cases a; cases b
    simp [CommAddGroup.add_comm]
  add_left_neg a := by
    cases a
    simp [CommAddGroup.add_left_neg]

/-! ### Finite Sums over Lists in a `CommAddGroup` -/

/-- Sum of `f x` over all `x ∈ xs` in a commutative additive group. -/
def sumList {α : Type v} {F : Type u} [CommAddGroup F] (f : α → F) : List α → F
  | [] => CommAddGroup.zero
  | x :: xs => CommAddGroup.add (f x) (sumList f xs)

section SumListLemmas

variable {α : Type v} {β : Type w} {F : Type u} [CommAddGroup F]

@[simp] theorem sumList_nil (f : α → F) : sumList f [] = CommAddGroup.zero := rfl

@[simp] theorem sumList_cons (f : α → F) (x : α) (xs : List α) :
    sumList f (x :: xs) = CommAddGroup.add (f x) (sumList f xs) := rfl

theorem sumList_append (f : α → F) (xs ys : List α) :
    sumList f (xs ++ ys) = CommAddGroup.add (sumList f xs) (sumList f ys) := by
  induction xs with
  | nil => simp [CommAddGroup.zero_add]
  | cons x xs ih => simp [ih, CommAddGroup.add_assoc]

theorem sumList_congr {f g : α → F} {xs : List α} (h : ∀ x ∈ xs, f x = g x) :
    sumList f xs = sumList g xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [sumList_cons]
    rw [h x (List.mem_cons_self ..), ih (fun y hy => h y (List.mem_cons_of_mem _ hy))]

theorem sumList_zero {f : α → F} {xs : List α} (h : ∀ x ∈ xs, f x = CommAddGroup.zero) :
    sumList f xs = CommAddGroup.zero := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [sumList_cons]
    rw [h x (List.mem_cons_self ..), ih (fun y hy => h y (List.mem_cons_of_mem _ hy)),
        CommAddGroup.zero_add]

theorem sumList_add (f g : α → F) (xs : List α) :
    sumList (fun x => CommAddGroup.add (f x) (g x)) xs =
    CommAddGroup.add (sumList f xs) (sumList g xs) := by
  induction xs with
  | nil => simp [CommAddGroup.zero_add]
  | cons x xs ih =>
    simp only [sumList_cons, ih]
    exact add_add_add_comm (f x) (g x) (sumList f xs) (sumList g xs)

theorem sumList_neg (f : α → F) (xs : List α) :
    sumList (fun x => CommAddGroup.neg (f x)) xs = CommAddGroup.neg (sumList f xs) := by
  induction xs with
  | nil => exact neg_zero.symm
  | cons x xs ih =>
    simp only [sumList_cons, ih, neg_add]

theorem sumList_map (f : β → F) (g : α → β) (xs : List α) :
    sumList f (xs.map g) = sumList (fun x => f (g x)) xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [ih]

theorem sumList_flatMap (f : β → F) (g : α → List β) (xs : List α) :
    sumList f (xs.flatMap g) = sumList (fun x => sumList f (g x)) xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [List.flatMap_cons, sumList_append, ih]

theorem sumList_swap (f : α → β → F) (xs : List α) (ys : List β) :
    sumList (fun x => sumList (fun y => f x y) ys) xs =
    sumList (fun y => sumList (fun x => f x y) xs) ys := by
  induction xs with
  | nil =>
    simp only [sumList_nil]
    symm
    exact sumList_zero (fun _ _ => rfl)
  | cons x xs ih =>
    simp only [sumList_cons, ih]
    rw [← sumList_add]

theorem sumList_perm {f : α → F} {xs ys : List α} (h : xs.Perm ys) :
    sumList f xs = sumList f ys := by
  induction h with
  | nil => rfl
  | cons x _ ih => simp [ih]
  | swap x y l =>
    simp only [sumList_cons]
    exact add_left_comm (f y) (f x) (sumList f l)
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

theorem sumList_reverse (f : α → F) (xs : List α) :
    sumList f xs.reverse = sumList f xs :=
  sumList_perm (List.reverse_perm xs)

theorem sumList_filter_add_filter_not (f : α → F) (p : α → Bool) (xs : List α) :
    CommAddGroup.add (sumList f (xs.filter p)) (sumList f (xs.filter (fun x => !p x))) =
    sumList f xs := by
  induction xs with
  | nil => simp [CommAddGroup.zero_add]
  | cons x xs ih =>
    cases hp : p x
    · simp only [List.filter_cons, hp, Bool.not_false, Bool.false_eq_true, ↓reduceIte,
        sumList_cons]
      rw [add_left_comm, ih]
    · simp only [List.filter_cons, hp, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
        sumList_cons]
      rw [CommAddGroup.add_assoc, ih]

theorem sumList_filter_eq_sumList_ite (f : α → F) (p : α → Bool) (xs : List α) :
    sumList f (xs.filter p) =
    sumList (fun x => if p x then f x else CommAddGroup.zero) xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    cases hp : p x
    · simp [hp, ih, CommAddGroup.zero_add]
    · simp [hp, ih]

theorem sumList_ite_eq_of_mem [DecidableEq α] (f : α → F) {xs : List α}
    (hnd : xs.Nodup) {a : α} (ha : a ∈ xs) :
    sumList (fun x => if x == a then f x else CommAddGroup.zero) xs = f a := by
  induction xs with
  | nil => cases ha
  | cons x xs ih =>
    rw [List.nodup_cons] at hnd
    rcases hnd with ⟨hx_not_mem, hnd_xs⟩
    simp only [sumList_cons]
    rcases List.mem_cons.mp ha with rfl | ha_xs
    · simp only [beq_self_eq_true, ↓reduceIte]
      have hrest : sumList (fun y => if y == a then f y else CommAddGroup.zero) xs =
          CommAddGroup.zero := by
        apply sumList_zero
        intro y hy
        have hne : y ≠ a := fun h => hx_not_mem (h ▸ hy)
        simp [hne]
      rw [hrest, CommAddGroup.add_zero]
    · have hne : x ≠ a := fun h => hx_not_mem (h ▸ ha_xs)
      simp only [beq_eq_false_iff_ne.mpr hne, Bool.false_eq_true, ↓reduceIte,
        CommAddGroup.zero_add]
      exact ih hnd_xs ha_xs

theorem sumList_ite_eq_of_not_mem [DecidableEq α] (f : α → F) {xs : List α}
    {a : α} (ha : a ∉ xs) :
    sumList (fun x => if x == a then f x else CommAddGroup.zero) xs = CommAddGroup.zero := by
  apply sumList_zero
  intro y hy
  have hne : y ≠ a := fun h => ha (h ▸ hy)
  simp [hne]

/-- Two `Nodup` lists with the same membership are permutations of each other. -/
theorem perm_of_nodup_mem_iff {xs ys : List α} (hxs : xs.Nodup) (hys : ys.Nodup)
    (hiff : ∀ a, a ∈ xs ↔ a ∈ ys) : xs.Perm ys := by
  exact (List.perm_ext_iff_of_nodup hxs hys).mpr hiff

/-- If `xs ⊆ ys` (both `Nodup`) and `f` vanishes on `ys \ xs`, then `sumList f xs = sumList f ys`. -/
theorem sumList_subset_eq [DecidableEq α] {f : α → F} {xs ys : List α}
    (hxs : xs.Nodup) (hys : ys.Nodup)
    (hsub : ∀ x ∈ xs, x ∈ ys)
    (hzero : ∀ y ∈ ys, y ∉ xs → f y = CommAddGroup.zero) :
    sumList f xs = sumList f ys := by
  have hsplit := sumList_filter_add_filter_not f (fun y => decide (y ∈ xs)) ys
  have hrest : sumList f (ys.filter (fun y => !decide (y ∈ xs))) = CommAddGroup.zero := by
    apply sumList_zero
    intro y hy
    rw [List.mem_filter] at hy
    have hnot : y ∉ xs := by simpa using hy.2
    exact hzero y hy.1 hnot
  rw [hrest, CommAddGroup.add_zero] at hsplit
  rw [← hsplit]
  apply sumList_perm
  apply perm_of_nodup_mem_iff hxs (hys.filter _)
  intro a
  simp only [List.mem_filter, decide_eq_true_eq]
  exact ⟨fun ha => ⟨hsub a ha, ha⟩, fun h => h.2⟩

end SumListLemmas

/-! ## Section 2: Distributed Ghost Borders (`X → Y → Z`) and Reverse-Comm Adjointness -/

/-- A particle slot identified by its MPI rank and rank-local array index. -/
structure Slot where
  rank : Nat
  idx : Nat
  deriving DecidableEq, Repr

/-- A single ghost-creation link recorded during `borders`: ghost slot `dst`
    was copied from slot `src` (which may be an owned atom or an earlier-stage ghost). -/
structure SwapLink where
  src : Slot
  dst : Slot
  deriving DecidableEq, Repr

/-- One border-communication stage (e.g. one swap or a `(dim, need)` lo/hi pair). -/
structure GhostStage where
  links : List SwapLink
  deriving Repr

/-- Mirror of `SwapData` in `crates/soil_core/src/comm.rs`: a single directional swap
    on a rank, recording the local indices sent to `toProc` and the contiguous ghost
    range `[recvStart, recvStart + recvCount)` received from `fromProc`. -/
structure SwapData where
  rank : Nat
  sendIndices : List Nat
  recvStart : Nat
  recvCount : Nat
  toProc : Option Nat
  fromProc : Option Nat
  deriving DecidableEq, Repr

/-- Convert a paired sender/receiver `SwapData` transfer into explicit `SwapLink`s:
    the `k`-th received ghost `(recvRank, recvStart + k)` originates from
    `(sendRank, sendIndices[k])`. -/
def swapTransferLinks (sendRank recvRank : Nat) (sendIndices : List Nat)
    (recvStart : Nat) : List SwapLink :=
  (sendIndices.zipIdx).map fun (srcIdx, k) =>
    { src := ⟨sendRank, srcIdx⟩, dst := ⟨recvRank, recvStart + k⟩ }

/-- All slots present after running `stages` starting from owned slots `base`. -/
def slotsAfter (base : List Slot) : List GhostStage → List Slot
  | [] => base
  | st :: rest => slotsAfter (base ++ st.links.map SwapLink.dst) rest

/-- Well-formedness of a sequence of forward border stages:
    each stage's sources already exist (`∈ base`), its ghost destinations are fresh (`∉ base`)
    and mutually distinct (`Nodup`). Multi-hop forwarding (edge/corner ghosts, `maxneed > 1`),
    self-sends (`src.rank = dst.rank`), and fan-out (same `src` sent to multiple neighbors)
    are all permitted. -/
inductive ValidStages : List Slot → List GhostStage → Prop where
  | nil {base : List Slot} :
      base.Nodup →
      ValidStages base []
  | cons {base : List Slot} {st : GhostStage} {rest : List GhostStage} :
      base.Nodup →
      (st.links.map SwapLink.dst).Nodup →
      (∀ l ∈ st.links, l.src ∈ base) →
      (∀ l ∈ st.links, l.dst ∉ base) →
      ValidStages (base ++ st.links.map SwapLink.dst) rest →
      ValidStages base (st :: rest)

theorem validStages_base_nodup {base : List Slot} {stages : List GhostStage}
    (h : ValidStages base stages) : base.Nodup := by
  cases h with
  | nil hnd => exact hnd
  | cons hnd _ _ _ _ => exact hnd

theorem validStages_slotsAfter_nodup {base : List Slot} {stages : List GhostStage}
    (h : ValidStages base stages) : (slotsAfter base stages).Nodup := by
  induction h with
  | nil hnd => exact hnd
  | cons _ _ _ _ _ ih => exact ih

theorem mem_slotsAfter_of_mem_base {base : List Slot} {stages : List GhostStage}
    {s : Slot} (hs : s ∈ base) : s ∈ slotsAfter base stages := by
  induction stages generalizing base with
  | nil => exact hs
  | cons st rest ih => exact ih (List.mem_append_left _ hs)

/-- Immediate parent of slot `u` in stage `st` (`l.src` if `u` was created as `l.dst`,
    otherwise `u` itself). -/
def stepParent (st : GhostStage) (u : Slot) : Slot :=
  match st.links.find? (fun l => l.dst == u) with
  | some l => l.src
  | none => u

/-- Trace any slot `u` (owned or multi-hop ghost) back through all stages to its
    unique owner slot in `base`. -/
def traceOrigin : List GhostStage → Slot → Slot
  | [], u => u
  | st :: rest, u => stepParent st (traceOrigin rest u)

theorem stepParent_of_not_mem_dst {st : GhostStage} {u : Slot}
    (hu : u ∉ st.links.map SwapLink.dst) : stepParent st u = u := by
  unfold stepParent
  cases hf : st.links.find? (fun l => l.dst == u) with
  | none => rfl
  | some l =>
    have hmem : l ∈ st.links := List.mem_of_find?_eq_some hf
    have hdst : (l.dst == u) = true := List.find?_some (p := fun (l : SwapLink) => l.dst == u) hf
    have heq : l.dst = u := beq_iff_eq.mp hdst
    exact absurd (heq ▸ List.mem_map_of_mem hmem) hu

theorem stepParent_of_mem_links {st : GhostStage}
    (hnd : (st.links.map SwapLink.dst).Nodup) {l : SwapLink} (hl : l ∈ st.links) :
    stepParent st l.dst = l.src := by
  unfold stepParent
  cases hf : st.links.find? (fun x => x.dst == l.dst) with
  | none =>
    have := List.find?_eq_none.mp hf l hl
    simp at this
  | some l' =>
    have hmem' : l' ∈ st.links := List.mem_of_find?_eq_some hf
    have hdst' : l'.dst = l.dst :=
      beq_iff_eq.mp (List.find?_some (p := fun (x : SwapLink) => x.dst == l.dst) hf)
    -- Both `l` and `l'` are in `st.links` with equal `.dst`; by `Nodup` on `map dst`, `l' = l`.
    have heq : l' = l := by
      clear hf
      generalize st.links = ls at hnd hl hmem'
      induction ls with
      | nil => cases hl
      | cons hd tl ih =>
        rw [List.map_cons, List.nodup_cons] at hnd
        rcases hnd with ⟨hhd, htl⟩
        rcases List.mem_cons.mp hl with rfl | hl_tl <;>
        rcases List.mem_cons.mp hmem' with rfl | hm_tl
        · rfl
        · exfalso
          exact hhd (hdst' ▸ List.mem_map_of_mem hm_tl)
        · exfalso
          exact hhd (hdst'.symm ▸ List.mem_map_of_mem hl_tl)
        · exact ih htl hl_tl hm_tl
    rw [heq]

theorem traceOrigin_mem_base {base : List Slot} {stages : List GhostStage}
    (hval : ValidStages base stages) {u : Slot} (hu : u ∈ slotsAfter base stages) :
    traceOrigin stages u ∈ base := by
  induction hval with
  | nil _ => exact hu
  | @cons base st rest _ hnd_dst hsrc hfresh _ ih =>
    simp only [traceOrigin]
    have hv : traceOrigin rest u ∈ base ++ st.links.map SwapLink.dst := ih hu
    rcases List.mem_append.mp hv with hbase | hdst
    · have hnot : traceOrigin rest u ∉ st.links.map SwapLink.dst := by
        intro hmem
        rcases List.mem_map.mp hmem with ⟨l, hl, heq⟩
        exact hfresh l hl (heq ▸ hbase)
      rw [stepParent_of_not_mem_dst hnot]
      exact hbase
    · rcases List.mem_map.mp hdst with ⟨l, hl, heq⟩
      rw [← heq, stepParent_of_mem_links hnd_dst hl]
      exact hsrc l hl

theorem traceOrigin_of_mem_base {base : List Slot} {stages : List GhostStage}
    (hval : ValidStages base stages) {o : Slot} (ho : o ∈ base) :
    traceOrigin stages o = o := by
  induction hval with
  | nil _ => rfl
  | @cons base st rest _ _ _ hfresh _ ih =>
    simp only [traceOrigin]
    have ho' : o ∈ base ++ st.links.map SwapLink.dst := List.mem_append_left _ ho
    rw [ih ho']
    apply stepParent_of_not_mem_dst
    intro hmem
    rcases List.mem_map.mp hmem with ⟨l, hl, heq⟩
    exact hfresh l hl (heq ▸ ho)

/-- Forward communication for a single stage: copy each ghost's value from its parent. -/
def forwardStep {α : Type v} (st : GhostStage) (vals : Slot → α) (u : Slot) : α :=
  vals (stepParent st u)

/-- Forward communication across all border stages (in `X → Y → Z` order). -/
def forwardComm {α : Type v} : List GhostStage → (Slot → α) → (Slot → α)
  | [], vals => vals
  | st :: rest, vals => forwardComm rest (forwardStep st vals)

/-- Forward communication pulls back every slot's value from its unique `traceOrigin`. -/
theorem forwardComm_eq_traceOrigin {α : Type v} (stages : List GhostStage)
    (vals : Slot → α) (u : Slot) :
    forwardComm stages vals u = vals (traceOrigin stages u) := by
  induction stages generalizing vals with
  | nil => rfl
  | cons st rest ih =>
    simp only [forwardComm, traceOrigin]
    exact ih (forwardStep st vals)

/-- Forward communication never modifies owned atom values (`o ∈ base`). -/
theorem forwardComm_preserves_owned {α : Type v} {base : List Slot} {stages : List GhostStage}
    (hval : ValidStages base stages) (vals : Slot → α) {o : Slot} (ho : o ∈ base) :
    forwardComm stages vals o = vals o := by
  rw [forwardComm_eq_traceOrigin, traceOrigin_of_mem_base hval ho]

/-- Reverse communication for a single stage (mirror of `reverse_accumulate` in `comm.rs`):
    add each ghost's current force back onto the sender slot that originated it. -/
def reverseStep {F : Type u} [CommAddGroup F] (st : GhostStage) (f : Slot → F) (s : Slot) : F :=
  CommAddGroup.add (f s)
    (sumList (fun l => if l.src == s then f l.dst else CommAddGroup.zero) st.links)

/-- Reverse communication across all border stages in reverse order (`Z → Y → X`):
    later stages accumulate onto intermediate slots before earlier stages forward them
    all the way back to the owner. -/
def reverseComm {F : Type u} [CommAddGroup F] : List GhostStage → (Slot → F) → (Slot → F)
  | [], f => f
  | st :: rest, f => reverseStep st (reverseComm rest f)

/-- Explicit iterative execution of `reverse_comm` over a reversed stage list
    (directly matching the `while end > 0` loop in `reverse_send_force_impl`). -/
def reverseCommIter {F : Type u} [CommAddGroup F] (revStages : List GhostStage)
    (f : Slot → F) : Slot → F :=
  revStages.foldl (fun acc st => reverseStep st acc) f

theorem reverseCommIter_reverse {F : Type u} [CommAddGroup F] (stages : List GhostStage)
    (f : Slot → F) :
    reverseCommIter stages.reverse f = reverseComm stages f := by
  induction stages with
  | nil => rfl
  | cons st rest ih =>
    simp only [reverseCommIter, List.reverse_cons, List.foldl_append, List.foldl_cons,
      List.foldl_nil, reverseComm]
    exact congrArg (reverseStep st) ih

/-- **Theorem 1 (Reverse-Comm Exact Accumulation):**
    Running `reverseComm` in reverse swap order accumulates every ghost slot's force —
    including multi-hop edge and corner ghosts — back onto its exact unique owner slot. -/
theorem reverseComm_eq_sum_origin {F : Type u} [CommAddGroup F]
    {base : List Slot} {stages : List GhostStage}
    (hval : ValidStages base stages) (f : Slot → F)
    (o : Slot) (ho : o ∈ base) :
    reverseComm stages f o =
      sumList (fun u => if traceOrigin stages u == o then f u else CommAddGroup.zero)
        (slotsAfter base stages) := by
  induction hval generalizing o with
  | nil hnd =>
    simp only [reverseComm, traceOrigin, slotsAfter]
    exact (sumList_ite_eq_of_mem f hnd ho).symm
  | cons hnd_base hnd_dst hsrc hfresh hrest ih =>
    rename_i base st rest
    simp only [reverseComm, reverseStep, slotsAfter]
    let all := slotsAfter (base ++ st.links.map SwapLink.dst) rest
    have ho' : o ∈ base ++ st.links.map SwapLink.dst := List.mem_append_left _ ho
    rw [ih o ho']
    have hlinks :
        sumList (fun l => if l.src == o then reverseComm rest f l.dst else CommAddGroup.zero)
          st.links =
        sumList (fun l =>
          sumList (fun u => if l.src == o && traceOrigin rest u == l.dst then f u else CommAddGroup.zero)
            all) st.links := by
      apply sumList_congr
      intro l hl
      have hldst : l.dst ∈ base ++ st.links.map SwapLink.dst :=
        List.mem_append_right _ (List.mem_map_of_mem hl)
      cases hlo : (l.src == o)
      · simp only [Bool.false_eq_true, ↓reduceIte, Bool.false_and]
        exact (sumList_zero (fun _ _ => rfl)).symm
      · simp only [↓reduceIte, Bool.true_and]
        exact ih l.dst hldst
    rw [hlinks, sumList_swap, ← sumList_add]
    apply sumList_congr
    intro u hu
    simp only [traceOrigin]
    have hv : traceOrigin rest u ∈ base ++ st.links.map SwapLink.dst :=
      traceOrigin_mem_base hrest hu
    rcases List.mem_append.mp hv with hv_base | hv_dst
    · -- `traceOrigin rest u` is already in `base` (not created in `st`).
      have hnot_dst : traceOrigin rest u ∉ st.links.map SwapLink.dst := by
        intro hmem
        rcases List.mem_map.mp hmem with ⟨l, hl, heq⟩
        exact hfresh l hl (heq ▸ hv_base)
      simp only [stepParent_of_not_mem_dst hnot_dst]
      have hinner :
          sumList (fun l => if l.src == o && traceOrigin rest u == l.dst then f u else CommAddGroup.zero)
            st.links = CommAddGroup.zero := by
        apply sumList_zero
        intro l hl
        have hne : traceOrigin rest u ≠ l.dst := fun heq => hfresh l hl (heq ▸ hv_base)
        simp [hne]
      rw [hinner, CommAddGroup.add_zero]
    · -- `traceOrigin rest u` was created in `st` by a unique link `l₀ ∈ st.links`.
      rcases List.mem_map.mp hv_dst with ⟨l₀, hl₀, heq₀⟩
      have hne_o : traceOrigin rest u ≠ o := fun h => hfresh l₀ hl₀ (heq₀.trans h ▸ ho)
      simp only [beq_eq_false_iff_ne.mpr hne_o, Bool.false_eq_true, ↓reduceIte,
        CommAddGroup.zero_add]
      simp only [← heq₀, stepParent_of_mem_links hnd_dst hl₀]
      -- The sum over `st.links` picks out the unique link `l₀` whose `.dst = l₀.dst`.
      have hpick :
          sumList (fun l => if l.src == o && l₀.dst == l.dst then f u else CommAddGroup.zero)
            st.links =
          if l₀.src == o then f u else CommAddGroup.zero := by
        clear hlinks hv hv_dst hne_o hu ih hrest hfresh hsrc hnd_base all ho' heq₀
        generalize st.links = ls at hnd_dst hl₀
        induction ls with
        | nil => cases hl₀
        | cons hd tl ih_l =>
          rw [List.map_cons, List.nodup_cons] at hnd_dst
          rcases hnd_dst with ⟨hhd, htl⟩
          simp only [sumList_cons]
          rcases List.mem_cons.mp hl₀ with rfl | hl_tl
          · simp only [beq_self_eq_true, Bool.and_true]
            have htl_zero :
                sumList (fun l => if l.src == o && l₀.dst == l.dst then f u else CommAddGroup.zero)
                  tl = CommAddGroup.zero := by
              apply sumList_zero
              intro l hl
              have hne : l₀.dst ≠ l.dst := fun h => hhd (h ▸ List.mem_map_of_mem hl)
              simp [hne]
            rw [htl_zero, CommAddGroup.add_zero]
          · have hne : l₀.dst ≠ hd.dst := fun h => hhd (h ▸ List.mem_map_of_mem hl_tl)
            simp only [beq_eq_false_iff_ne.mpr hne, Bool.and_false, Bool.false_eq_true,
              ↓reduceIte, CommAddGroup.zero_add]
            exact ih_l htl hl_tl
      exact hpick

/-- **Theorem 1b (3D `X → Y → Z` Forward / `Z → Y → X` Reverse Specialization):**
    Running `reverse_comm` iteratively in `Z → Y → X` order after `X → Y → Z` border
    swaps accumulates every face, edge, and corner ghost onto its unique owner. -/
theorem reverseComm_xyz_eq_sum_origin {F : Type u} [CommAddGroup F]
    {base : List Slot} (xStages yStages zStages : List GhostStage)
    (hval : ValidStages base (xStages ++ yStages ++ zStages))
    (f : Slot → F) (o : Slot) (ho : o ∈ base) :
    reverseCommIter (zStages.reverse ++ yStages.reverse ++ xStages.reverse) f o =
      sumList (fun u => if traceOrigin (xStages ++ yStages ++ zStages) u == o
                        then f u else CommAddGroup.zero)
        (slotsAfter base (xStages ++ yStages ++ zStages)) := by
  have hrev : zStages.reverse ++ yStages.reverse ++ xStages.reverse =
      (xStages ++ yStages ++ zStages).reverse := by
    simp [List.reverse_append, List.append_assoc]
  rw [hrev, reverseCommIter_reverse]
  exact reverseComm_eq_sum_origin hval f o ho

/-- **Theorem 1c (Reverse-Comm Adjointness / Virtual Work Identity):**
    For any bi-additive pairing `pair : V → F → G` (e.g. velocity–force inner product),
    `reverseComm` is the exact adjoint of `forwardComm`:
    `∑_{u ∈ allSlots} ⟨forwardComm v u, f u⟩ = ∑_{o ∈ owners} ⟨v o, reverseComm f o⟩`. -/
theorem reverseComm_adjoint {V : Type v} {F : Type u} {G : Type w}
    [CommAddGroup F] [CommAddGroup G]
    {base : List Slot} {stages : List GhostStage}
    (hval : ValidStages base stages)
    (pair : V → F → G)
    (hzero : ∀ v, pair v CommAddGroup.zero = CommAddGroup.zero)
    (hadd : ∀ v a b, pair v (CommAddGroup.add a b) = CommAddGroup.add (pair v a) (pair v b))
    (v : Slot → V) (f : Slot → F) :
    sumList (fun u => pair (forwardComm stages v u) (f u)) (slotsAfter base stages) =
    sumList (fun o => pair (v o) (reverseComm stages f o)) base := by
  have hpair_sum : ∀ (x : V) {α : Type} (g : α → F) (xs : List α),
      pair x (sumList g xs) = sumList (fun a => pair x (g a)) xs := by
    intro x α g xs
    induction xs with
    | nil => exact hzero x
    | cons a as ih => simp [hadd, ih]
  have hrhs :
      sumList (fun o => pair (v o) (reverseComm stages f o)) base =
      sumList (fun o =>
        sumList (fun u => if traceOrigin stages u == o then pair (v o) (f u) else CommAddGroup.zero)
          (slotsAfter base stages)) base := by
    apply sumList_congr
    intro o ho
    rw [reverseComm_eq_sum_origin hval f o ho, hpair_sum]
    apply sumList_congr
    intro u _
    cases traceOrigin stages u == o <;> simp [hzero]
  rw [hrhs, sumList_swap]
  apply sumList_congr
  intro u hu
  rw [forwardComm_eq_traceOrigin]
  have hnd := validStages_base_nodup hval
  have horig : traceOrigin stages u ∈ base := traceOrigin_mem_base hval hu
  have hsymm :
      sumList (fun o => if traceOrigin stages u == o then pair (v o) (f u) else CommAddGroup.zero) base =
      sumList (fun o => if o == traceOrigin stages u then pair (v o) (f u) else CommAddGroup.zero) base := by
    apply sumList_congr
    intro o _
    have hbeq : (traceOrigin stages u == o) = (o == traceOrigin stages u) := by
      cases h : (traceOrigin stages u == o)
      · have hne : o ≠ traceOrigin stages u := (beq_eq_false_iff_ne.mp h).symm
        exact (beq_eq_false_iff_ne.mpr hne).symm
      · have heq : o = traceOrigin stages u := (beq_iff_eq.mp h).symm
        exact (beq_iff_eq.mpr heq).symm
    rw [hbeq]
  rw [hsymm, sumList_ite_eq_of_mem (fun o => pair (v o) (f u)) hnd horig]

/-- **Corollary 1d (Multi-Hop 3-Stage Corner Ghost Tracing):**
    A corner ghost `u₃` forwarded through `o → u₁` (X), `u₁ → u₂` (Y), `u₂ → u₃` (Z)
    traces back to `o`, so its force is accumulated onto `o` by `reverseComm`. -/
theorem corner_ghost_traces_to_owner
    {xSt ySt zSt : GhostStage} {o u₁ u₂ u₃ : Slot}
    (hx_nd : (xSt.links.map SwapLink.dst).Nodup)
    (hy_nd : (ySt.links.map SwapLink.dst).Nodup)
    (hz_nd : (zSt.links.map SwapLink.dst).Nodup)
    (h1 : SwapLink.mk o u₁ ∈ xSt.links)
    (h2 : SwapLink.mk u₁ u₂ ∈ ySt.links)
    (h3 : SwapLink.mk u₂ u₃ ∈ zSt.links) :
    traceOrigin [xSt, ySt, zSt] u₃ = o := by
  simp only [traceOrigin]
  rw [stepParent_of_mem_links hz_nd h3,
      stepParent_of_mem_links hy_nd h2,
      stepParent_of_mem_links hx_nd h1]

/-! ## Section 3: P-Rank MPI == 1-Rank Serial Force Equivalence -/

/-- Global atom identifier (unique across all MPI ranks). -/
abbrev AtomId := Nat

/-- 1-rank serial full-pair force on atom `i`: `∑_{j ∈ atoms, j ≠ i} pairForce i j`. -/
def serialForce {F : Type u} [CommAddGroup F] (atoms : List AtomId)
    (pairForce : AtomId → AtomId → F) (i : AtomId) : F :=
  sumList (fun j => if j == i then CommAddGroup.zero else pairForce i j) atoms

theorem serialForce_eq_filter {F : Type u} [CommAddGroup F] (atoms : List AtomId)
    (pairForce : AtomId → AtomId → F) (i : AtomId) :
    serialForce atoms pairForce i = sumList (pairForce i) (atoms.filter (fun j => j != i)) := by
  rw [sumList_filter_eq_sumList_ite]
  apply sumList_congr
  intro j _
  cases h : (j == i) <;> simp [bne, h]

/-- Imperative point update `f[s] += v`. -/
def addAt {F : Type u} [CommAddGroup F] (f : Slot → F) (s : Slot) (v : F) : Slot → F :=
  fun x => if x == s then CommAddGroup.add (f x) v else f x

/-- Single Newton third-law pair update: `f[p.1] += F(p.1, p.2)` and `f[p.2] += -F(p.1, p.2)`. -/
def applyNewtonPair {F : Type u} [CommAddGroup F] (slotGid : Slot → AtomId)
    (pairForce : AtomId → AtomId → F) (f : Slot → F) (p : Slot × Slot) : Slot → F :=
  let fij := pairForce (slotGid p.1) (slotGid p.2)
  addAt (addAt f p.1 fij) p.2 (CommAddGroup.neg fij)

/-- Distributed Newton half-list force accumulation over all ranks' half-neighbor pairs. -/
def computeNewtonHalfForces {F : Type u} [CommAddGroup F] (slotGid : Slot → AtomId)
    (pairForce : AtomId → AtomId → F) (pairs : List (Slot × Slot)) : Slot → F :=
  pairs.foldl (applyNewtonPair slotGid pairForce) (fun _ => CommAddGroup.zero)

theorem foldl_applyNewtonPair_eq_sum {F : Type u} [CommAddGroup F]
    (slotGid : Slot → AtomId) (pairForce : AtomId → AtomId → F)
    (pairs : List (Slot × Slot)) (init : Slot → F) (w : Slot) :
    pairs.foldl (applyNewtonPair slotGid pairForce) init w =
      CommAddGroup.add (init w)
        (sumList (fun p =>
          CommAddGroup.add
            (if w == p.1 then pairForce (slotGid p.1) (slotGid p.2) else CommAddGroup.zero)
            (if w == p.2 then CommAddGroup.neg (pairForce (slotGid p.1) (slotGid p.2))
             else CommAddGroup.zero)) pairs) := by
  induction pairs generalizing init with
  | nil => simp [CommAddGroup.add_zero]
  | cons p ps ih =>
    simp only [List.foldl_cons, sumList_cons]
    rw [ih]
    simp only [applyNewtonPair, addAt]
    rw [← CommAddGroup.add_assoc]
    congr 1
    cases h1 : (w == p.1) <;> cases h2 : (w == p.2) <;>
      simp [CommAddGroup.add_zero, CommAddGroup.zero_add, CommAddGroup.add_assoc]

theorem computeNewtonHalfForces_eq_sum {F : Type u} [CommAddGroup F]
    (slotGid : Slot → AtomId) (pairForce : AtomId → AtomId → F)
    (pairs : List (Slot × Slot)) (w : Slot) :
    computeNewtonHalfForces slotGid pairForce pairs w =
      sumList (fun p =>
        CommAddGroup.add
          (if w == p.1 then pairForce (slotGid p.1) (slotGid p.2) else CommAddGroup.zero)
          (if w == p.2 then CommAddGroup.neg (pairForce (slotGid p.1) (slotGid p.2))
           else CommAddGroup.zero)) pairs := by
  unfold computeNewtonHalfForces
  rw [foldl_applyNewtonPair_eq_sum, CommAddGroup.zero_add]

/-- Two slot pairs represent the same unordered global atom pair `{a, b}`. -/
def sameUnorderedPair (slotGid : Slot → AtomId) (p q : Slot × Slot) : Prop :=
  (slotGid p.1 = slotGid q.1 ∧ slotGid p.2 = slotGid q.2) ∨
  (slotGid p.1 = slotGid q.2 ∧ slotGid p.2 = slotGid q.1)

/-- Complete, duplicate-free distributed half-neighbor partition:
    every interacting unordered pair `{a, b}` (`a ≠ b`) is evaluated exactly once
    on some rank, with both endpoints valid slots in `allSlots`.

    This is a hypothesis, not a property proved of `bin_neighbor_list`. The code meets it by letting
    one rank list each local-ghost pair (`lists_pair` in `pair_list.rs`); `noSelf` and `unique`
    exclude an atom's own images and pairs seen through several images. -/
structure HalfListPartition (allSlots : List Slot) (atoms : List AtomId)
    (slotGid : Slot → AtomId) (interacting : AtomId → AtomId → Prop)
    (pairs : List (Slot × Slot)) : Prop where
  validEndpoints : ∀ p ∈ pairs, p.1 ∈ allSlots ∧ p.2 ∈ allSlots
  noSelf : ∀ p ∈ pairs, slotGid p.1 ≠ slotGid p.2
  complete : ∀ a ∈ atoms, ∀ b ∈ atoms, a ≠ b → interacting a b →
    ∃ p ∈ pairs,
      (slotGid p.1 = a ∧ slotGid p.2 = b) ∨ (slotGid p.1 = b ∧ slotGid p.2 = a)
  unique : pairs.Pairwise (fun p q => ¬ sameUnorderedPair slotGid p q)

/-- **Theorem 2 (P-Rank MPI == 1-Rank Serial Force Equivalence):**
    Given any antisymmetric pair force `F(i, j) = -F(j, i)` over `CommAddGroup F`
    and a complete half-neighbor partition across `P` ranks, the post-`reverse_comm`
    force on every owned atom equals the exact 1-rank serial full-pair sum
    `∑_{j ≠ i} F(i, j)`. -/
theorem mpi_newton_eq_serial {F : Type u} [CommAddGroup F]
    {base : List Slot} {stages : List GhostStage}
    (hval : ValidStages base stages)
    {atoms : List AtomId} (hatoms : atoms.Nodup)
    (ownerGid : Slot → AtomId)
    (hmem : ∀ o ∈ base, ownerGid o ∈ atoms)
    (hinj : ∀ o₁ ∈ base, ∀ o₂ ∈ base, ownerGid o₁ = ownerGid o₂ → o₁ = o₂)
    (pairForce : AtomId → AtomId → F)
    (hanti : ∀ a b, pairForce a b = CommAddGroup.neg (pairForce b a))
    (interacting : AtomId → AtomId → Prop)
    (hcut : ∀ a b, a ≠ b → ¬ interacting a b → pairForce a b = CommAddGroup.zero)
    (pairs : List (Slot × Slot))
    (hpart : HalfListPartition (slotsAfter base stages) atoms
      (fun u => ownerGid (traceOrigin stages u)) interacting pairs)
    (o : Slot) (ho : o ∈ base) :
    reverseComm stages
      (computeNewtonHalfForces (fun u => ownerGid (traceOrigin stages u)) pairForce pairs) o =
    serialForce atoms pairForce (ownerGid o) := by
  let slotGid : Slot → AtomId := fun u => ownerGid (traceOrigin stages u)
  let allSlots := slotsAfter base stages
  let a := ownerGid o
  have hall_nd : allSlots.Nodup := validStages_slotsAfter_nodup hval
  -- Helper: `traceOrigin stages u = o ↔ slotGid u = a` for `u ∈ allSlots`.
  have horig_iff : ∀ u ∈ allSlots, (traceOrigin stages u == o) = (slotGid u == a) := by
    intro u hu
    have hu_base : traceOrigin stages u ∈ base := traceOrigin_mem_base hval hu
    cases h1 : (traceOrigin stages u == o)
    · have hne : traceOrigin stages u ≠ o := beq_eq_false_iff_ne.mp h1
      have hne_gid : slotGid u ≠ a := fun h => hne (hinj _ hu_base o ho h)
      exact (beq_eq_false_iff_ne.mpr hne_gid).symm
    · have heq : traceOrigin stages u = o := beq_iff_eq.mp h1
      have heq_gid : slotGid u = a := congrArg ownerGid heq
      exact (beq_iff_eq.mpr heq_gid).symm
  -- Step 1: Apply Theorem 1 (`reverseComm_eq_sum_origin`) and expand `computeNewtonHalfForces`.
  rw [reverseComm_eq_sum_origin hval _ o ho]
  have hexpand :
      sumList (fun u => if traceOrigin stages u == o
                        then computeNewtonHalfForces slotGid pairForce pairs u
                        else CommAddGroup.zero) allSlots =
      sumList (fun u =>
        sumList (fun p =>
          if traceOrigin stages u == o then
            CommAddGroup.add
              (if u == p.1 then pairForce (slotGid p.1) (slotGid p.2) else CommAddGroup.zero)
              (if u == p.2 then CommAddGroup.neg (pairForce (slotGid p.1) (slotGid p.2))
               else CommAddGroup.zero)
          else CommAddGroup.zero) pairs) allSlots := by
    apply sumList_congr
    intro u _
    cases traceOrigin stages u == o
    · exact (sumList_zero (fun _ _ => rfl)).symm
    · exact computeNewtonHalfForces_eq_sum slotGid pairForce pairs u
  rw [hexpand, sumList_swap]
  -- Step 2: Evaluate the inner sum over `u ∈ allSlots` for each pair `p ∈ pairs`.
  have hinner :
      sumList (fun p =>
        sumList (fun u =>
          if traceOrigin stages u == o then
            CommAddGroup.add
              (if u == p.1 then pairForce (slotGid p.1) (slotGid p.2) else CommAddGroup.zero)
              (if u == p.2 then CommAddGroup.neg (pairForce (slotGid p.1) (slotGid p.2))
               else CommAddGroup.zero)
          else CommAddGroup.zero) allSlots) pairs =
      sumList (fun p =>
        if slotGid p.1 == a then pairForce a (slotGid p.2)
        else if slotGid p.2 == a then pairForce a (slotGid p.1)
        else CommAddGroup.zero) pairs := by
    apply sumList_congr
    intro p hp
    rcases hpart.validEndpoints p hp with ⟨hp1, hp2⟩
    have hsplit :
        sumList (fun u =>
          if traceOrigin stages u == o then
            CommAddGroup.add
              (if u == p.1 then pairForce (slotGid p.1) (slotGid p.2) else CommAddGroup.zero)
              (if u == p.2 then CommAddGroup.neg (pairForce (slotGid p.1) (slotGid p.2))
               else CommAddGroup.zero)
          else CommAddGroup.zero) allSlots =
        CommAddGroup.add
          (sumList (fun u => if u == p.1 then
              (if traceOrigin stages u == o then pairForce (slotGid p.1) (slotGid p.2)
               else CommAddGroup.zero) else CommAddGroup.zero) allSlots)
          (sumList (fun u => if u == p.2 then
              (if traceOrigin stages u == o then CommAddGroup.neg (pairForce (slotGid p.1) (slotGid p.2))
               else CommAddGroup.zero) else CommAddGroup.zero) allSlots) := by
      rw [← sumList_add]
      apply sumList_congr
      intro u _
      cases traceOrigin stages u == o <;> simp [CommAddGroup.zero_add]
    rw [hsplit,
        sumList_ite_eq_of_mem _ hall_nd hp1,
        sumList_ite_eq_of_mem _ hall_nd hp2,
        horig_iff p.1 hp1, horig_iff p.2 hp2]
    cases hg1 : (slotGid p.1 == a)
    · simp only [Bool.false_eq_true, ↓reduceIte, CommAddGroup.zero_add]
      cases hg2 : (slotGid p.2 == a)
      · rfl
      · have heq2 : slotGid p.2 = a := beq_iff_eq.mp hg2
        simp only [↓reduceIte, heq2]
        exact (hanti a (slotGid p.1)).symm
    · have heq1 : slotGid p.1 = a := beq_iff_eq.mp hg1
      have hne2 : slotGid p.2 ≠ a := fun h => hpart.noSelf p hp (heq1.trans h.symm)
      simp only [↓reduceIte, beq_eq_false_iff_ne.mpr hne2, Bool.false_eq_true,
        CommAddGroup.add_zero, heq1]
  rw [hinner]
  -- Step 3: Filter `pairs` to those incident to `a` and map to the partner atom.
  let isIncident : Slot × Slot → Bool := fun p => (slotGid p.1 == a) || (slotGid p.2 == a)
  let partner : Slot × Slot → AtomId := fun p => if slotGid p.1 == a then slotGid p.2 else slotGid p.1
  let incident := pairs.filter isIncident
  have hinc_sum :
      sumList (fun p =>
        if slotGid p.1 == a then pairForce a (slotGid p.2)
        else if slotGid p.2 == a then pairForce a (slotGid p.1)
        else CommAddGroup.zero) pairs =
      sumList (pairForce a) (incident.map partner) := by
    rw [sumList_map, sumList_filter_eq_sumList_ite]
    apply sumList_congr
    intro p _
    by_cases h1 : slotGid p.1 = a <;> by_cases h2 : slotGid p.2 = a <;>
      simp [isIncident, partner, h1, h2]
  rw [hinc_sum, serialForce_eq_filter]
  -- Step 4: Show `incident.map partner` is a `Nodup` subset of `atoms.filter (· != a)`
  -- containing every interacting neighbor of `a`.
  have hinc_pw : incident.Pairwise (fun p q => ¬ sameUnorderedPair slotGid p q) :=
    hpart.unique.filter isIncident
  have hpartner_nd : (incident.map partner).Nodup := by
    rw [List.Nodup, List.pairwise_map]
    refine hinc_pw.imp_of_mem ?_
    intro p q hp hq hnot heq
    apply hnot
    rw [List.mem_filter] at hp hq
    simp only [isIncident, Bool.or_eq_true, beq_iff_eq] at hp hq
    simp only [partner] at heq
    rcases hp.2 with hp1 | hp2 <;> rcases hq.2 with hq1 | hq2
    · simp only [hp1, hq1, beq_self_eq_true, ↓reduceIte] at heq
      exact Or.inl ⟨hp1.trans hq1.symm, heq⟩
    · have hq1_ne : slotGid q.1 ≠ a := fun h => hpart.noSelf q hq.1 (h.trans hq2.symm)
      simp only [hp1, beq_self_eq_true, ↓reduceIte, beq_eq_false_iff_ne.mpr hq1_ne,
        Bool.false_eq_true] at heq
      exact Or.inr ⟨hp1.trans hq2.symm, heq⟩
    · have hp1_ne : slotGid p.1 ≠ a := fun h => hpart.noSelf p hp.1 (h.trans hp2.symm)
      simp only [hq1, beq_self_eq_true, ↓reduceIte, beq_eq_false_iff_ne.mpr hp1_ne,
        Bool.false_eq_true] at heq
      exact Or.inr ⟨heq, hp2.trans hq1.symm⟩
    · have hp1_ne : slotGid p.1 ≠ a := fun h => hpart.noSelf p hp.1 (h.trans hp2.symm)
      have hq1_ne : slotGid q.1 ≠ a := fun h => hpart.noSelf q hq.1 (h.trans hq2.symm)
      simp only [beq_eq_false_iff_ne.mpr hp1_ne, beq_eq_false_iff_ne.mpr hq1_ne,
        Bool.false_eq_true, ↓reduceIte] at heq
      exact Or.inl ⟨heq, hp2.trans hq2.symm⟩
  have hsub : ∀ b ∈ incident.map partner, b ∈ atoms.filter (fun j => j != a) := by
    intro b hb
    rcases List.mem_map.mp hb with ⟨p, hp, rfl⟩
    rw [List.mem_filter] at hp
    rcases hpart.validEndpoints p hp.1 with ⟨hp1_mem, hp2_mem⟩
    rw [List.mem_filter]
    simp only [bne_iff_ne, ne_eq]
    simp only [partner]
    cases hg1 : (slotGid p.1 == a)
    · simp only [Bool.false_eq_true, ↓reduceIte]
      have hmem_p1 : slotGid p.1 ∈ atoms := hmem _ (traceOrigin_mem_base hval hp1_mem)
      exact ⟨hmem_p1, beq_eq_false_iff_ne.mp hg1⟩
    · simp only [↓reduceIte]
      have heq1 : slotGid p.1 = a := beq_iff_eq.mp hg1
      have hmem_p2 : slotGid p.2 ∈ atoms := hmem _ (traceOrigin_mem_base hval hp2_mem)
      exact ⟨hmem_p2, fun h => hpart.noSelf p hp.1 (heq1.trans h.symm)⟩
  have hzero_out : ∀ b ∈ atoms.filter (fun j => j != a),
      b ∉ incident.map partner → pairForce a b = CommAddGroup.zero := by
    intro b hb hnot
    rw [List.mem_filter] at hb
    have hba : b ≠ a := bne_iff_ne.mp hb.2
    apply hcut a b hba.symm
    intro hinter
    apply hnot
    rcases hpart.complete a (hmem o ho) b hb.1 hba.symm hinter with ⟨p, hp, hcase⟩
    rw [List.mem_map]
    refine ⟨p, ?_, ?_⟩
    · rw [List.mem_filter]
      refine ⟨hp, ?_⟩
      rcases hcase with ⟨h1, _⟩ | ⟨_, h2⟩
      · simp [isIncident, slotGid, a, h1]
      · simp [isIncident, slotGid, a, h2]
    · rcases hcase with ⟨h1, h2⟩ | ⟨h1, _⟩
      · simp [partner, slotGid, a, h1, h2]
      · simp only [partner, slotGid, a, h1]
        have hba' : b ≠ ownerGid o := hba
        simp [hba']
  exact sumList_subset_eq hpartner_nd (hatoms.filter _) hsub hzero_out

/-- **Corollary 2b (Exact Global Newton Third-Law Momentum Conservation):**
    The sum of serial forces over all atoms is identically zero. -/
theorem serial_total_force_zero {F : Type u} [CommAddGroup F]
    (atoms : List AtomId) (pairForce : AtomId → AtomId → F)
    (hanti : ∀ a b, pairForce a b = CommAddGroup.neg (pairForce b a)) :
    sumList (serialForce atoms pairForce) atoms = CommAddGroup.zero := by
  induction atoms with
  | nil => rfl
  | cons x xs ih =>
    simp only [sumList_cons, serialForce]
    have hsplit_xs :
        sumList (serialForce (x :: xs) pairForce) xs =
        CommAddGroup.add
          (sumList (fun i => if x == i then CommAddGroup.zero else pairForce i x) xs)
          (sumList (serialForce xs pairForce) xs) :=
      sumList_add (fun i => if x == i then CommAddGroup.zero else pairForce i x)
        (serialForce xs pairForce) xs
    rw [hsplit_xs, ih, CommAddGroup.add_zero]
    simp only [beq_self_eq_true, ↓reduceIte, CommAddGroup.zero_add]
    rw [← sumList_add]
    apply sumList_zero
    intro j _
    cases h : (j == x)
    · have hne : x ≠ j := fun heq => by simp [heq] at h
      simp only [Bool.false_eq_true, ↓reduceIte, beq_eq_false_iff_ne.mpr hne]
      rw [hanti x j, CommAddGroup.add_left_neg]
    · have heq : j = x := beq_iff_eq.mp h
      simp [heq, CommAddGroup.zero_add]

/-! ## Section 4: Overlap Communication Equivalence (`forward_comm_overlap`) -/

section OverlapEquiv

variable {Pos : Type v} {F : Type u} [CommAddGroup F]

/-- An atom is *interior* iff all of its neighbors are local (`< nlocal`),
    i.e., it has no ghost neighbors and therefore does not depend on `forward_comm`. -/
def isInterior (nlocal : Nat) (neighbors : Nat → List Nat) (i : Nat) : Bool :=
  (neighbors i).all (fun j => decide (j < nlocal))

/-- Single neighbor interaction update for atom `i` and neighbor `j`.
    In Newton mode (`newton = true`), updates both `force[i] += F(i, j)` and
    `force[j] += -F(i, j)`; in full-list mode (`newton = false`), updates only `force[i]`. -/
def applyNeighborForce (pos : Nat → Pos) (pairF : Pos → Pos → F)
    (newton : Bool) (i : Nat) (f : Nat → F) (j : Nat) : Nat → F :=
  let fij := pairF (pos i) (pos j)
  let f1 := fun k => if k == i then CommAddGroup.add (f k) fij else f k
  if newton then
    fun k => if k == j then CommAddGroup.add (f1 k) (CommAddGroup.neg fij) else f1 k
  else
    f1

/-- Force contribution of a single local atom `i` (looping over `neighbors i`) to slot `k`. -/
def atomForceDelta (pos : Nat → Pos) (pairF : Pos → Pos → F)
    (neighbors : Nat → List Nat) (newton : Bool) (i : Nat) (k : Nat) : F :=
  sumList (fun j =>
    let fij := pairF (pos i) (pos j)
    let c1 := if k == i then fij else CommAddGroup.zero
    let c2 := if newton && (k == j) then CommAddGroup.neg fij else CommAddGroup.zero
    CommAddGroup.add c1 c2) (neighbors i)

/-- Imperative force loop over all neighbors of atom `i`. -/
def applyAtomForces (pos : Nat → Pos) (pairF : Pos → Pos → F)
    (neighbors : Nat → List Nat) (newton : Bool) (f : Nat → F) (i : Nat) : Nat → F :=
  (neighbors i).foldl (applyNeighborForce pos pairF newton i) f

/-- Imperative force loop over a list of local atoms `atomList`. -/
def computeForcesFor (pos : Nat → Pos) (pairF : Pos → Pos → F)
    (neighbors : Nat → List Nat) (newton : Bool) (atomList : List Nat)
    (initF : Nat → F) : Nat → F :=
  atomList.foldl (applyAtomForces pos pairF neighbors newton) initF

theorem applyAtomForces_eq_add_delta (pos : Nat → Pos) (pairF : Pos → Pos → F)
    (neighbors : Nat → List Nat) (newton : Bool) (f : Nat → F) (i k : Nat) :
    applyAtomForces pos pairF neighbors newton f i k =
      CommAddGroup.add (f k) (atomForceDelta pos pairF neighbors newton i k) := by
  unfold applyAtomForces atomForceDelta
  generalize neighbors i = js
  induction js generalizing f with
  | nil => simp [CommAddGroup.add_zero]
  | cons j js ih =>
    simp only [List.foldl_cons, sumList_cons]
    rw [ih]
    simp only [applyNeighborForce]
    rw [← CommAddGroup.add_assoc]
    congr 1
    cases newton <;> cases h1 : (k == i) <;> cases h2 : (k == j) <;>
      simp [h1, h2, CommAddGroup.add_zero, CommAddGroup.zero_add, CommAddGroup.add_assoc]

theorem computeForcesFor_eq_sum (pos : Nat → Pos) (pairF : Pos → Pos → F)
    (neighbors : Nat → List Nat) (newton : Bool) (atomList : List Nat)
    (initF : Nat → F) (k : Nat) :
    computeForcesFor pos pairF neighbors newton atomList initF k =
      CommAddGroup.add (initF k)
        (sumList (fun i => atomForceDelta pos pairF neighbors newton i k) atomList) := by
  unfold computeForcesFor
  induction atomList generalizing initF with
  | nil => simp [CommAddGroup.add_zero]
  | cons i is ih =>
    simp only [List.foldl_cons, sumList_cons]
    rw [ih, applyAtomForces_eq_add_delta, CommAddGroup.add_assoc]

/-- Synchronous path: run `fwdComm` to completion, then compute forces for all `0..nlocal`. -/
def syncForcePath (fwdComm : (Nat → Pos) → (Nat → Pos))
    (pairF : Pos → Pos → F) (neighbors : Nat → List Nat) (newton : Bool)
    (nlocal : Nat) (prePos : Nat → Pos) (initF : Nat → F) : Nat → F :=
  let postPos := fwdComm prePos
  computeForcesFor postPos pairF neighbors newton (List.range nlocal) initF

/-- Overlap path (mirror of `forward_comm_overlap` in `comm.rs`):
    compute forces for *interior* atoms (no ghost neighbors) using `prePos` while
    `fwdComm` is in flight, then complete `fwdComm` and compute forces for *boundary*
    atoms using `postPos`. -/
def overlapForcePath (fwdComm : (Nat → Pos) → (Nat → Pos))
    (pairF : Pos → Pos → F) (neighbors : Nat → List Nat) (newton : Bool)
    (nlocal : Nat) (prePos : Nat → Pos) (initF : Nat → F) : Nat → F :=
  let locals := List.range nlocal
  let interior := locals.filter (isInterior nlocal neighbors)
  let boundary := locals.filter (fun i => !isInterior nlocal neighbors i)
  let afterInterior := computeForcesFor prePos pairF neighbors newton interior initF
  let postPos := fwdComm prePos
  computeForcesFor postPos pairF neighbors newton boundary afterInterior

/-- **Theorem 3 (Overlap Communication Equivalence):**
    If `fwdComm` leaves all owned atom states (`i < nlocal`) unchanged, then computing
    interior forces while `fwdComm` is in flight followed by boundary forces after
    `fwdComm` completes yields the exact same force on every slot `k` (owned and ghost)
    as synchronous `fwdComm` followed by all forces — for both Newton half-lists and
    non-Newton full-lists. -/
theorem overlap_comm_equiv
    (fwdComm : (Nat → Pos) → (Nat → Pos))
    (pairF : Pos → Pos → F) (neighbors : Nat → List Nat) (newton : Bool)
    (nlocal : Nat) (prePos : Nat → Pos) (initF : Nat → F)
    (h_fwd : ∀ i, i < nlocal → fwdComm prePos i = prePos i) (k : Nat) :
    overlapForcePath fwdComm pairF neighbors newton nlocal prePos initF k =
    syncForcePath fwdComm pairF neighbors newton nlocal prePos initF k := by
  unfold overlapForcePath syncForcePath
  rw [computeForcesFor_eq_sum, computeForcesFor_eq_sum, computeForcesFor_eq_sum,
      CommAddGroup.add_assoc]
  congr 1
  -- Interior atoms only read owned positions (`< nlocal`), which `fwdComm` preserves.
  have hinter :
      sumList (fun i => atomForceDelta prePos pairF neighbors newton i k)
        ((List.range nlocal).filter (isInterior nlocal neighbors)) =
      sumList (fun i => atomForceDelta (fwdComm prePos) pairF neighbors newton i k)
        ((List.range nlocal).filter (isInterior nlocal neighbors)) := by
    apply sumList_congr
    intro i hi
    rw [List.mem_filter, List.mem_range] at hi
    rcases hi with ⟨hi_lt, hi_int⟩
    unfold atomForceDelta
    apply sumList_congr
    intro j hj
    have hj_lt : j < nlocal := by
      unfold isInterior at hi_int
      exact of_decide_eq_true (List.all_eq_true.mp hi_int j hj)
    rw [h_fwd i hi_lt, h_fwd j hj_lt]
  rw [hinter]
  exact sumList_filter_add_filter_not
    (fun i => atomForceDelta (fwdComm prePos) pairF neighbors newton i k)
    (isInterior nlocal neighbors)
    (List.range nlocal)

/-- **Corollary 3b (End-to-End Distributed Overlap + Reverse-Comm == Sync + Reverse-Comm):**
    Applying `reverseComm` after the overlap path on every rank yields the exact same
    owner forces as `reverseComm` after the synchronous path, using the actual
    multi-hop `forwardComm` from Section 2. -/
theorem distributed_overlap_eq_sync
    {base : List Slot} {stages : List GhostStage}
    (hval : ValidStages base stages)
    (nlocal : Nat → Nat)
    (howned : ∀ r i, i < nlocal r → Slot.mk r i ∈ base)
    (pairF : Pos → Pos → F)
    (neighbors : Nat → Nat → List Nat)
    (newton : Bool)
    (prePos : Slot → Pos)
    (initF : Slot → F)
    (o : Slot) :
    let rankFwd : Nat → (Nat → Pos) → (Nat → Pos) :=
      fun r _ i => forwardComm stages prePos ⟨r, i⟩
    let overlapSlotF : Slot → F := fun s =>
      overlapForcePath (rankFwd s.rank) pairF (neighbors s.rank) newton
        (nlocal s.rank) (fun i => prePos ⟨s.rank, i⟩) (fun i => initF ⟨s.rank, i⟩) s.idx
    let syncSlotF : Slot → F := fun s =>
      syncForcePath (rankFwd s.rank) pairF (neighbors s.rank) newton
        (nlocal s.rank) (fun i => prePos ⟨s.rank, i⟩) (fun i => initF ⟨s.rank, i⟩) s.idx
    reverseComm stages overlapSlotF o = reverseComm stages syncSlotF o := by
  dsimp only
  have hpointwise : ∀ s : Slot,
      overlapForcePath (fun _ i => forwardComm stages prePos ⟨s.rank, i⟩)
        pairF (neighbors s.rank) newton (nlocal s.rank)
        (fun i => prePos ⟨s.rank, i⟩) (fun i => initF ⟨s.rank, i⟩) s.idx =
      syncForcePath (fun _ i => forwardComm stages prePos ⟨s.rank, i⟩)
        pairF (neighbors s.rank) newton (nlocal s.rank)
        (fun i => prePos ⟨s.rank, i⟩) (fun i => initF ⟨s.rank, i⟩) s.idx := by
    intro s
    apply overlap_comm_equiv
    intro i hi
    exact forwardComm_preserves_owned hval prePos (howned s.rank i hi)
  have hfun : (fun s : Slot =>
      overlapForcePath (fun _ i => forwardComm stages prePos ⟨s.rank, i⟩)
        pairF (neighbors s.rank) newton (nlocal s.rank)
        (fun i => prePos ⟨s.rank, i⟩) (fun i => initF ⟨s.rank, i⟩) s.idx) =
      (fun s : Slot =>
      syncForcePath (fun _ i => forwardComm stages prePos ⟨s.rank, i⟩)
        pairF (neighbors s.rank) newton (nlocal s.rank)
        (fun i => prePos ⟨s.rank, i⟩) (fun i => initF ⟨s.rank, i⟩) s.idx) :=
    funext hpointwise
  rw [hfun]

end OverlapEquiv

end SoilProof.ForceEquiv
