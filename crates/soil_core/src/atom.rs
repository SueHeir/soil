//! Per-atom SoA storage ([`Atom`]), extension trait ([`AtomData`]), and [`AtomDataRegistry`].

use std::{
    any::{Any, TypeId},
    cell::{Ref, RefCell, RefMut},
    collections::BTreeMap,
    ops::{Deref, Index, IndexMut},
    panic::{catch_unwind, AssertUnwindSafe},
};

use crate::{
    precision::{accum_to_f64, real_to_f64},
    Accum, CommState, ParticleSimScheduleSet, Real,
};
use grass_app::prelude::*;
use grass_scheduler::prelude::*;

/// Number of `f64`s packed/unpacked for one atom's base fields
/// (tag, origin_index, cutoff_radius, atom_type, pos×3, vel×3, force×3, mass, image×3).
pub const ATOM_PACK_SIZE: usize = 17;

// ── AtomData trait ───────────────────────────────────────────────────────────

/// Register an [`AtomData`] extension with `app`'s [`AtomDataRegistry`]. Panics if [`AtomPlugin`] was not added.
#[macro_export]
macro_rules! register_atom_data {
    (&mut $app:ident, $value:expr) => {
        $crate::register_atom_data_in_app(&mut $app, $value)
    };
    ($app:expr, $value:expr) => {
        $crate::register_atom_data_in_app($app, $value)
    };
}

/// Register an extension against the [`Atom`] row count stored in `app`.
pub fn register_atom_data_in_app<T: AtomData + 'static>(app: &mut App, data: T) {
    let atom_count = if let Some(cell) = app.get_mut_resource(TypeId::of::<Atom>()) {
        cell.borrow()
            .downcast_ref::<Atom>()
            .expect("Failed to downcast Atom — this is a bug in SOIL")
            .len()
    } else {
        panic!("Atom not found — AtomPlugin must be added first");
    };
    if let Some(cell) = app.get_mut_resource(TypeId::of::<AtomDataRegistry>()) {
        let mut binder = cell.borrow_mut();
        binder
            .downcast_mut::<AtomDataRegistry>()
            .expect("Failed to downcast AtomDataRegistry — this is a bug in SOIL")
            .try_register(data, atom_count)
            .unwrap_or_else(|error| panic!("failed to register AtomData: {error}"));
    } else {
        panic!("AtomDataRegistry not found — AtomPlugin must be added first");
    }
}

/// Apply `perm[0..n]` to `values[0..n]` in place, with `perm[new_i] = old_i`.
///
/// `visited` is caller-owned scratch. It is cleared and resized, but its capacity
/// is retained so spatial sorts can reuse the same allocation across every base
/// atom field and registered [`AtomData`] column.
pub fn apply_permutation_in_place<T: Clone>(
    values: &mut [T],
    perm: &[usize],
    n: usize,
    visited: &mut Vec<bool>,
) {
    assert!(n <= values.len(), "permutation length exceeds value slice");
    assert!(n <= perm.len(), "permutation length exceeds perm slice");

    visited.clear();
    visited.resize(n, false);

    for start in 0..n {
        if visited[start] {
            continue;
        }

        let mut current = start;
        let saved = values[start].clone();
        loop {
            visited[current] = true;
            let source = perm[current];
            assert!(source < n, "permutation index out of bounds");
            if source == start {
                values[current] = saved;
                break;
            }
            values[current] = values[source].clone();
            current = source;
        }
    }
}

/// Per-atom extension data (e.g. radius, density for DEM).
///
/// Implement this trait to attach custom per-atom fields to the simulation.
/// The registry handles pack/unpack for MPI ghost and exchange communication
/// automatically. Use the `#[derive(AtomData)]` macro from `soil_derive` for
/// simple struct-of-Vec extensions; implement manually only for complex layouts
/// (like [`BondStore`](crate::BondStore)).
pub trait AtomData: Any {
    /// Upcast to `&dyn Any` for downcasting in the registry.
    fn as_any(&self) -> &dyn Any;
    /// Upcast to `&mut dyn Any` for mutable downcasting in the registry.
    fn as_any_mut(&mut self) -> &mut dyn Any;
    /// Capture an independent copy for an all-or-nothing particle-store
    /// operation. Implementations must preserve every row and any additional
    /// state which affects later structural operations.
    ///
    /// This is separate from the migration wire format: rollback must not
    /// depend on calling a decoder after that decoder has failed.
    fn snapshot(&self) -> Box<dyn AtomData>;
    /// Number of rows currently stored. This must equal the atom-store length.
    fn len(&self) -> usize;
    /// Whether this extension has no rows.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Append one default row, used for a new particle and when an extension is
    /// registered late.
    ///
    /// This may only add a row: a failed insertion is undone with
    /// [`truncate`](Self::truncate), which cannot bring back rows or other state
    /// that this method removed or changed.
    ///
    /// # Safety
    ///
    /// The caller must append the matching core row and every other extension
    /// row in the same structural transaction.  Ordinary simulation code must
    /// use [`ParticleStore`] instead of calling this through a registry borrow.
    unsafe fn push_default(&mut self);
    /// Reserve capacity for future rows. This is a capacity hint only; it does
    /// not change the extension's row count. The default keeps custom stores
    /// source-compatible.
    fn reserve(&mut self, _additional: usize) {}
    /// Validate the row layout before registration.
    ///
    /// Single-column implementations can use the default. A manual store with
    /// multiple per-atom columns must override this method and check each
    /// column; [`AtomDataRegistry`] calls it before accepting the store.
    fn validate_rows(&self, expected: usize) -> Result<(), AtomDataRegistrationError> {
        let actual = self.len();
        if actual == expected {
            Ok(())
        } else {
            Err(AtomDataRegistrationError::RowCountMismatch {
                type_name: std::any::type_name::<Self>(),
                expected,
                actual,
            })
        }
    }
    /// Shrink all per-atom Vecs to length `n`, discarding trailing entries.
    ///
    /// # Safety
    ///
    /// The caller must keep the core store and every registered extension
    /// aligned.
    unsafe fn truncate(&mut self, n: usize);
    /// Remove atom at index `i` by swapping with the last element.
    ///
    /// # Safety
    ///
    /// The caller must perform the same removal in the core store and every
    /// registered extension.
    unsafe fn swap_remove(&mut self, i: usize);
    /// Serialize all fields for atom `i` into `buf` (exchange/border comm).
    fn pack(&self, i: usize, buf: &mut Vec<f64>);
    /// Deserialize one atom's fields from `buf`, appending to internal Vecs.
    /// Returns the number of `f64`s consumed.
    ///
    /// # Safety
    ///
    /// The caller must append one matching core row and a row in every other
    /// extension, or roll the operation back.
    unsafe fn unpack(&mut self, buf: &[f64]) -> usize;
    /// Reorder atoms according to `perm[0..n]` (used by spatial sorting).
    ///
    /// # Safety
    ///
    /// The caller must apply the same validated permutation to the core store
    /// and every registered extension.
    unsafe fn apply_permutation(&mut self, perm: &[usize], n: usize);

    /// Pack forward-comm fields (e.g. omega for DEM) into buf.
    fn pack_forward(&self, _i: usize, _buf: &mut Vec<f64>) {}
    /// Unpack forward-comm fields; returns number of f64s consumed.
    fn unpack_forward(&mut self, _i: usize, _buf: &[f64]) -> usize {
        0
    }
    /// Pack reverse-comm fields (e.g. torque for DEM) into buf.
    fn pack_reverse(&self, _i: usize, _buf: &mut Vec<f64>) {}
    /// Unpack reverse-comm fields; returns number of f64s consumed.
    fn unpack_reverse(&mut self, _i: usize, _buf: &[f64]) -> usize {
        0
    }
    /// Zero per-step accumulators (e.g. torque) for atoms 0..n.
    fn zero(&mut self, _n: usize) {}
    /// Reorder atoms with caller-owned cycle scratch.
    ///
    /// # Safety
    ///
    /// The caller must apply the same validated permutation to the core store
    /// and every registered extension.
    unsafe fn apply_permutation_with_scratch(
        &mut self,
        perm: &[usize],
        n: usize,
        _visited: &mut Vec<bool>,
    ) {
        // SAFETY: caller upholds the same structural alignment contract as `apply_permutation`.
        unsafe { self.apply_permutation(perm, n) };
    }
    /// Number of f64s per atom in forward comm.
    fn forward_comm_size(&self) -> usize {
        0
    }
    /// Number of f64s per atom in reverse comm.
    fn reverse_comm_size(&self) -> usize {
        0
    }
    /// Whether [`AtomDataRegistry::pack_all_for_restart`] includes this extension.
    ///
    /// An excluded extension gets default rows when a restart file is loaded.
    fn in_restart_buffers(&self) -> bool {
        true
    }
}

/// Why an [`AtomData`] extension could not be registered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AtomDataRegistrationError {
    /// The extension type already has a store in the registry.
    Duplicate {
        /// Rust type name of the duplicate extension.
        type_name: &'static str,
    },
    /// A supplied extension did not have one row per atom.
    RowCountMismatch {
        /// Rust type name of the malformed extension.
        type_name: &'static str,
        /// Required atom-row count.
        expected: usize,
        /// Row count reported by the extension.
        actual: usize,
    },
    /// Default-row backfill did not produce the required number of rows.
    DefaultBackfillFailed {
        /// Rust type name of the malformed extension.
        type_name: &'static str,
        /// Required atom-row count.
        expected: usize,
        /// Row count after attempted backfill.
        actual: usize,
    },
}

impl std::fmt::Display for AtomDataRegistrationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Duplicate { type_name } => write!(f, "AtomData type `{type_name}` is already registered"),
            Self::RowCountMismatch { type_name, expected, actual } => write!(f, "AtomData `{type_name}` has {actual} rows; expected {expected}"),
            Self::DefaultBackfillFailed { type_name, expected, actual } => write!(f, "AtomData `{type_name}` default backfill produced {actual} rows; expected {expected}"),
        }
    }
}

impl std::error::Error for AtomDataRegistrationError {}

/// A particle-store operation could not preserve the core/extension row
/// invariant.  Receiving is fallible because `AtomData::unpack` predates this
/// boundary and cannot return an error itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParticleStoreError {
    /// The core part of a received particle is incomplete.
    TruncatedCoreRecord,
    /// An extension panicked, over-read, or failed to append one aligned row.
    MalformedExtensionRecord,
    /// A caller addressed a ghost/nonexistent local row or supplied a non-bijection.
    InvalidStructuralOperation,
}

impl std::fmt::Display for ParticleStoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TruncatedCoreRecord => {
                write!(f, "particle payload is shorter than a core record")
            }
            Self::MalformedExtensionRecord => write!(f, "particle extension record is malformed"),
            Self::InvalidStructuralOperation => {
                write!(f, "invalid particle-store structural operation")
            }
        }
    }
}

impl std::error::Error for ParticleStoreError {}

/// Assert the particle-store row and ownership invariant at a phase boundary in debug builds.
#[cfg(debug_assertions)]
pub(crate) fn debug_assert_particle_invariant(
    atoms: &Atom,
    registry: &AtomDataRegistry,
    boundary: &str,
) {
    let rows = atoms.len();
    let ownership = (atoms.nlocal as usize).checked_add(atoms.nghost as usize) == Some(rows);
    assert!(
        atoms.validate_rows() && registry.validate_rows(rows) && ownership,
        "particle invariant violated at {boundary}: core_rows={rows}, nlocal={}, nghost={}, extensions_aligned={}",
        atoms.nlocal,
        atoms.nghost,
        registry.validate_rows(rows),
    );
}

#[cfg(not(debug_assertions))]
#[inline]
pub(crate) fn debug_assert_particle_invariant(
    _atoms: &Atom,
    _registry: &AtomDataRegistry,
    _boundary: &str,
) {
}

// ── AtomDataRegistry ─────────────────────────────────────────────────────────

/// Dynamic registry of [`AtomData`] extensions, keyed by `TypeId`.
pub struct AtomDataRegistry {
    stores: Vec<(TypeId, RefCell<Box<dyn AtomData>>)>,
    /// Indices into `stores` of extensions that actually carry forward-comm data
    /// (`forward_comm_size() > 0`). The per-step ghost forward comm iterates only
    /// these, so no-op stores (e.g. tangential history) cost neither a `RefCell`
    /// borrow nor a virtual `pack_forward`/`unpack_forward` dispatch per atom.
    /// Rebuilt on every [`register`](Self::register); stores never change after setup.
    forward_stores: Vec<usize>,
    /// Indices into `stores` with reverse-comm data (`reverse_comm_size() > 0`).
    reverse_stores: Vec<usize>,
    saved_values: RefCell<SavedValues>,
    loaded_values: RefCell<Option<SavedValues>>,
}

/// State of plugins that is not per atom, by plugin name, as a checkpoint holds it.
pub type SavedValues = BTreeMap<String, Vec<f64>>;

impl Default for AtomDataRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl AtomDataRegistry {
    /// Whether an extension of the specified concrete type is registered.
    ///
    /// This supports typed query preparation; ordinary callers should use
    /// [`get`](Self::get) or [`get_mut`](Self::get_mut).
    pub(crate) fn has_type(&self, id: TypeId) -> bool {
        self.stores.iter().any(|(stored, _)| *stored == id)
    }
    /// Create an empty registry with no extensions registered.
    pub fn new() -> Self {
        AtomDataRegistry {
            stores: Vec::new(),
            forward_stores: Vec::new(),
            reverse_stores: Vec::new(),
            saved_values: RefCell::default(),
            loaded_values: RefCell::default(),
        }
    }

    /// Sets what the next checkpoint holds for the plugin `name`.
    pub fn save_values(&self, name: &str, values: &[f64]) {
        let mut saved = self.saved_values.borrow_mut();
        let entry = saved.entry(name.to_string()).or_default();
        entry.clear();
        entry.extend_from_slice(values);
    }

    /// Everything set by [`save_values`](Self::save_values).
    pub fn saved_values(&self) -> SavedValues {
        self.saved_values.borrow().clone()
    }

    /// Offers the values of a loaded checkpoint to the plugins; empty for an older checkpoint.
    pub fn set_loaded_values(&self, values: SavedValues) {
        *self.loaded_values.borrow_mut() = Some(values);
    }

    /// The values of the loaded checkpoint; `None` if this run did not load one.
    pub fn loaded_values(&self) -> Option<SavedValues> {
        self.loaded_values.borrow().clone()
    }

    /// Register an extension against the supplied live core store.
    ///
    /// Unlike the internal registration primitive, this API never accepts a
    /// caller-provided row count: the required count comes directly from
    /// `atoms`.  Use it only while setting up a matched Atom/registry pair;
    /// regular plugin setup should prefer [`register_atom_data!`].
    pub fn register_for_atoms<T: AtomData + 'static>(
        &mut self,
        data: T,
        atoms: &Atom,
    ) -> Result<(), AtomDataRegistrationError> {
        self.try_register(data, atoms.len())
    }

    /// Register a new extension, enforcing one row for every current atom.
    /// Empty stores are default-filled; nonempty stores must already match.
    pub(crate) fn try_register<T: AtomData + 'static>(
        &mut self,
        mut data: T,
        atom_count: usize,
    ) -> Result<(), AtomDataRegistrationError> {
        let id = TypeId::of::<T>();
        for (existing_id, _) in &self.stores {
            if *existing_id == id {
                return Err(AtomDataRegistrationError::Duplicate {
                    type_name: std::any::type_name::<T>(),
                });
            }
        }
        if data.is_empty() {
            for _ in 0..atom_count {
                // SAFETY: registration is the only public setup boundary; it
                // backfills this new extension to the already-fixed core row
                // count before publishing it in the registry.
                unsafe { data.push_default() };
            }
            match data.validate_rows(atom_count) {
                Ok(()) => {}
                Err(AtomDataRegistrationError::RowCountMismatch { actual, .. }) => {
                    return Err(AtomDataRegistrationError::DefaultBackfillFailed {
                        type_name: std::any::type_name::<T>(),
                        expected: atom_count,
                        actual,
                    });
                }
                Err(error) => return Err(error),
            }
        } else {
            data.validate_rows(atom_count)?;
        }
        self.stores.push((id, RefCell::new(Box::new(data))));
        self.rebuild_comm_caches();
        Ok(())
    }

    /// Recompute which stores carry forward / reverse comm data. Called at
    /// registration time (rare); the result is consumed by the per-atom comm
    /// hot path to skip no-op stores.
    fn rebuild_comm_caches(&mut self) {
        self.forward_stores = (0..self.stores.len())
            .filter(|&i| self.stores[i].1.borrow().forward_comm_size() > 0)
            .collect();
        self.reverse_stores = (0..self.stores.len())
            .filter(|&i| self.stores[i].1.borrow().reverse_comm_size() > 0)
            .collect();
    }

    /// Borrow a registered [`AtomData`] extension immutably, or `None` if not registered.
    pub fn get<T: AtomData + 'static>(&self) -> Option<Ref<'_, T>> {
        let id = TypeId::of::<T>();
        self.stores
            .iter()
            .find(|(tid, _)| *tid == id)
            .map(|(_, cell)| {
                Ref::map(cell.borrow(), |b| {
                    b.as_any()
                        .downcast_ref::<T>()
                        .expect("AtomData downcast failed — type mismatch (this is a bug in SOIL)")
                })
            })
    }

    /// Borrow a registered [`AtomData`] extension mutably, or `None` if not registered.
    /// Existing-row values remain mutable for force and analysis kernels. The
    /// row-changing [`AtomData`] callbacks remain unsafe, so a safe registry
    /// borrow cannot desynchronize this extension from the core store.
    ///
    /// ```compile_fail
    /// use soil_core::{AtomData, AtomDataRegistry, BondStore};
    /// let registry = AtomDataRegistry::new();
    /// registry.get_mut::<BondStore>().unwrap().truncate(0);
    /// ```
    pub fn get_mut<T: AtomData + 'static>(&self) -> Option<RefMut<'_, T>> {
        let id = TypeId::of::<T>();
        self.stores
            .iter()
            .find(|(tid, _)| *tid == id)
            .map(|(_, cell)| {
                RefMut::map(cell.borrow_mut(), |b| {
                    b.as_any_mut()
                        .downcast_mut::<T>()
                        .expect("AtomData downcast failed — type mismatch (this is a bug in SOIL)")
                })
            })
    }

    /// Borrow a registered [`AtomData`] extension immutably, panicking with
    /// `context` if it is not registered. Use when the extension is a hard
    /// requirement (its plugin should have registered it during setup).
    pub fn expect<T: AtomData + 'static>(&self, context: &str) -> Ref<'_, T> {
        self.get::<T>().unwrap_or_else(|| {
            panic!(
                "{}: '{}' not registered. Ensure the plugin is added.",
                context,
                std::any::type_name::<T>()
            )
        })
    }

    /// Borrow a registered [`AtomData`] extension mutably, panicking with
    /// `context` if it is not registered. Mutable counterpart of [`expect`](Self::expect).
    pub fn expect_mut<T: AtomData + 'static>(&self, context: &str) -> RefMut<'_, T> {
        self.get_mut::<T>().unwrap_or_else(|| {
            panic!(
                "{}: '{}' not registered. Ensure the plugin is added.",
                context,
                std::any::type_name::<T>()
            )
        })
    }

    /// Truncate all registered extensions to `n` atoms (used when removing ghosts).
    ///
    /// Structural operation: kept crate-private so it can only be paired with
    /// the corresponding core operation by [`ParticleStore`].
    pub(crate) fn truncate_all(&self, n: usize) {
        for (_, cell) in &self.stores {
            // SAFETY: ParticleStore pairs this registry-wide operation with
            // the matching core structural transaction.
            unsafe { cell.borrow_mut().truncate(n) };
        }
    }

    /// Append one default row to every registered extension.
    fn push_default_all(&self) {
        for (_, cell) in &self.stores {
            // SAFETY: called only from ParticleStore's core+extension
            // transaction.
            unsafe { cell.borrow_mut().push_default() };
        }
    }

    /// Reserve capacity in each extension alongside the core SoA.
    pub(crate) fn reserve_all(&self, additional: usize) {
        for (_, cell) in &self.stores {
            cell.borrow_mut().reserve(additional);
        }
    }

    /// True when every extension has one row per core particle.
    pub fn validate_rows(&self, expected: usize) -> bool {
        self.stores
            .iter()
            .all(|(_, cell)| cell.borrow().len() == expected)
    }

    /// Checks that every column of every extension has `expected` rows.
    fn validate_columns(&self, expected: usize) -> Result<(), AtomDataRegistrationError> {
        let mut stores = self.stores.iter();
        stores.try_for_each(|(_, cell)| cell.borrow().validate_rows(expected))
    }

    /// Panics if an extension has fewer than `before` rows.
    fn assert_no_rows_lost(&self, before: usize) {
        for (_, cell) in &self.stores {
            let store = cell.borrow();
            if store.len() < before {
                let error = store.validate_rows(before).err();
                let type_name = match &error {
                    Some(AtomDataRegistrationError::RowCountMismatch { type_name, .. }) => {
                        type_name
                    }
                    _ => "an extension",
                };
                panic!(
                    "`{type_name}` removed rows while a particle was added: {} of {before} are \
                     left. AtomData::push_default may only add a row.",
                    store.len()
                );
            }
        }
    }

    /// Bits of all packed values of row `i`.
    #[cfg(debug_assertions)]
    fn row_bits(&self, i: Option<usize>) -> Vec<u64> {
        let mut row = Vec::new();
        if let Some(i) = i {
            self.pack_all(i, &mut row);
        }
        row.into_iter().map(f64::to_bits).collect()
    }

    /// Capture every extension before a fallible structural operation.
    fn snapshot(&self) -> Vec<Box<dyn AtomData>> {
        self.stores
            .iter()
            .map(|(_, cell)| cell.borrow().snapshot())
            .collect()
    }

    /// Restore a captured extension snapshot without calling an extension's
    /// packing or decoding hooks.
    fn restore(&self, snapshot: Vec<Box<dyn AtomData>>) {
        assert_eq!(snapshot.len(), self.stores.len());
        for ((_, cell), saved) in self.stores.iter().zip(snapshot) {
            *cell.borrow_mut() = saved;
        }
    }

    /// Remove atom at index `i` from all registered extensions via swap-remove.
    pub(crate) fn swap_remove_all(&self, i: usize) {
        for (_, cell) in &self.stores {
            // SAFETY: ParticleStore mirrors this in every core column.
            unsafe { cell.borrow_mut().swap_remove(i) };
        }
    }

    /// Pack all extension fields for atom `i` into `buf` (exchange/border comm).
    pub(crate) fn pack_all(&self, i: usize, buf: &mut Vec<f64>) {
        for (_, cell) in &self.stores {
            cell.borrow().pack(i, buf);
        }
    }

    /// Unpack one atom's extension fields from `buf`. Returns total `f64`s consumed.
    pub(crate) fn unpack_all(&self, buf: &[f64]) -> usize {
        let mut pos = 0;
        for (_, cell) in &self.stores {
            // SAFETY: ParticleStore contains this legacy decoder behind an
            // all-or-nothing transaction.
            pos += unsafe { cell.borrow_mut().unpack(&buf[pos..]) };
        }
        pos
    }

    /// Decode one extension record while containing the legacy infallible
    /// callback boundary. A failed decoder is rolled back to `expected_rows`.
    fn unpack_one(&self, expected_rows: usize, buf: &[f64]) -> Result<usize, ParticleStoreError> {
        let decoded = catch_unwind(AssertUnwindSafe(|| self.unpack_all(buf)));
        match decoded {
            Ok(used) if used == buf.len() && self.validate_rows(expected_rows + 1) => Ok(used),
            _ => {
                self.truncate_all(expected_rows);
                Err(ParticleStoreError::MalformedExtensionRecord)
            }
        }
    }

    /// Reorder all extensions with caller-owned cycle scratch.
    pub(crate) fn apply_permutation_all_with_scratch(
        &self,
        perm: &[usize],
        n: usize,
        visited: &mut Vec<bool>,
    ) {
        for (_, cell) in &self.stores {
            // SAFETY: ParticleStore validates and applies this same
            // permutation to all core and extension columns.
            unsafe {
                cell.borrow_mut()
                    .apply_permutation_with_scratch(perm, n, visited)
            };
        }
    }

    /// Pack forward-comm fields for atom `i`. Iterates only stores with
    /// forward-comm data (no-op stores contribute zero bytes anyway, so skipping
    /// them is byte-identical — it just drops the wasted borrow + dispatch).
    pub fn pack_forward_all(&self, i: usize, buf: &mut Vec<f64>) {
        for &si in &self.forward_stores {
            self.stores[si].1.borrow().pack_forward(i, buf);
        }
    }

    /// Unpack forward-comm fields for atom `i`. Returns total `f64`s consumed.
    /// Mirrors [`pack_forward_all`](Self::pack_forward_all) (same store set, same order).
    pub fn unpack_forward_all(&self, i: usize, buf: &[f64]) -> usize {
        let mut pos = 0;
        for &si in &self.forward_stores {
            pos += self.stores[si]
                .1
                .borrow_mut()
                .unpack_forward(i, &buf[pos..]);
        }
        pos
    }

    /// Pack reverse-comm fields (e.g. torque) for atom `i`. Iterates only stores
    /// with reverse-comm data.
    pub fn pack_reverse_all(&self, i: usize, buf: &mut Vec<f64>) {
        for &si in &self.reverse_stores {
            self.stores[si].1.borrow().pack_reverse(i, buf);
        }
    }

    /// Unpack reverse-comm fields for atom `i`. Returns total `f64`s consumed.
    /// Mirrors [`pack_reverse_all`](Self::pack_reverse_all) (same store set, same order).
    pub fn unpack_reverse_all(&self, i: usize, buf: &[f64]) -> usize {
        let mut pos = 0;
        for &si in &self.reverse_stores {
            pos += self.stores[si]
                .1
                .borrow_mut()
                .unpack_reverse(i, &buf[pos..]);
        }
        pos
    }

    /// Zero per-step accumulators (e.g. torque) in all extensions for atoms `0..n`.
    pub fn zero_all(&self, n: usize) {
        for (_, cell) in &self.stores {
            cell.borrow_mut().zero(n);
        }
    }

    /// Total number of `f64`s per atom in forward comm across all extensions.
    pub fn forward_comm_size(&self) -> usize {
        self.stores
            .iter()
            .map(|(_, cell)| cell.borrow().forward_comm_size())
            .sum()
    }

    /// Total number of `f64`s per atom in reverse comm across all extensions.
    pub fn reverse_comm_size(&self) -> usize {
        self.stores
            .iter()
            .map(|(_, cell)| cell.borrow().reverse_comm_size())
            .sum()
    }

    /// Pack all local atoms for restart file serialization.
    /// Returns one `Vec<f64>` per extension with [`AtomData::in_restart_buffers`].
    pub fn pack_all_for_restart(&self, nlocal: usize) -> Vec<Vec<f64>> {
        self.stores
            .iter()
            .filter(|(_, cell)| cell.borrow().in_restart_buffers())
            .map(|(_, cell)| {
                let store = cell.borrow();
                let mut buf = Vec::new();
                for i in 0..nlocal {
                    store.pack(i, &mut buf);
                }
                buf
            })
            .collect()
    }

    /// Decode an exact restart row count, rejecting under- and over-consumption.
    fn unpack_restart_rows(&self, expected_rows: usize, buffers: &[Vec<f64>]) -> bool {
        let mut buffers = buffers.iter();
        for (_, cell) in &self.stores {
            let mut store = cell.borrow_mut();
            // SAFETY: called inside `ParticleStore::replace_from_restart`, which
            // snapshots extensions and restores them on any failure.
            unsafe { store.truncate(0) };
            if !store.in_restart_buffers() {
                for _ in 0..expected_rows {
                    // SAFETY: called inside `ParticleStore::replace_from_restart`, which
                    // validates row counts and restores the snapshot on failure.
                    unsafe { store.push_default() };
                }
                continue;
            }
            let Some(buf) = buffers.next() else {
                return false;
            };
            let mut pos = 0;
            for _ in 0..expected_rows {
                // SAFETY: called inside `ParticleStore::replace_from_restart`, which
                // validates row counts and restores the snapshot on failure.
                let used = unsafe { store.unpack(&buf[pos..]) };
                if used == 0 || used > buf.len().saturating_sub(pos) {
                    return false;
                }
                pos += used;
            }
            if pos != buf.len() || store.len() != expected_rows {
                return false;
            }
        }
        buffers.next().is_none() && self.validate_rows(expected_rows)
    }
}

// ── Atom Vec field macro ─────────────────────────────────────────────────────

/// Enumerates all per-atom Vec fields with their element types.
/// Pass a callback macro name; it receives the full list as
/// `(field, Type), ...` and can generate code uniformly.
#[macro_export]
macro_rules! for_each_atom_vec {
    ($callback:ident) => {
        $callback! {
            (tag, u32),
            (atom_type, u32),
            (origin_index, i32),
            (is_ghost, bool),
            (pos, [Real; 3]),
            (vel, [Real; 3]),
            (force, [Accum; 3]),
            (cutoff_radius, Real),
            (mass, Real),
            (inv_mass, Real),
            (image, [i32; 3]),
        }
    };
}

// ── Atom ──────────────────────────────────────────────────────────────────────

/// Slice-shaped public SoA storage: hot kernels can update existing rows, but
/// structural edits cannot bypass [`ParticleStore`].
///
/// ```compile_fail
/// use soil_core::Atom;
/// let mut atoms = Atom::new();
/// atoms.pos.push([0.0; 3]);
/// ```
///
/// ```compile_fail
/// use soil_core::Atom;
/// let mut atoms = Atom::new();
/// atoms.pos.reverse();
/// ```
///
/// ```compile_fail
/// use soil_core::Atom;
/// let mut atoms = Atom::new();
/// atoms.pos.swap(0, 1);
/// ```
///
/// ```compile_fail
/// use soil_core::Atom;
/// let mut atoms = Atom::new();
/// atoms.pos.rotate_left(1);
/// ```
///
/// ```compile_fail
/// use soil_core::Atom;
/// let mut atoms = Atom::new();
/// atoms.push_test_atom(1, [0.0; 3], 1.0, 1.0);
/// ```
///
/// ```compile_fail
/// use soil_core::Atom;
/// let mut atoms = Atom::new();
/// atoms.nlocal = 1;
/// ```
///
/// ```compile_fail
/// use soil_core::Atom;
/// let mut atoms = Atom::new();
/// atoms.nghost = 1;
/// ```
///
/// ```compile_fail
/// use soil_core::AtomColumn;
/// let _column = AtomColumn::from_vec_unchecked(vec![[0.0; 3]]);
/// ```
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AtomColumn<T>(Vec<T>);
impl<T> Deref for AtomColumn<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.0
    }
}
impl<T, I> Index<I> for AtomColumn<T>
where
    Vec<T>: Index<I>,
{
    type Output = <Vec<T> as Index<I>>::Output;

    fn index(&self, index: I) -> &Self::Output {
        &self.0[index]
    }
}
impl<T> IndexMut<usize> for AtomColumn<T> {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.0[index]
    }
}
impl<T: PartialEq> PartialEq<Vec<T>> for AtomColumn<T> {
    fn eq(&self, other: &Vec<T>) -> bool {
        self.0 == *other
    }
}
impl<T: PartialEq> PartialEq<AtomColumn<T>> for Vec<T> {
    fn eq(&self, other: &AtomColumn<T>) -> bool {
        *self == other.0
    }
}
impl<T> AtomColumn<T> {
    /// Returns a raw mutable pointer for allocation-free kernels.
    ///
    /// # Safety
    ///
    /// The pointer may only be used to update rows already present in this
    /// column.  It must not be used to construct a slice with a different row
    /// count or to perform a structural operation; use [`ParticleStore`] for
    /// those operations.
    pub unsafe fn as_mut_ptr(&mut self) -> *mut T {
        self.0.as_mut_ptr()
    }

    /// Iterate existing rows mutably without exposing structural operations.
    pub fn iter_mut(&mut self) -> std::slice::IterMut<'_, T> {
        self.0.iter_mut()
    }

    /// Mutably access one existing row without exposing structural operations.
    pub fn get_mut(&mut self, index: usize) -> Option<&mut T> {
        self.0.get_mut(index)
    }

    fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.0
    }

    fn push(&mut self, value: T) {
        self.0.push(value);
    }
    fn truncate(&mut self, len: usize) {
        self.0.truncate(len);
    }
    fn swap_remove(&mut self, index: usize) -> T {
        self.0.swap_remove(index)
    }
    fn reserve(&mut self, additional: usize) {
        self.0.reserve(additional);
    }
}

/// Struct-of-arrays storage for all per-atom fields (position, velocity, force, etc.).
#[derive(Clone)]
pub struct Atom {
    /// Total number of atoms across all ranks (global count).
    pub(crate) natoms: u64,
    /// Number of local atoms this rank owns; they occupy indices `0..nlocal`.
    pub(crate) nlocal: u32,
    /// Number of ghost atoms (halo copies); they occupy `nlocal..nlocal+nghost`.
    pub(crate) nghost: u32,
    /// Local atoms removed at fixed faces since the run started.
    pub(crate) removed: u64,

    /// Number of distinct atom types in the simulation.
    pub ntypes: usize,

    /// Integration timestep.
    pub dt: f64,

    /// Globally unique atom identifier (persists across migration/restart).
    pub tag: AtomColumn<u32>,
    /// Per-atom type index in `0..ntypes`.
    pub atom_type: AtomColumn<u32>,
    /// For a ghost, the local index of its owner atom on the sending rank
    /// (set during border packing so reverse comm can accumulate back).
    pub origin_index: AtomColumn<i32>,
    /// `true` for ghost (halo) atoms, `false` for locally owned atoms.
    pub is_ghost: AtomColumn<bool>,

    // Interleaved arrays: field[i] = [x, y, z]
    /// Position `[x, y, z]` per atom.
    pub pos: AtomColumn<[Real; 3]>,
    /// Velocity `[vx, vy, vz]` per atom.
    pub vel: AtomColumn<[Real; 3]>,
    /// Force accumulator `[fx, fy, fz]` per atom (zeroed each step before force systems).
    pub force: AtomColumn<[Accum; 3]>,

    /// Per-atom interaction cutoff radius; feeds the neighbor skin/ghost-cutoff chain.
    pub cutoff_radius: AtomColumn<Real>,
    /// Per-atom mass.
    pub mass: AtomColumn<Real>,
    /// Cached reciprocal mass `1/mass` (kept in sync with `mass`; avoids per-step division).
    pub inv_mass: AtomColumn<Real>,
    /// PBC image flags: number of times atom has crossed each periodic boundary.
    pub image: AtomColumn<[i32; 3]>,
}

/// All core columns required to restore a local, ghost-free atom store via [`ParticleStore::replace_from_restart_rows`].
#[derive(Debug, Default)]
pub struct LocalAtomRows {
    /// Globally unique particle tags.
    pub tag: Vec<u32>,
    /// Per-particle type indices.
    pub atom_type: Vec<u32>,
    /// Particle positions.
    pub pos: Vec<[Real; 3]>,
    /// Particle velocities.
    pub vel: Vec<[Real; 3]>,
    /// Particle force accumulators.
    pub force: Vec<[Accum; 3]>,
    /// Particle masses.
    pub mass: Vec<Real>,
    /// Per-particle interaction cutoff radii.
    pub cutoff_radius: Vec<Real>,
}

impl Default for Atom {
    fn default() -> Self {
        Self::new()
    }
}

macro_rules! impl_atom_new {
    ( $( ($field:ident, $ty:ty) ),* $(,)? ) => {
        /// Create an empty `Atom` store (no atoms; `ntypes = 1`, `dt = 1.0`).
        pub fn new() -> Self {
            Atom {
                natoms: 0,
                nlocal: 0,
                nghost: 0,
                removed: 0,
                ntypes: 1,
                dt: 1.0,
                $( $field: AtomColumn::default(), )*
            }
        }
    };
}

macro_rules! impl_atom_swap_remove {
    ( $( ($field:ident, $ty:ty) ),* $(,)? ) => {
        /// Remove the atom at index `i` from every field array by swapping in the
        /// last element. **Must** be mirrored on the [`AtomDataRegistry`] via
        /// [`swap_remove_all`](AtomDataRegistry::swap_remove_all) to keep the
        /// parallel arrays aligned.
        pub(crate) fn swap_remove(&mut self, i: usize) {
            $( self.$field.swap_remove(i); )*
        }
    };
}

macro_rules! impl_atom_truncate_to {
    ( $( ($field:ident, $ty:ty) ),* $(,)? ) => {
        fn truncate_to(&mut self, n: usize) {
            $( self.$field.truncate(n); )*
        }
    };
}

macro_rules! impl_atom_reserve {
    ( $( ($field:ident, $ty:ty) ),* $(,)? ) => {
        /// Reserve capacity for `additional` more atoms in every field array
        /// (avoids repeated reallocation when bulk-inserting).
        pub(crate) fn reserve(&mut self, additional: usize) {
            $( self.$field.reserve(additional); )*
        }
    };
}

macro_rules! impl_atom_validate_rows {
    ( $( ($field:ident, $ty:ty) ),* $(,)? ) => {
        /// Whether every core struct-of-arrays column has the same row count.
        ///
        /// `Atom::len()` is defined by the position column, so callers that
        /// construct a replacement atom from an external representation must
        /// check the other columns explicitly before installing it.
        pub fn validate_rows(&self) -> bool {
            let expected = self.pos.len();
            $( self.$field.len() == expected )&&*
        }
    };
}

macro_rules! impl_atom_apply_permutation {
    ( $( ($field:ident, $ty:ty) ),* $(,)? ) => {
        /// Reorder the first `n` atoms using caller-owned cycle scratch.
        pub(crate) fn apply_permutation_with_scratch(
            &mut self,
            perm: &[usize],
            n: usize,
            visited: &mut Vec<bool>,
        ) {
            $( apply_permutation_in_place(self.$field.as_mut_slice(), perm, n, visited); )*
        }
    };
}

impl Atom {
    for_each_atom_vec!(impl_atom_new);
    for_each_atom_vec!(impl_atom_swap_remove);
    for_each_atom_vec!(impl_atom_truncate_to);
    for_each_atom_vec!(impl_atom_reserve);
    for_each_atom_vec!(impl_atom_validate_rows);
    for_each_atom_vec!(impl_atom_apply_permutation);

    /// Build a local, ghost-free `Atom` from decoded rows.
    fn from_local_rows(
        natoms: u64,
        dt: f64,
        rows: LocalAtomRows,
    ) -> Result<Self, ParticleStoreError> {
        let n = rows.tag.len();
        if rows.atom_type.len() != n
            || rows.pos.len() != n
            || rows.vel.len() != n
            || rows.force.len() != n
            || rows.mass.len() != n
            || rows.cutoff_radius.len() != n
            || u32::try_from(n).is_err()
        {
            return Err(ParticleStoreError::InvalidStructuralOperation);
        }

        let inv_mass = rows.mass.iter().map(|&mass| 1.0 / mass).collect();
        Ok(Self {
            natoms,
            nlocal: n as u32,
            nghost: 0,
            removed: 0,
            ntypes: 1,
            dt,
            tag: AtomColumn(rows.tag),
            atom_type: AtomColumn(rows.atom_type),
            origin_index: AtomColumn(vec![0; n]),
            is_ghost: AtomColumn(vec![false; n]),
            pos: AtomColumn(rows.pos),
            vel: AtomColumn(rows.vel),
            force: AtomColumn(rows.force),
            cutoff_radius: AtomColumn(rows.cutoff_radius),
            mass: AtomColumn(rows.mass),
            inv_mass: AtomColumn(inv_mass),
            image: AtomColumn(vec![[0; 3]; n]),
        })
    }

    /// Total number of atoms (local + ghost) currently stored.
    pub fn len(&self) -> usize {
        self.pos.len()
    }

    /// Atoms this rank has removed since the start because they were outside a fixed face.
    pub fn removed_at_fixed_faces(&self) -> u64 {
        self.removed
    }

    /// Global particle count last supplied by the owning collective.
    pub fn natoms(&self) -> u64 {
        self.natoms
    }

    /// Update the reporting count obtained from an external collective.
    ///
    /// Unlike the local/ghost partition, this value does not select or relabel
    /// rows and is therefore safe to refresh independently.
    pub fn set_global_natoms(&mut self, natoms: u64) {
        self.natoms = natoms;
    }

    /// Number of locally owned rows at the front of the store.
    pub fn nlocal(&self) -> u32 {
        self.nlocal
    }

    /// Number of ghost rows in the suffix of the store.
    pub fn nghost(&self) -> u32 {
        self.nghost
    }

    /// Set the ownership partition for a core-only fixture.
    ///
    /// # Safety
    ///
    /// The caller must ensure all registered extension columns have the same
    /// length and that `nlocal + nghost == self.len()`.
    pub unsafe fn set_layout_unchecked(&mut self, nlocal: u32, nghost: u32, natoms: u64) {
        self.nlocal = nlocal;
        self.nghost = nghost;
        self.natoms = natoms;
    }

    /// Returns true if no atoms are stored.
    pub fn is_empty(&self) -> bool {
        self.pos.is_empty()
    }

    /// Dimension-indexed position access for border detection.
    pub fn pos_component(&self, i: usize, dim: usize) -> f64 {
        real_to_f64(self.pos[i][dim])
    }

    /// Returns the highest global tag among all stored atoms, or 0 if empty.
    pub fn get_max_tag(&self) -> u32 {
        self.tag.iter().cloned().max().unwrap_or(0)
    }

    /// Shared packing logic: writes [`ATOM_PACK_SIZE`] `f64`s for atom `i` into `buf`,
    /// with caller-supplied origin_index, position offset, and velocity offset.
    ///
    /// `vel_offset` is the Lees–Edwards streaming-velocity jump applied to ghost
    /// copies that wrap across a moving (sheared) periodic face; it is `[0;3]` for
    /// ordinary ghosts and for exchanged (migrated) atoms.
    fn pack_atom_inner(
        &self,
        i: usize,
        origin_index_val: f64,
        pos_offset: [f64; 3],
        vel_offset: [f64; 3],
        buf: &mut Vec<f64>,
    ) {
        buf.push(self.tag[i] as f64);
        buf.push(origin_index_val);
        buf.push(real_to_f64(self.cutoff_radius[i]));
        buf.push(self.atom_type[i] as f64);
        buf.push(real_to_f64(self.pos[i][0]) + pos_offset[0]);
        buf.push(real_to_f64(self.pos[i][1]) + pos_offset[1]);
        buf.push(real_to_f64(self.pos[i][2]) + pos_offset[2]);
        buf.push(real_to_f64(self.vel[i][0]) + vel_offset[0]);
        buf.push(real_to_f64(self.vel[i][1]) + vel_offset[1]);
        buf.push(real_to_f64(self.vel[i][2]) + vel_offset[2]);
        buf.push(accum_to_f64(self.force[i][0]));
        buf.push(accum_to_f64(self.force[i][1]));
        buf.push(accum_to_f64(self.force[i][2]));
        buf.push(real_to_f64(self.mass[i]));
        buf.push(self.image[i][0] as f64);
        buf.push(self.image[i][1] as f64);
        buf.push(self.image[i][2] as f64);
    }

    /// Pack atom `i` for MPI exchange (migration to another rank). Sets origin_index to 0.
    pub(crate) fn pack_exchange(&self, i: usize, buf: &mut Vec<f64>) {
        self.pack_atom_inner(i, 0.0, [0.0; 3], [0.0; 3], buf);
    }

    /// Pack atom `i` as a ghost for border communication, applying a periodic
    /// position shift and (for sheared periodic faces) a velocity shift.
    /// Stores the local index as `origin_index` so reverse comm can accumulate forces back.
    pub(crate) fn pack_border(
        &mut self,
        i: usize,
        change_pos: [f64; 3],
        vel_offset: [f64; 3],
        buf: &mut Vec<f64>,
    ) {
        self.pack_atom_inner(i, i as f64, change_pos, vel_offset, buf);
    }

    /// Unpack one atom from `buf` (ghost or exchanged). Returns [`ATOM_PACK_SIZE`].
    pub(crate) fn unpack_atom(&mut self, buf: &[f64], is_ghost: bool) -> usize {
        self.tag.push(buf[0] as u32);
        self.origin_index.push(buf[1] as i32);
        self.cutoff_radius.push(buf[2] as Real);
        self.atom_type.push(buf[3] as u32);
        self.pos
            .push([buf[4] as Real, buf[5] as Real, buf[6] as Real]);
        self.vel
            .push([buf[7] as Real, buf[8] as Real, buf[9] as Real]);
        self.force
            .push([buf[10] as Accum, buf[11] as Accum, buf[12] as Accum]);
        self.mass.push(buf[13] as Real);
        self.inv_mass.push((1.0 / buf[13]) as Real);
        self.image
            .push([buf[14] as i32, buf[15] as i32, buf[16] as i32]);
        self.is_ghost.push(is_ghost);
        ATOM_PACK_SIZE
    }

    /// Internal test-only core-row helper.
    ///
    /// # Safety
    ///
    /// This bypasses the synchronized [`ParticleStore`] transaction and must
    /// only be used when there are no registered extensions, followed by the
    /// caller setting a matching ownership partition. Production code must use
    /// `ParticleStore::push_default_local`.
    unsafe fn push_test_atom_unchecked(&mut self, tag: u32, pos: [f64; 3], radius: f64, mass: f64) {
        self.tag.push(tag);
        self.atom_type.push(0);
        self.origin_index.push(0);
        self.pos
            .push([pos[0] as Real, pos[1] as Real, pos[2] as Real]);
        self.vel.push([0.0; 3]);
        self.force.push([0.0; 3]);
        self.mass.push(mass as Real);
        self.inv_mass.push((1.0 / mass) as Real);
        self.cutoff_radius.push(radius as Real);
        self.image.push([0, 0, 0]);
        self.is_ghost.push(false);
    }

    /// Internal test-only core-row helper.
    ///
    /// # Safety
    ///
    /// This bypasses the synchronized [`ParticleStore`] transaction and must
    /// only be used when there are no registered extensions, followed by the
    /// caller setting a matching ownership partition. Production code must use
    /// `ParticleStore::push_default_local`.
    #[cfg(not(test))]
    pub unsafe fn push_test_atom(&mut self, tag: u32, pos: [f64; 3], radius: f64, mass: f64) {
        // SAFETY: caller upholds the preconditions documented on `push_test_atom`.
        unsafe { self.push_test_atom_unchecked(tag, pos, radius, mass) }
    }

    #[cfg(test)]
    pub(crate) fn push_test_atom(&mut self, tag: u32, pos: [f64; 3], radius: f64, mass: f64) {
        // SAFETY: crate tests construct core-only fixtures and set their
        // ownership partition before handing them to a ParticleStore.
        unsafe { self.push_test_atom_unchecked(tag, pos, radius, mass) }
    }

    /// Append one local core row with substrate defaults.
    ///
    /// Particle-method plugins fill method-specific extension columns after
    /// construction.  The facade pairs this with extension `push_default`
    /// calls, so the default row never exists in the core alone.
    fn push_default_row(&mut self) {
        self.tag.push(0);
        self.atom_type.push(0);
        self.origin_index.push(0);
        self.is_ghost.push(false);
        self.pos.push([0.0; 3]);
        self.vel.push([0.0; 3]);
        self.force.push([0.0; 3]);
        self.cutoff_radius.push(0.0);
        self.mass.push(1.0);
        self.inv_mass.push(1.0);
        self.image.push([0; 3]);
    }
}

/// Coordinates structural operations across [`Atom`] and [`AtomDataRegistry`] in lockstep.
pub struct ParticleStore<'a> {
    atoms: &'a mut Atom,
    registry: &'a AtomDataRegistry,
}

impl<'a> ParticleStore<'a> {
    /// Construct a coordinator after checking the parallel-row precondition.
    pub fn new(atoms: &'a mut Atom, registry: &'a AtomDataRegistry) -> Self {
        assert!(
            atoms.validate_rows() && registry.validate_rows(atoms.len()),
            "particle core or extension rows are misaligned"
        );
        Self { atoms, registry }
    }

    /// Read the core SoA from a synchronized store.
    pub fn atoms(&self) -> &Atom {
        self.atoms
    }

    /// Check the complete structural invariant, including ownership partition.
    ///
    /// Row alignment alone is insufficient: a stale `nlocal`/`nghost` pair can
    /// make an otherwise aligned ghost suffix appear locally owned.  Structural
    /// operations must reject that state rather than silently relabelling rows.
    fn has_valid_layout(&self) -> bool {
        self.atoms.validate_rows()
            && self.registry.validate_rows(self.atoms.len())
            && (self.atoms.nlocal as usize).checked_add(self.atoms.nghost as usize)
                == Some(self.atoms.len())
    }

    /// Reserve capacity in both the core and extension stores.
    pub fn reserve(&mut self, additional: usize) {
        self.atoms.reserve(additional);
        self.registry.reserve_all(additional);
    }

    /// Decode and install a complete local restart image atomically with every
    /// registered extension.  The row bundle cannot become a live [`Atom`]
    /// outside this checked transaction.
    pub fn replace_from_restart_rows(
        &mut self,
        natoms: u64,
        dt: f64,
        rows: LocalAtomRows,
        extension_buffers: &[Vec<f64>],
    ) -> Result<(), ParticleStoreError> {
        let replacement = Atom::from_local_rows(natoms, dt, rows)?;
        self.replace_from_restart(replacement, extension_buffers)
    }

    /// Transactionally append `count` locally-owned particles with core
    /// defaults, under one snapshot.
    ///
    /// Same contract as [`push_default_local`](Self::push_default_local), but a
    /// bulk loader pays the O(N) snapshot once instead of once per row, so
    /// reading an N-particle file is O(N) rather than O(N²).
    pub fn push_default_locals(
        &mut self,
        count: usize,
        global_natoms: u64,
    ) -> Result<(), ParticleStoreError> {
        if !self.has_valid_layout() || self.atoms.nghost != 0 {
            return Err(ParticleStoreError::InvalidStructuralOperation);
        }
        if count == 0 {
            return Ok(());
        }
        let expected = self.atoms.len() + count;
        self.reserve(count);
        self.structural_transaction(expected, |atoms, registry| {
            for _ in 0..count {
                atoms.push_default_row();
                registry.push_default_all();
            }
            atoms.nlocal += count as u32;
            atoms.natoms = global_natoms;
        })
    }

    /// Transactionally append one locally-owned particle with core defaults.
    ///
    /// `global_natoms` is supplied by the caller that owns the necessary
    /// collective accounting; a rank-local append must not guess a global
    /// total.  The facade installs that authoritative value only if both core
    /// and every extension accepted their new aligned row.
    ///
    /// The cost does not depend on the number of particles: a failed append is
    /// undone by cutting off the new rows, not from a copy. This relies on
    /// [`AtomData::push_default`] to only add a row.
    ///
    /// # Panics
    ///
    /// If an extension removed rows, because the old state is then lost. Debug
    /// builds also check that the last existing row is unchanged.
    pub fn push_default_local(&mut self, global_natoms: u64) -> Result<(), ParticleStoreError> {
        if !self.has_valid_layout() || self.atoms.nghost != 0 {
            return Err(ParticleStoreError::InvalidStructuralOperation);
        }
        let before = self.atoms.len();
        #[cfg(debug_assertions)]
        let last_row = self.registry.row_bits(before.checked_sub(1));
        let result = catch_unwind(AssertUnwindSafe(|| {
            self.atoms.push_default_row();
            self.registry.push_default_all();
        }));
        let complete = result.is_ok() && self.registry.validate_columns(before + 1).is_ok();
        // Truncation can refill a store that lost rows, so this comes first.
        self.registry.assert_no_rows_lost(before);
        if !complete {
            self.atoms.truncate_to(before);
            self.registry.truncate_all(before);
            if let Err(error) = self.registry.validate_columns(before) {
                panic!("a failed insertion cannot be undone: {error}");
            }
        }
        #[cfg(debug_assertions)]
        assert!(
            self.registry.row_bits(before.checked_sub(1)) == last_row,
            "AtomData::push_default changed a row that existed before"
        );
        if !complete {
            return Err(ParticleStoreError::MalformedExtensionRecord);
        }
        self.atoms.nlocal += 1;
        self.atoms.natoms = global_natoms;
        Ok(())
    }

    /// Replace the complete local core state and its restart extension rows.
    /// Extension buffers are consumed exactly; malformed or panicking decoders
    /// leave both the previous core and every extension untouched.
    pub fn replace_from_restart(
        &mut self,
        replacement: Atom,
        extension_buffers: &[Vec<f64>],
    ) -> Result<(), ParticleStoreError> {
        let expected = replacement.nlocal as usize;
        if !self.has_valid_layout()
            || replacement.nghost != 0
            || replacement.len() != expected
            || !replacement.validate_rows()
        {
            return Err(ParticleStoreError::InvalidStructuralOperation);
        }
        let snapshot = self.registry.snapshot();
        let result = catch_unwind(AssertUnwindSafe(|| {
            self.registry
                .unpack_restart_rows(expected, extension_buffers)
        }));
        if matches!(result, Ok(true)) {
            *self.atoms = replacement;
            Ok(())
        } else {
            self.registry.restore(snapshot);
            Err(ParticleStoreError::MalformedExtensionRecord)
        }
    }

    /// Run a legacy extension callback behind one all-or-nothing boundary.
    /// Snapshot availability is checked before the core is touched, and a
    /// successful-but-malformed callback is treated the same as a panic.
    fn structural_transaction(
        &mut self,
        expected_rows: usize,
        operation: impl FnOnce(&mut Atom, &AtomDataRegistry),
    ) -> Result<(), ParticleStoreError> {
        let snapshot = self.registry.snapshot();
        let core_before = self.atoms.clone();
        let result = catch_unwind(AssertUnwindSafe(|| operation(self.atoms, self.registry)));
        if result.is_ok()
            && self.registry.validate_rows(expected_rows)
            && self.atoms.len() == expected_rows
        {
            return Ok(());
        }
        *self.atoms = core_before;
        self.registry.restore(snapshot);
        Err(ParticleStoreError::MalformedExtensionRecord)
    }

    /// Remove a locally owned row from core and extensions together.
    pub fn swap_remove(&mut self, index: usize) -> Result<(), ParticleStoreError> {
        // `Vec::swap_remove` would pull the final ghost into the local prefix.
        // Full-rebuild ordering discards ghosts before deletions; reject an
        // accidental out-of-order caller rather than corrupting ownership.
        if !self.has_valid_layout() || self.atoms.nghost != 0 || index >= self.atoms.nlocal as usize
        {
            return Err(ParticleStoreError::InvalidStructuralOperation);
        }
        let expected = self.atoms.len() - 1;
        self.structural_transaction(expected, |atoms, registry| {
            atoms.swap_remove(index);
            registry.swap_remove_all(index);
            atoms.nlocal -= 1;
        })
    }

    /// Drop the ghost suffix from core and extensions together.
    pub fn discard_ghosts(&mut self) -> Result<(), ParticleStoreError> {
        if !self.has_valid_layout() {
            return Err(ParticleStoreError::InvalidStructuralOperation);
        }
        let nlocal = self.atoms.nlocal as usize;
        self.structural_transaction(nlocal, |atoms, registry| {
            atoms.truncate_to(nlocal);
            registry.truncate_all(nlocal);
            atoms.nghost = 0;
        })
    }

    /// Begin a full ghost rebuild with a local-only, aligned particle prefix.
    ///
    /// This is the one communication boundary that may reset the ownership
    /// counters.  It first drops an existing ghost suffix transactionally, then
    /// derives `nlocal` from the surviving core rows and clears `nghost`.
    /// Callers therefore never have to update these coupled counters beside the
    /// core/extension structural operation.
    pub fn begin_ghost_rebuild(&mut self) -> Result<(), ParticleStoreError> {
        if !self.has_valid_layout() {
            return Err(ParticleStoreError::InvalidStructuralOperation);
        }
        if self.atoms.nghost > 0 {
            self.discard_ghosts()?;
        }
        self.atoms.nlocal = self.atoms.len() as u32;
        self.atoms.nghost = 0;
        Ok(())
    }

    /// Apply a validated local permutation to all parallel columns.
    pub fn apply_permutation(
        &mut self,
        permutation: &[usize],
        scratch: &mut Vec<bool>,
    ) -> Result<(), ParticleStoreError> {
        let n = self.atoms.nlocal as usize;
        if !self.has_valid_layout() || permutation.len() != n {
            return Err(ParticleStoreError::InvalidStructuralOperation);
        }
        scratch.clear();
        scratch.resize(n, false);
        for &source in permutation {
            if source >= n || std::mem::replace(&mut scratch[source], true) {
                return Err(ParticleStoreError::InvalidStructuralOperation);
            }
        }
        self.structural_transaction(self.atoms.len(), |atoms, registry| {
            atoms.apply_permutation_with_scratch(permutation, n, scratch);
            registry.apply_permutation_all_with_scratch(permutation, n, scratch);
        })
    }

    fn frame_record<F>(buf: &mut Vec<f64>, pack: F)
    where
        F: FnOnce(&mut Vec<f64>),
    {
        let frame = buf.len();
        buf.push(0.0);
        pack(buf);
        buf[frame] = (buf.len() - frame - 1) as f64;
    }

    /// Pack a local migrant as a length-delimited core-plus-extension record.
    pub fn pack_migrant(&self, index: usize, buf: &mut Vec<f64>) -> Result<(), ParticleStoreError> {
        if !self.has_valid_layout() || index >= self.atoms.nlocal as usize {
            return Err(ParticleStoreError::InvalidStructuralOperation);
        }
        Self::frame_record(buf, |buf| {
            self.atoms.pack_exchange(index, buf);
            self.registry.pack_all(index, buf);
        });
        Ok(())
    }

    /// Pack a border ghost record with the same explicit frame used by exchange.
    pub fn pack_border(
        &mut self,
        index: usize,
        change_pos: [f64; 3],
        vel_offset: [f64; 3],
        buf: &mut Vec<f64>,
    ) -> Result<(), ParticleStoreError> {
        if !self.has_valid_layout() || index >= self.atoms.len() {
            return Err(ParticleStoreError::InvalidStructuralOperation);
        }
        Self::frame_record(buf, |buf| {
            self.atoms.pack_border(index, change_pos, vel_offset, buf);
            self.registry.pack_all(index, buf);
        });
        Ok(())
    }

    fn append_received(
        &mut self,
        payload: &[f64],
        ghost: bool,
    ) -> Result<usize, ParticleStoreError> {
        let Some(&length) = payload.first() else {
            return Err(ParticleStoreError::TruncatedCoreRecord);
        };
        if !length.is_finite()
            || length < ATOM_PACK_SIZE as f64
            || length > (usize::MAX - 1) as f64
            || length.fract() != 0.0
        {
            return Err(ParticleStoreError::MalformedExtensionRecord);
        }
        let record_len = length as usize;
        if payload.len() < record_len + 1 {
            return Err(ParticleStoreError::TruncatedCoreRecord);
        }
        let record = &payload[1..=record_len];
        let rows_before = self.atoms.len();
        let extension_used = self
            .registry
            .unpack_one(rows_before, &record[ATOM_PACK_SIZE..])?;
        debug_assert_eq!(ATOM_PACK_SIZE + extension_used, record_len);
        self.atoms.unpack_atom(record, ghost);
        Ok(record_len + 1)
    }

    /// Append a single ghost record. For a variable-width stream, use the
    /// counted batch API so its exact end can be verified.
    pub fn append_ghost(&mut self, payload: &[f64]) -> Result<usize, ParticleStoreError> {
        self.append_records(payload, 1, true)?;
        Ok(payload.len())
    }

    /// Append a single migrated local record.
    pub fn append_migrant(&mut self, payload: &[f64]) -> Result<usize, ParticleStoreError> {
        self.append_records(payload, 1, false)?;
        Ok(payload.len())
    }

    /// Append exactly `count` ghost records, rolling the whole batch back when
    /// a record is bad or the count/payload boundary disagrees.
    pub fn append_ghost_records(
        &mut self,
        payload: &[f64],
        count: usize,
    ) -> Result<(), ParticleStoreError> {
        self.append_records(payload, count, true)
    }

    /// Append exactly `count` migrant records transactionally.
    pub fn append_migrant_records(
        &mut self,
        payload: &[f64],
        count: usize,
    ) -> Result<(), ParticleStoreError> {
        self.append_records(payload, count, false)
    }

    fn append_records(
        &mut self,
        payload: &[f64],
        count: usize,
        ghost: bool,
    ) -> Result<(), ParticleStoreError> {
        // A migrated atom is locally owned.  Appending it after a ghost suffix
        // would put a local row behind ghosts and violate Atom's prefix layout.
        if !self.has_valid_layout() || (!ghost && self.atoms.nghost != 0) {
            return Err(ParticleStoreError::InvalidStructuralOperation);
        }
        let rows_before = self.atoms.len();
        let core_before = self.atoms.clone();
        let extension_before = self.registry.snapshot();
        let result = catch_unwind(AssertUnwindSafe(|| {
            self.reserve(count);
            let mut pos = 0;
            for _ in 0..count {
                let used = self.append_received(&payload[pos..], ghost)?;
                if ghost {
                    self.atoms.nghost += 1;
                } else {
                    self.atoms.nlocal += 1;
                }
                pos += used;
            }
            (pos == payload.len())
                .then_some(())
                .ok_or(ParticleStoreError::MalformedExtensionRecord)
        }));
        if matches!(result, Ok(Ok(())))
            && self.atoms.len() == rows_before + count
            && self.registry.validate_rows(rows_before + count)
        {
            return Ok(());
        }
        *self.atoms = core_before;
        self.registry.restore(extension_before);
        Err(ParticleStoreError::MalformedExtensionRecord)
    }
}

/// Compute kinetic energy over local atoms, optionally filtered by a group mask.
pub fn compute_ke(atoms: &Atom, mask: Option<&[bool]>) -> f64 {
    let nlocal = atoms.nlocal as usize;
    let mut ke = 0.0;
    for i in 0..nlocal {
        if let Some(m) = mask {
            if !m[i] {
                continue;
            }
        }
        let v = atoms.vel[i];
        let (vx, vy, vz) = (real_to_f64(v[0]), real_to_f64(v[1]), real_to_f64(v[2]));
        ke += real_to_f64(atoms.mass[i]) * (vx * vx + vy * vy + vz * vz);
    }
    0.5 * ke
}

// ── Plugin & systems ──────────────────────────────────────────────────────────

/// Registers the [`Atom`] and [`AtomDataRegistry`] resources and per-step force zeroing.
pub struct AtomPlugin;

impl Plugin for AtomPlugin {
    fn build(&self, app: &mut App) {
        app.add_resource(Atom::new())
            .add_resource(AtomDataRegistry::new())
            .add_update_system(
                remove_ghost_atoms.run_if(in_state(CommState::FullRebuild)),
                ParticleSimScheduleSet::PreExchange,
            )
            .add_update_system(
                zero_all_forces,
                ParticleSimScheduleSet::PostInitialIntegration,
            );
    }
}

/// Truncate ghost atoms before the next communication phase.
/// Gated by `run_if(in_state(CommState::FullRebuild))` — only runs on full rebuild steps.
pub fn remove_ghost_atoms(mut atoms: ResMut<Atom>, registry: Res<AtomDataRegistry>) {
    debug_assert_particle_invariant(&atoms, &registry, "pre-rebuild ghost removal");
    ParticleStore::new(&mut atoms, &registry)
        .discard_ghosts()
        .expect("AtomPlugin found misaligned particle columns");
    debug_assert_particle_invariant(&atoms, &registry, "post-rebuild ghost removal");
}

fn zero_all_forces(mut atoms: ResMut<Atom>, registry: Res<AtomDataRegistry>) {
    debug_assert_particle_invariant(&atoms, &registry, "force reset");
    let n = atoms.len();
    atoms
        .force
        .iter_mut()
        .take(n)
        .for_each(|force| *force = [0.0; 3]);
    registry.zero_all(n);
}

#[cfg(test)]
mod tests {
    use super::*;
    use soil_derive::AtomData;
    use std::any::Any;

    #[derive(Default, AtomData)]
    struct DerivedRows {
        #[forward]
        scalar: Vec<f64>,
        #[reverse]
        vector: Vec<[f64; 3]>,
    }

    #[derive(Default)]
    struct ManualRows {
        rows: Vec<f64>,
    }

    impl AtomData for ManualRows {
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }
        fn snapshot(&self) -> Box<dyn AtomData> {
            Box::new(Self {
                rows: self.rows.clone(),
            })
        }
        fn len(&self) -> usize {
            self.rows.len()
        }
        unsafe fn push_default(&mut self) {
            self.rows.push(-1.0);
        }
        unsafe fn truncate(&mut self, n: usize) {
            self.rows.truncate(n);
        }
        unsafe fn swap_remove(&mut self, i: usize) {
            self.rows.swap_remove(i);
        }
        fn pack(&self, i: usize, buf: &mut Vec<f64>) {
            buf.push(self.rows[i]);
        }
        unsafe fn unpack(&mut self, buf: &[f64]) -> usize {
            self.rows.push(buf[0]);
            1
        }
        unsafe fn apply_permutation(&mut self, perm: &[usize], n: usize) {
            let mut visited = Vec::new();
            // SAFETY: caller upholds the `apply_permutation` alignment contract.
            unsafe { self.apply_permutation_with_scratch(perm, n, &mut visited) };
        }
        unsafe fn apply_permutation_with_scratch(
            &mut self,
            perm: &[usize],
            n: usize,
            visited: &mut Vec<bool>,
        ) {
            apply_permutation_in_place(&mut self.rows, perm, n, visited);
        }
    }

    /// A legacy-style extension which has no transaction-specific hooks. Its
    /// deliberately panicking structural callback verifies that the facade can
    /// recover it using only its ordinary pack/unpack wire contract.
    struct PanickingRows {
        rows: Vec<f64>,
    }

    impl AtomData for PanickingRows {
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }
        fn snapshot(&self) -> Box<dyn AtomData> {
            Box::new(Self {
                rows: self.rows.clone(),
            })
        }
        fn len(&self) -> usize {
            self.rows.len()
        }
        unsafe fn push_default(&mut self) {
            self.rows.push(0.0);
        }
        unsafe fn truncate(&mut self, n: usize) {
            self.rows.truncate(n);
        }
        unsafe fn swap_remove(&mut self, i: usize) {
            self.rows.swap_remove(i);
            panic!("simulated legacy extension failure");
        }
        fn pack(&self, i: usize, buf: &mut Vec<f64>) {
            buf.push(self.rows[i]);
        }
        unsafe fn unpack(&mut self, buf: &[f64]) -> usize {
            self.rows.push(buf[0]);
            1
        }
        unsafe fn apply_permutation(&mut self, _perm: &[usize], _n: usize) {}
    }

    /// A deliberately hostile legacy decoder: it corrupts an existing row and
    /// then reports an invalid record.  This exercises receive rollback beyond
    /// simple truncation, which cannot restore overwritten rows.
    struct CorruptingUnpackRows {
        rows: Vec<f64>,
    }

    impl AtomData for CorruptingUnpackRows {
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }
        fn snapshot(&self) -> Box<dyn AtomData> {
            Box::new(Self {
                rows: self.rows.clone(),
            })
        }
        fn len(&self) -> usize {
            self.rows.len()
        }
        unsafe fn push_default(&mut self) {
            self.rows.push(0.0);
        }
        unsafe fn truncate(&mut self, n: usize) {
            self.rows.truncate(n);
        }
        unsafe fn swap_remove(&mut self, i: usize) {
            self.rows.swap_remove(i);
        }
        fn pack(&self, i: usize, buf: &mut Vec<f64>) {
            buf.push(self.rows[i]);
        }
        unsafe fn unpack(&mut self, buf: &[f64]) -> usize {
            // A clean restart decode is valid, so the facade can recover via
            // the documented wire contract.  An incremental receive instead
            // corrupts existing state and reports an invalid record.
            if self.rows.is_empty() {
                self.rows.push(buf[0]);
                1
            } else {
                self.rows[0] = -999.0;
                0
            }
        }
        unsafe fn apply_permutation(&mut self, _perm: &[usize], _n: usize) {}
    }

    /// Decoder failure must not become the mechanism used to rebuild the old
    /// state. This fixture panics after mutation, including during any attempted
    /// wire-format replay; its snapshot is the only valid recovery path.
    struct PanicOnDecodeRows {
        rows: Vec<f64>,
    }

    impl AtomData for PanicOnDecodeRows {
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }
        fn snapshot(&self) -> Box<dyn AtomData> {
            Box::new(Self {
                rows: self.rows.clone(),
            })
        }
        fn len(&self) -> usize {
            self.rows.len()
        }
        unsafe fn push_default(&mut self) {
            self.rows.push(0.0);
        }
        unsafe fn truncate(&mut self, n: usize) {
            self.rows.truncate(n);
        }
        unsafe fn swap_remove(&mut self, i: usize) {
            self.rows.swap_remove(i);
        }
        fn pack(&self, i: usize, buf: &mut Vec<f64>) {
            buf.push(self.rows[i]);
        }
        unsafe fn unpack(&mut self, _buf: &[f64]) -> usize {
            self.rows.push(-999.0);
            panic!("simulated decoder failure")
        }
        unsafe fn apply_permutation(&mut self, _perm: &[usize], _n: usize) {}
    }

    /// A hand-written two-column store. Unlike a derive-generated store, a
    /// custom layout must explicitly report every column in `validate_rows`.
    #[derive(Default)]
    struct ManualMultiColumnRows {
        scalar: Vec<f64>,
        vector: Vec<[f64; 3]>,
    }

    impl AtomData for ManualMultiColumnRows {
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }
        fn snapshot(&self) -> Box<dyn AtomData> {
            Box::new(Self {
                scalar: self.scalar.clone(),
                vector: self.vector.clone(),
            })
        }
        fn len(&self) -> usize {
            self.scalar.len()
        }
        unsafe fn push_default(&mut self) {
            self.scalar.push(0.0);
            self.vector.push([0.0; 3]);
        }
        fn validate_rows(&self, expected: usize) -> Result<(), AtomDataRegistrationError> {
            for actual in [self.scalar.len(), self.vector.len()] {
                if actual != expected {
                    return Err(AtomDataRegistrationError::RowCountMismatch {
                        type_name: std::any::type_name::<Self>(),
                        expected,
                        actual,
                    });
                }
            }
            Ok(())
        }
        unsafe fn truncate(&mut self, n: usize) {
            self.scalar.truncate(n);
            self.vector.truncate(n);
        }
        unsafe fn swap_remove(&mut self, i: usize) {
            self.scalar.swap_remove(i);
            self.vector.swap_remove(i);
        }
        fn pack(&self, i: usize, buf: &mut Vec<f64>) {
            buf.push(self.scalar[i]);
            buf.extend_from_slice(&self.vector[i]);
        }
        unsafe fn unpack(&mut self, buf: &[f64]) -> usize {
            self.scalar.push(buf[0]);
            self.vector.push([buf[1], buf[2], buf[3]]);
            4
        }
        unsafe fn apply_permutation(&mut self, perm: &[usize], n: usize) {
            let mut visited = Vec::new();
            // SAFETY: caller upholds the `apply_permutation` alignment contract.
            unsafe { self.apply_permutation_with_scratch(perm, n, &mut visited) };
        }
        unsafe fn apply_permutation_with_scratch(
            &mut self,
            perm: &[usize],
            n: usize,
            visited: &mut Vec<bool>,
        ) {
            apply_permutation_in_place(&mut self.scalar, perm, n, visited);
            apply_permutation_in_place(&mut self.vector, perm, n, visited);
        }
    }

    #[derive(Default)]
    struct BrokenDefaults;

    impl AtomData for BrokenDefaults {
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }
        fn snapshot(&self) -> Box<dyn AtomData> {
            Box::new(Self)
        }
        fn len(&self) -> usize {
            0
        }
        unsafe fn push_default(&mut self) {}
        unsafe fn truncate(&mut self, _: usize) {}
        unsafe fn swap_remove(&mut self, _: usize) {}
        fn pack(&self, _: usize, _: &mut Vec<f64>) {}
        unsafe fn unpack(&mut self, _: &[f64]) -> usize {
            0
        }
        unsafe fn apply_permutation(&mut self, _: &[usize], _: usize) {}
    }

    #[test]
    fn particle_store_coordinates_remove_sort_and_ghost_discard() {
        let mut atoms = Atom::new();
        for (tag, x) in [(10, 0.0), (20, 1.0), (30, 2.0)] {
            atoms.push_test_atom(tag, [x, 0.0, 0.0], 1.0, 1.0);
        }
        atoms.nlocal = 2;
        atoms.nghost = 1;
        let mut registry = AtomDataRegistry::new();
        registry
            .try_register(
                ManualRows {
                    rows: vec![100.0, 200.0, 300.0],
                },
                3,
            )
            .unwrap();

        let mut store = ParticleStore::new(&mut atoms, &registry);
        let mut scratch = Vec::new();
        store.apply_permutation(&[1, 0], &mut scratch).unwrap();
        store.begin_ghost_rebuild().unwrap();
        store.swap_remove(0).unwrap();

        assert_eq!(store.atoms.tag, vec![10]);
        assert_eq!(registry.get::<ManualRows>().unwrap().rows, vec![100.0]);
        assert_eq!((store.atoms.nlocal, store.atoms.nghost), (1, 0));
        assert!(registry.validate_rows(store.atoms.len()));
    }

    #[test]
    fn particle_store_default_push_is_atomic_and_sets_authoritative_count() {
        let mut atoms = Atom::new();
        let mut registry = AtomDataRegistry::new();
        registry.try_register(ManualRows::default(), 0).unwrap();

        ParticleStore::new(&mut atoms, &registry)
            .push_default_local(17)
            .unwrap();
        assert_eq!((atoms.nlocal, atoms.nghost, atoms.natoms), (1, 0, 17));
        assert_eq!(atoms.mass, vec![1.0]);
        assert_eq!(atoms.inv_mass, vec![1.0]);
        assert_eq!(registry.get::<ManualRows>().unwrap().rows, vec![-1.0]);

        let mut failing_atoms = Atom::new();
        let mut failing_registry = AtomDataRegistry::new();
        failing_registry.try_register(BrokenDefaults, 0).unwrap();
        assert_eq!(
            ParticleStore::new(&mut failing_atoms, &failing_registry).push_default_local(1),
            Err(ParticleStoreError::MalformedExtensionRecord)
        );
        assert!(failing_atoms.is_empty());
        assert_eq!(
            (
                failing_atoms.nlocal,
                failing_atoms.nghost,
                failing_atoms.natoms
            ),
            (0, 0, 0)
        );
        assert!(failing_registry.validate_rows(0));
    }

    /// What a fixture does when it has [`Misbehaving::LIMIT`] rows and gets another one.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Fault {
        /// Fills one of its two columns, then panics.
        Panic,
        /// Fills one of its two columns and returns.
        HalfRow,
        /// Drops a row, then panics.
        DropRow,
        /// Changes an older row.
        ChangeRow,
    }

    #[derive(Clone)]
    struct Misbehaving {
        fault: Fault,
        first: Vec<f64>,
        second: Vec<f64>,
    }

    impl Misbehaving {
        const LIMIT: usize = 5;
    }

    impl AtomData for Misbehaving {
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }
        fn snapshot(&self) -> Box<dyn AtomData> {
            assert!(self.first.len() < 2, "an insertion must not copy all rows");
            Box::new(self.clone())
        }
        fn len(&self) -> usize {
            self.first.len()
        }
        fn validate_rows(&self, expected: usize) -> Result<(), AtomDataRegistrationError> {
            match [&self.first, &self.second].map(Vec::len) {
                [a, b] if a == expected && b == expected => Ok(()),
                [actual, _] => Err(AtomDataRegistrationError::RowCountMismatch {
                    type_name: std::any::type_name::<Self>(),
                    expected,
                    actual,
                }),
            }
        }
        unsafe fn push_default(&mut self) {
            let value = 10.0 + self.first.len() as f64;
            if self.first.len() == Self::LIMIT {
                match self.fault {
                    Fault::Panic => {
                        self.first.push(value);
                        panic!("simulated failure");
                    }
                    Fault::HalfRow => return self.first.push(value),
                    Fault::DropRow => {
                        self.first.pop();
                        self.second.pop();
                        panic!("simulated failure");
                    }
                    Fault::ChangeRow => self.first[Self::LIMIT - 1] = -1.0,
                }
            }
            self.first.push(value);
            self.second.push(-value);
        }
        unsafe fn truncate(&mut self, n: usize) {
            // Grows as well, as stores of bonds and contacts do.
            self.first.resize(n, 0.0);
            self.second.resize(n, 0.0);
        }
        unsafe fn swap_remove(&mut self, i: usize) {
            self.first.swap_remove(i);
            self.second.swap_remove(i);
        }
        fn pack(&self, i: usize, buf: &mut Vec<f64>) {
            buf.extend([self.first[i], self.second[i]]);
        }
        unsafe fn unpack(&mut self, buf: &[f64]) -> usize {
            self.first.push(buf[0]);
            self.second.push(buf[1]);
            2
        }
        unsafe fn apply_permutation(&mut self, _perm: &[usize], _n: usize) {}
    }

    /// Inserts particles until the store misbehaves, between two sound stores.
    fn insert_until(fault: Fault) -> (Atom, AtomDataRegistry, Result<(), ParticleStoreError>) {
        let mut atoms = Atom::new();
        let mut registry = AtomDataRegistry::new();
        registry.try_register(ManualRows::default(), 0).unwrap();
        let (first, second) = (Vec::new(), Vec::new());
        registry
            .try_register(
                Misbehaving {
                    fault,
                    first,
                    second,
                },
                0,
            )
            .unwrap();
        registry
            .try_register(ManualMultiColumnRows::default(), 0)
            .unwrap();
        for n in 0..Misbehaving::LIMIT {
            ParticleStore::new(&mut atoms, &registry)
                .push_default_local(n as u64 + 1)
                .unwrap();
            atoms.tag[n] = 100 + n as u32;
            atoms.pos[n] = [n as Real; 3];
            registry.get_mut::<ManualRows>().unwrap().rows[n] = n as f64;
        }
        let result = ParticleStore::new(&mut atoms, &registry).push_default_local(99);
        (atoms, registry, result)
    }

    #[test]
    fn a_failed_insertion_leaves_every_row_and_count_unchanged() {
        for fault in [Fault::Panic, Fault::HalfRow] {
            let (atoms, registry, result) = insert_until(fault);
            assert_eq!(result, Err(ParticleStoreError::MalformedExtensionRecord));
            assert_eq!((atoms.nlocal, atoms.nghost, atoms.natoms), (5, 0, 5));
            assert!(atoms.validate_rows() && atoms.len() == 5);
            assert_eq!(atoms.tag, vec![100, 101, 102, 103, 104]);
            assert_eq!(atoms.pos[4], [4.0; 3]);
            let rows = &registry.get::<ManualRows>().unwrap().rows;
            assert_eq!(*rows, [0.0, 1.0, 2.0, 3.0, 4.0]);
            let rows = registry.get::<Misbehaving>().unwrap();
            assert_eq!(rows.first, [10.0, 11.0, 12.0, 13.0, 14.0], "{fault:?}");
            assert_eq!(rows.second, [-10.0, -11.0, -12.0, -13.0, -14.0]);
            let rows = registry.get::<ManualMultiColumnRows>().unwrap();
            assert_eq!((rows.scalar.len(), rows.vector.len()), (5, 5));
        }
    }

    #[test]
    #[should_panic(expected = "Misbehaving` removed rows")]
    fn an_insertion_that_loses_rows_stops_the_run() {
        let _ = insert_until(Fault::DropRow);
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "changed a row that existed before")]
    fn an_insertion_that_changes_rows_stops_a_debug_run() {
        let _ = insert_until(Fault::ChangeRow);
    }

    #[test]
    fn particle_store_bulk_default_push_is_atomic() {
        let mut atoms = Atom::new();
        let mut registry = AtomDataRegistry::new();
        registry.try_register(ManualRows::default(), 0).unwrap();

        let mut store = ParticleStore::new(&mut atoms, &registry);
        store.push_default_locals(0, 0).unwrap();
        store.push_default_local(1).unwrap();
        store.push_default_locals(3, 40).unwrap();
        assert_eq!((atoms.nlocal, atoms.nghost, atoms.natoms), (4, 0, 40));
        assert_eq!(atoms.mass, vec![1.0; 4]);
        assert_eq!(registry.get::<ManualRows>().unwrap().rows, vec![-1.0; 4]);

        let mut failing_atoms = Atom::new();
        let mut failing_registry = AtomDataRegistry::new();
        failing_registry.try_register(BrokenDefaults, 0).unwrap();
        assert_eq!(
            ParticleStore::new(&mut failing_atoms, &failing_registry).push_default_locals(5, 5),
            Err(ParticleStoreError::MalformedExtensionRecord)
        );
        assert!(failing_atoms.is_empty());
        assert!(failing_registry.validate_rows(0));
    }

    #[test]
    fn particle_store_counted_receive_accepts_variable_records_and_rolls_back() {
        let mut source_atoms = Atom::new();
        source_atoms.push_test_atom(10, [0.0; 3], 1.0, 1.0);
        source_atoms.push_test_atom(20, [1.0; 3], 1.0, 1.0);
        source_atoms.nlocal = 2;
        let mut source_registry = AtomDataRegistry::new();
        source_registry
            .try_register(
                ManualRows {
                    rows: vec![4.0, 9.0],
                },
                2,
            )
            .unwrap();
        let mut payload = Vec::new();
        for i in 0..2 {
            ParticleStore::new(&mut source_atoms, &source_registry)
                .pack_migrant(i, &mut payload)
                .unwrap();
        }

        let mut atoms = Atom::new();
        let mut registry = AtomDataRegistry::new();
        registry.try_register(ManualRows::default(), 0).unwrap();
        ParticleStore::new(&mut atoms, &registry)
            .append_migrant_records(&payload, 2)
            .unwrap();
        assert_eq!(atoms.tag, vec![10, 20]);
        assert_eq!(registry.get::<ManualRows>().unwrap().rows, vec![4.0, 9.0]);

        let before_tags = atoms.tag.clone();
        let before_rows = registry.get::<ManualRows>().unwrap().rows.clone();
        let mut malformed = payload.clone();
        malformed.push(123.0);
        assert_eq!(
            ParticleStore::new(&mut atoms, &registry).append_ghost_records(&malformed, 2),
            Err(ParticleStoreError::MalformedExtensionRecord)
        );
        assert_eq!(atoms.tag, before_tags);
        assert_eq!(registry.get::<ManualRows>().unwrap().rows, before_rows);
        assert!(registry.validate_rows(atoms.len()));
    }

    #[test]
    fn restart_rejects_a_misaligned_core_replacement_without_mutating_state() {
        let mut atoms = Atom::new();
        atoms.push_test_atom(10, [0.0; 3], 1.0, 1.0);
        atoms.nlocal = 1;
        let registry = AtomDataRegistry::new();

        let mut replacement = Atom::new();
        replacement.push_test_atom(20, [1.0; 3], 1.0, 2.0);
        replacement.nlocal = 1;
        replacement.mass.truncate(0);
        assert!(!replacement.validate_rows());

        assert_eq!(
            ParticleStore::new(&mut atoms, &registry).replace_from_restart(replacement, &[]),
            Err(ParticleStoreError::InvalidStructuralOperation)
        );
        assert_eq!(atoms.tag, vec![10]);
        assert_eq!(atoms.mass, vec![1.0]);
        assert!(atoms.validate_rows());
    }

    #[test]
    fn particle_store_restores_a_legacy_extension_after_structural_panic() {
        let mut atoms = Atom::new();
        atoms.push_test_atom(10, [0.0; 3], 1.0, 1.0);
        atoms.push_test_atom(20, [1.0; 3], 1.0, 1.0);
        atoms.nlocal = 2;
        let mut registry = AtomDataRegistry::new();
        registry
            .try_register(
                PanickingRows {
                    rows: vec![4.0, 9.0],
                },
                2,
            )
            .unwrap();

        assert_eq!(
            ParticleStore::new(&mut atoms, &registry).swap_remove(0),
            Err(ParticleStoreError::MalformedExtensionRecord)
        );
        assert_eq!(atoms.tag, vec![10, 20]);
        assert_eq!(atoms.nlocal, 2);
        assert_eq!(
            registry.get::<PanickingRows>().unwrap().rows,
            vec![4.0, 9.0]
        );
        assert!(registry.validate_rows(atoms.len()));
    }

    #[test]
    fn particle_store_receive_restores_overwritten_legacy_rows() {
        let mut source_atoms = Atom::new();
        source_atoms.push_test_atom(20, [1.0; 3], 1.0, 1.0);
        source_atoms.nlocal = 1;
        let mut source_registry = AtomDataRegistry::new();
        source_registry
            .try_register(CorruptingUnpackRows { rows: vec![7.0] }, 1)
            .unwrap();
        let mut payload = Vec::new();
        ParticleStore::new(&mut source_atoms, &source_registry)
            .pack_migrant(0, &mut payload)
            .unwrap();

        let mut atoms = Atom::new();
        atoms.push_test_atom(10, [0.0; 3], 1.0, 1.0);
        atoms.nlocal = 1;
        let mut registry = AtomDataRegistry::new();
        registry
            .try_register(CorruptingUnpackRows { rows: vec![5.0] }, 1)
            .unwrap();

        assert_eq!(
            ParticleStore::new(&mut atoms, &registry).append_migrant(&payload),
            Err(ParticleStoreError::MalformedExtensionRecord)
        );
        assert_eq!(atoms.tag, vec![10]);
        assert_eq!(atoms.nlocal, 1);
        assert_eq!(
            registry.get::<CorruptingUnpackRows>().unwrap().rows,
            vec![5.0]
        );
        assert!(registry.validate_rows(atoms.len()));
    }

    #[test]
    fn particle_store_rollback_never_replays_a_failing_decoder() {
        let mut atoms = Atom::new();
        atoms.push_test_atom(10, [0.0; 3], 1.0, 1.0);
        atoms.nlocal = 1;
        let mut registry = AtomDataRegistry::new();
        registry
            .try_register(PanicOnDecodeRows { rows: vec![5.0] }, 1)
            .unwrap();
        let payload = vec![ATOM_PACK_SIZE as f64 + 1.0]
            .into_iter()
            .chain(std::iter::repeat_n(0.0, ATOM_PACK_SIZE + 1))
            .collect::<Vec<_>>();

        assert_eq!(
            ParticleStore::new(&mut atoms, &registry).append_migrant(&payload),
            Err(ParticleStoreError::MalformedExtensionRecord)
        );
        assert_eq!(atoms.tag, vec![10]);
        assert_eq!(registry.get::<PanicOnDecodeRows>().unwrap().rows, vec![5.0]);
        assert!(registry.validate_rows(atoms.len()));
    }

    #[test]
    fn particle_store_rejects_migrant_after_ghost_suffix() {
        let mut source = Atom::new();
        source.push_test_atom(20, [1.0; 3], 1.0, 1.0);
        source.nlocal = 1;
        let registry = AtomDataRegistry::new();
        let mut payload = Vec::new();
        ParticleStore::new(&mut source, &registry)
            .pack_migrant(0, &mut payload)
            .unwrap();

        let mut atoms = Atom::new();
        atoms.push_test_atom(10, [0.0; 3], 1.0, 1.0);
        atoms.push_test_atom(99, [9.0; 3], 1.0, 1.0);
        atoms.nlocal = 1;
        atoms.nghost = 1;
        assert_eq!(
            ParticleStore::new(&mut atoms, &registry).append_migrant(&payload),
            Err(ParticleStoreError::InvalidStructuralOperation)
        );
        assert_eq!(atoms.tag, vec![10, 99]);
        assert_eq!((atoms.nlocal, atoms.nghost), (1, 1));
    }

    #[test]
    fn particle_store_rejects_stale_ownership_counters_without_relabelling_rows() {
        let mut atoms = Atom::new();
        atoms.push_test_atom(10, [0.0; 3], 1.0, 1.0);
        atoms.push_test_atom(99, [9.0; 3], 1.0, 1.0);
        // The second row is neither accounted as local nor as a ghost.  Its
        // columns happen to align, but accepting it would silently turn an
        // unowned row into a local one at the next rebuild.
        atoms.nlocal = 1;
        atoms.nghost = 0;
        let registry = AtomDataRegistry::new();
        let before_tags = atoms.tag.clone();
        let before_counts = (atoms.nlocal, atoms.nghost);

        assert_eq!(
            ParticleStore::new(&mut atoms, &registry).begin_ghost_rebuild(),
            Err(ParticleStoreError::InvalidStructuralOperation)
        );
        assert_eq!(atoms.tag, before_tags);
        assert_eq!((atoms.nlocal, atoms.nghost), before_counts);

        let mut wire = Vec::new();
        assert_eq!(
            ParticleStore::new(&mut atoms, &registry).pack_migrant(1, &mut wire),
            Err(ParticleStoreError::InvalidStructuralOperation)
        );
        assert!(wire.is_empty());
    }

    #[test]
    #[should_panic(expected = "particle invariant violated at deliberate test boundary")]
    fn debug_boundary_check_reports_extension_row_desynchronization() {
        let mut atoms = Atom::new();
        atoms.push_test_atom(10, [0.0; 3], 1.0, 1.0);
        atoms.nlocal = 1;
        let mut registry = AtomDataRegistry::new();
        registry
            .try_register(ManualRows { rows: vec![4.0] }, atoms.len())
            .unwrap();

        // This simulates a legacy/out-of-band extension mutation. It is not a
        // supported structural route; the debug boundary identifies it before
        // communication can index a mismatched row.
        registry.get_mut::<ManualRows>().unwrap().rows.push(9.0);
        debug_assert_particle_invariant(&atoms, &registry, "deliberate test boundary");
    }

    #[test]
    fn registration_backfills_derived_and_manual_default_rows() {
        let mut registry = AtomDataRegistry::new();
        registry.try_register(DerivedRows::default(), 3).unwrap();
        registry.try_register(ManualRows::default(), 3).unwrap();
        let derived = registry.get::<DerivedRows>().unwrap();
        assert_eq!(derived.scalar, vec![0.0; 3]);
        assert_eq!(derived.vector, vec![[0.0; 3]; 3]);
        assert_eq!(registry.get::<ManualRows>().unwrap().rows, vec![-1.0; 3]);
    }

    #[test]
    fn registration_macro_backfills_after_atoms_already_exist() {
        let mut app = App::new();
        app.add_plugins(AtomPlugin);
        {
            let cell = app
                .get_mut_resource(TypeId::of::<Atom>())
                .expect("AtomPlugin installs Atom");
            let mut binding = cell.borrow_mut();
            let atoms = binding.downcast_mut::<Atom>().unwrap();
            atoms.push_test_atom(1, [0.0; 3], 1.0, 1.0);
            atoms.push_test_atom(2, [1.0; 3], 1.0, 1.0);
        }
        register_atom_data!(&mut app, DerivedRows::default());
        let cell = app
            .get_mut_resource(TypeId::of::<AtomDataRegistry>())
            .unwrap();
        let binding = cell.borrow();
        let registry = binding.downcast_ref::<AtomDataRegistry>().unwrap();
        assert_eq!(registry.get::<DerivedRows>().unwrap().len(), 2);
    }

    #[test]
    fn registration_rejects_duplicates_and_malformed_rows() {
        let mut registry = AtomDataRegistry::new();
        registry
            .try_register(
                ManualRows {
                    rows: vec![1.0, 2.0],
                },
                2,
            )
            .unwrap();
        assert!(matches!(
            registry.try_register(ManualRows::default(), 2),
            Err(AtomDataRegistrationError::Duplicate { .. })
        ));
        assert!(matches!(
            AtomDataRegistry::new().try_register(ManualRows { rows: vec![1.0] }, 2),
            Err(AtomDataRegistrationError::RowCountMismatch {
                expected: 2,
                actual: 1,
                ..
            })
        ));
        assert!(matches!(
            AtomDataRegistry::new().try_register(BrokenDefaults, 2),
            Err(AtomDataRegistrationError::DefaultBackfillFailed {
                expected: 2,
                actual: 0,
                ..
            })
        ));
    }

    #[test]
    fn derive_rejects_misaligned_columns_before_communication() {
        let data = DerivedRows {
            scalar: vec![1.0, 2.0],
            vector: vec![[1.0; 3]],
        };
        assert!(matches!(
            AtomDataRegistry::new().try_register(data, 2),
            Err(AtomDataRegistrationError::RowCountMismatch {
                expected: 2,
                actual: 1,
                ..
            })
        ));
    }

    #[test]
    fn custom_multi_column_store_rejects_a_hidden_short_column() {
        let malformed = ManualMultiColumnRows {
            scalar: vec![1.0, 2.0],
            vector: vec![[1.0; 3]],
        };
        assert_eq!(malformed.len(), 2, "the primary column alone looks valid");
        assert!(matches!(
            AtomDataRegistry::new().try_register(malformed, 2),
            Err(AtomDataRegistrationError::RowCountMismatch {
                expected: 2,
                actual: 1,
                ..
            })
        ));
    }

    #[test]
    fn derived_rows_keep_pack_and_comm_ordering_after_backfill() {
        let mut source = AtomDataRegistry::new();
        source
            .try_register(
                DerivedRows {
                    scalar: vec![4.0],
                    vector: vec![[1.0, 2.0, 3.0]],
                },
                1,
            )
            .unwrap();
        let mut migration = Vec::new();
        source.pack_all(0, &mut migration);
        assert_eq!(migration, vec![4.0, 1.0, 2.0, 3.0]);

        let mut destination = AtomDataRegistry::new();
        destination.try_register(DerivedRows::default(), 0).unwrap();
        assert_eq!(destination.unpack_all(&migration), migration.len());
        let restored = destination.get::<DerivedRows>().unwrap();
        assert_eq!(restored.scalar, vec![4.0]);
        assert_eq!(restored.vector, vec![[1.0, 2.0, 3.0]]);
        drop(restored);

        let mut forward = Vec::new();
        source.pack_forward_all(0, &mut forward);
        assert_eq!(forward, vec![4.0]);
        destination.unpack_forward_all(0, &forward);
        let mut reverse = Vec::new();
        source.pack_reverse_all(0, &mut reverse);
        assert_eq!(reverse, vec![1.0, 2.0, 3.0]);
        destination.unpack_reverse_all(0, &reverse);
        assert_eq!(
            destination.get::<DerivedRows>().unwrap().vector,
            vec![[2.0, 4.0, 6.0]]
        );
    }

    #[test]
    fn apply_permutation_in_place_matches_scratch_collect() {
        let cases: &[&[usize]] = &[
            &[0, 1, 2, 3, 4],
            &[2, 0, 1, 4, 3],
            &[4, 3, 2, 1, 0],
            &[1, 2, 3, 4, 0],
        ];

        for &perm in cases {
            let original = vec![10, 20, 30, 40, 50];
            let mut values = original.clone();
            let expected: Vec<_> = perm.iter().map(|&p| original[p]).collect();
            let mut visited = Vec::new();

            apply_permutation_in_place(&mut values, perm, perm.len(), &mut visited);

            assert_eq!(values, expected);
            assert!(visited.capacity() >= perm.len());
        }
    }

    #[test]
    fn apply_permutation_in_place_only_reorders_prefix() {
        let mut values = vec!["a", "b", "c", "ghost"];
        let mut visited = Vec::new();

        apply_permutation_in_place(&mut values, &[2, 0, 1], 3, &mut visited);

        assert_eq!(values, vec!["c", "a", "b", "ghost"]);
    }

    #[test]
    fn complete_local_rows_rejects_one_short_core_column_before_installation() {
        let rows = LocalAtomRows {
            tag: vec![1, 2],
            atom_type: vec![0, 0],
            pos: vec![[0.0; 3]; 2],
            vel: vec![[0.0; 3]; 2],
            force: vec![[0.0; 3]; 2],
            mass: vec![1.0, 1.0],
            cutoff_radius: vec![1.0],
        };

        assert!(matches!(
            Atom::from_local_rows(2, 0.01, rows),
            Err(ParticleStoreError::InvalidStructuralOperation)
        ));
    }

    #[test]
    fn complete_local_rows_derives_nonserialized_columns() {
        let atom = Atom::from_local_rows(
            9,
            0.25,
            LocalAtomRows {
                tag: vec![7],
                atom_type: vec![3],
                pos: vec![[1.0, 2.0, 3.0]],
                vel: vec![[4.0, 5.0, 6.0]],
                force: vec![[7.0, 8.0, 9.0]],
                mass: vec![2.0],
                cutoff_radius: vec![0.5],
            },
        )
        .unwrap();

        assert!(atom.validate_rows());
        assert_eq!(
            (atom.natoms, atom.nlocal, atom.nghost, atom.dt),
            (9, 1, 0, 0.25)
        );
        assert_eq!(atom.inv_mass[..], [0.5]);
        assert_eq!(atom.origin_index[..], [0]);
        assert_eq!(atom.image[..], [[0; 3]]);
        assert_eq!(atom.is_ghost[..], [false]);
    }
}
