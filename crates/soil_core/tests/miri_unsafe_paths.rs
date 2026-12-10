//! Targeted Miri tests exercising every unsafe path in `soil_core`.

use std::any::Any;

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use soil_core::neighbor::{bin_neighbor_list, neighbor_setup};
use soil_core::{
    apply_permutation_in_place, Accum, Atom, AtomData, AtomDataRegistry, BondEntry, BondStore,
    CommResource, CommState, Domain, LocalAtomRows, Neighbor, NeighborConfig,
    NeighborDistanceKernel, ParticleSimScheduleSet, ParticleStore, ParticleStoreError, Real,
    ScheduleSetupSet, SingleProcessComm,
};
use soil_derive::AtomData as DeriveAtomData;

#[allow(clippy::unnecessary_cast)]
fn real(v: f64) -> Real {
    v as Real
}

#[allow(clippy::unnecessary_cast)]
fn accum(v: f64) -> Accum {
    v as Accum
}

#[derive(Default, DeriveAtomData)]
struct ScalarExt {
    #[forward]
    value: Vec<f64>,
}

#[derive(Clone, Default)]
struct FaultyExt {
    rows: Vec<f64>,
    panic_on_unpack_after: Option<usize>,
    unpack_calls: usize,
    panic_on_swap_remove: bool,
    panic_on_permute: bool,
}

impl AtomData for FaultyExt {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn snapshot(&self) -> Box<dyn AtomData> {
        Box::new(self.clone())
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
        if self.panic_on_swap_remove {
            panic!("injected swap_remove failure");
        }
        self.rows.swap_remove(i);
    }

    fn pack(&self, i: usize, buf: &mut Vec<f64>) {
        buf.push(self.rows[i]);
    }

    unsafe fn unpack(&mut self, buf: &[f64]) -> usize {
        self.unpack_calls += 1;
        if self
            .panic_on_unpack_after
            .is_some_and(|limit| self.unpack_calls > limit)
        {
            panic!("injected unpack failure");
        }
        self.rows.push(buf[0]);
        1
    }

    unsafe fn apply_permutation(&mut self, perm: &[usize], n: usize) {
        let mut visited = Vec::new();
        // SAFETY: caller upholds `apply_permutation`'s alignment contract.
        unsafe { self.apply_permutation_with_scratch(perm, n, &mut visited) };
    }

    unsafe fn apply_permutation_with_scratch(
        &mut self,
        perm: &[usize],
        n: usize,
        visited: &mut Vec<bool>,
    ) {
        if self.panic_on_permute {
            panic!("injected permutation failure");
        }
        apply_permutation_in_place(&mut self.rows, perm, n, visited);
    }
}

#[test]
fn atom_column_as_mut_ptr_read_write_and_reborrow() {
    let mut atom = Atom::new();
    for i in 0..4usize {
        // SAFETY: core-only fixture with no registered extensions; layout set immediately below.
        unsafe { atom.push_test_atom(i as u32 + 1, [i as f64, 0.0, 0.0], 0.5, 1.0) };
    }
    // SAFETY: 4 local rows, 0 ghost rows, no registered extensions.
    unsafe { atom.set_layout_unchecked(4, 0, 4) };

    let n = atom.len();
    // SAFETY: pointer is used only to update existing rows `0..n` without changing length.
    let pos_ptr = unsafe { atom.pos.as_mut_ptr() };
    for i in 0..n {
        // SAFETY: `i < n == atom.pos.len()` within the backing Vec allocation.
        unsafe {
            let slot = pos_ptr.add(i);
            let cur = *slot;
            *slot = [cur[0] + real(1.0), real(i as f64), real(-1.0)];
        }
    }

    // SAFETY: pointer is used only to update existing rows `0..n` without changing length.
    let force_ptr = unsafe { atom.force.as_mut_ptr() };
    for i in 0..n {
        // SAFETY: `i < n == atom.force.len()` within the backing Vec allocation.
        unsafe {
            *force_ptr.add(i) = [accum(i as f64 * 2.0), accum(0.0), accum(0.0)];
        }
    }

    for i in 0..n {
        assert_eq!(
            atom.pos[i],
            [real(i as f64 + 1.0), real(i as f64), real(-1.0)]
        );
        assert_eq!(
            atom.force[i],
            [accum(i as f64 * 2.0), accum(0.0), accum(0.0)]
        );
    }
    for f in atom.force.iter_mut() {
        f[0] += accum(1.0);
    }
    assert_eq!(atom.force[3][0], accum(7.0));
}

#[test]
fn particle_store_structural_mutations_and_bond_store() {
    let mut atoms = Atom::new();
    let mut registry = AtomDataRegistry::new();
    registry
        .register_for_atoms(BondStore::new(), &atoms)
        .unwrap();
    registry
        .register_for_atoms(ScalarExt::default(), &atoms)
        .unwrap();

    {
        let mut store = ParticleStore::new(&mut atoms, &registry);
        store.reserve(6);
        for k in 1..=4u64 {
            store.push_default_local(k).unwrap();
        }
    }

    for i in 0..4usize {
        atoms.tag[i] = (i as u32 + 1) * 10;
        atoms.pos[i] = [real(i as f64), real(0.0), real(0.0)];
        atoms.cutoff_radius[i] = real(0.5);
    }
    {
        let mut ext = registry.expect_mut::<ScalarExt>("init");
        ext.value = vec![10.0, 20.0, 30.0, 40.0];
        let mut bonds = registry.expect_mut::<BondStore>("init");
        bonds.bonds[0].push(BondEntry {
            partner_tag: 20,
            bond_type: 1,
            r0: 1.0,
        });
        bonds.bonds[1].push(BondEntry {
            partner_tag: 10,
            bond_type: 1,
            r0: 1.0,
        });
        bonds.bonds[1].push(BondEntry {
            partner_tag: 30,
            bond_type: 2,
            r0: 1.5,
        });
        bonds.bonds[2].push(BondEntry {
            partner_tag: 20,
            bond_type: 2,
            r0: 1.5,
        });
    }

    let mut border_buf = Vec::new();
    {
        let mut store = ParticleStore::new(&mut atoms, &registry);
        store
            .pack_border(0, [10.0, 0.0, 0.0], [0.0; 3], &mut border_buf)
            .unwrap();
        store
            .pack_border(2, [-10.0, 0.0, 0.0], [0.0; 3], &mut border_buf)
            .unwrap();
        store.append_ghost_records(&border_buf, 2).unwrap();
    }
    assert_eq!(atoms.nlocal(), 4);
    assert_eq!(atoms.nghost(), 2);

    let mut scratch = Vec::new();
    ParticleStore::new(&mut atoms, &registry)
        .apply_permutation(&[2, 0, 3, 1], &mut scratch)
        .unwrap();
    assert_eq!(&atoms.tag[..4], &[30, 10, 40, 20]);
    assert_eq!(&atoms.tag[4..6], &[10, 30]);
    {
        let bonds = registry.expect::<BondStore>("post-permute");
        assert!(bonds.has_bond(0, 20));
        assert!(bonds.has_bond(1, 20));
        assert!(bonds.bonds[2].is_empty());
        assert!(bonds.has_bond(3, 10));
        assert!(bonds.has_bond(3, 30));
        assert!(bonds.are_excluded(0, 1, &atoms.tag));
        assert!(!bonds.are_excluded(0, 2, &atoms.tag));
    }

    let mut migrant_buf = Vec::new();
    {
        let mut store = ParticleStore::new(&mut atoms, &registry);
        store.begin_ghost_rebuild().unwrap();
        store.pack_migrant(3, &mut migrant_buf).unwrap();
        store.swap_remove(3).unwrap();
        store.pack_migrant(1, &mut migrant_buf).unwrap();
        store.swap_remove(1).unwrap();
    }
    assert_eq!(atoms.nlocal(), 2);
    assert_eq!(atoms.nghost(), 0);

    let mut recv_atoms = Atom::new();
    let mut recv_reg = AtomDataRegistry::new();
    recv_reg
        .register_for_atoms(BondStore::new(), &recv_atoms)
        .unwrap();
    recv_reg
        .register_for_atoms(ScalarExt::default(), &recv_atoms)
        .unwrap();
    ParticleStore::new(&mut recv_atoms, &recv_reg)
        .append_migrant_records(&migrant_buf, 2)
        .unwrap();
    assert_eq!(&recv_atoms.tag[..], &[20, 10]);
    let recv_bonds = recv_reg.expect::<BondStore>("recv");
    assert_eq!(recv_bonds.bonds[0].len(), 2);
    assert_eq!(recv_bonds.bonds[1].len(), 1);
    assert!(recv_bonds.are_excluded(0, 1, &recv_atoms.tag));
}

#[test]
fn particle_store_rollback_on_panicking_and_malformed_extensions() {
    let mut atoms = Atom::new();
    let mut registry = AtomDataRegistry::new();
    registry
        .register_for_atoms(BondStore::new(), &atoms)
        .unwrap();
    registry
        .register_for_atoms(FaultyExt::default(), &atoms)
        .unwrap();

    {
        let mut store = ParticleStore::new(&mut atoms, &registry);
        store.push_default_local(1).unwrap();
        store.push_default_local(2).unwrap();
    }
    atoms.tag[0] = 100;
    atoms.tag[1] = 200;
    registry.expect_mut::<BondStore>("seed").bonds[0].push(BondEntry {
        partner_tag: 200,
        bond_type: 1,
        r0: 0.75,
    });
    registry.expect_mut::<FaultyExt>("seed").rows = vec![1.0, 2.0];

    let mut two_records = Vec::new();
    {
        let store = ParticleStore::new(&mut atoms, &registry);
        store.pack_migrant(0, &mut two_records).unwrap();
        store.pack_migrant(1, &mut two_records).unwrap();
    }

    // Panic during the second record of a batch must roll back both core and BondStore.
    {
        let mut faulty = registry.expect_mut::<FaultyExt>("arm unpack");
        faulty.panic_on_unpack_after = Some(1);
        faulty.unpack_calls = 0;
    }
    let err = ParticleStore::new(&mut atoms, &registry)
        .append_migrant_records(&two_records, 2)
        .unwrap_err();
    assert_eq!(err, ParticleStoreError::MalformedExtensionRecord);
    assert_eq!(atoms.nlocal(), 2);
    assert_eq!(&atoms.tag[..], &[100, 200]);
    assert_eq!(
        registry.expect::<BondStore>("after unpack rollback").len(),
        2
    );
    assert_eq!(
        registry.expect::<FaultyExt>("after unpack rollback").rows,
        vec![1.0, 2.0]
    );

    // Truncated ghost payload rolls back cleanly.
    registry
        .expect_mut::<FaultyExt>("disarm unpack")
        .panic_on_unpack_after = None;
    let truncated = &two_records[..two_records.len() - 1];
    let err = ParticleStore::new(&mut atoms, &registry)
        .append_ghost_records(truncated, 2)
        .unwrap_err();
    assert_eq!(err, ParticleStoreError::MalformedExtensionRecord);
    assert_eq!(atoms.nghost(), 0);
    assert_eq!(
        registry.expect::<BondStore>("after ghost rollback").len(),
        2
    );

    // Panic during swap_remove rolls back both core and extensions.
    registry
        .expect_mut::<FaultyExt>("arm swap")
        .panic_on_swap_remove = true;
    let err = ParticleStore::new(&mut atoms, &registry)
        .swap_remove(0)
        .unwrap_err();
    assert_eq!(err, ParticleStoreError::MalformedExtensionRecord);
    assert_eq!(atoms.nlocal(), 2);
    assert_eq!(&atoms.tag[..], &[100, 200]);
    assert_eq!(registry.expect::<BondStore>("after swap rollback").len(), 2);
    registry
        .expect_mut::<FaultyExt>("disarm swap")
        .panic_on_swap_remove = false;

    // Panic during apply_permutation rolls back both core and extensions.
    registry
        .expect_mut::<FaultyExt>("arm perm")
        .panic_on_permute = true;
    let mut scratch = Vec::new();
    let err = ParticleStore::new(&mut atoms, &registry)
        .apply_permutation(&[1, 0], &mut scratch)
        .unwrap_err();
    assert_eq!(err, ParticleStoreError::MalformedExtensionRecord);
    assert_eq!(&atoms.tag[..], &[100, 200]);
    assert!(registry
        .expect::<BondStore>("after perm rollback")
        .has_bond(0, 200));
    registry
        .expect_mut::<FaultyExt>("disarm perm")
        .panic_on_permute = false;

    // Malformed restart buffers roll back core and extensions.
    let bad_rows = LocalAtomRows {
        tag: vec![999],
        atom_type: vec![0],
        pos: vec![[real(0.0); 3]],
        vel: vec![[real(0.0); 3]],
        force: vec![[accum(0.0); 3]],
        mass: vec![real(1.0)],
        cutoff_radius: vec![real(0.5)],
    };
    let err = ParticleStore::new(&mut atoms, &registry)
        .replace_from_restart_rows(1, 0.01, bad_rows, &[vec![0.0], vec![]])
        .unwrap_err();
    assert_eq!(err, ParticleStoreError::MalformedExtensionRecord);
    assert_eq!(&atoms.tag[..], &[100, 200]);
    assert_eq!(
        registry.expect::<FaultyExt>("after restart rollback").rows,
        vec![1.0, 2.0]
    );
}

#[test]
fn neighbor_pairs_csr_iteration_edge_cases() {
    let mut nb = Neighbor::new();
    assert!(nb.pairs(0).next().is_none());

    // Sparse rows: empty start, populated middle with ghost index, empty middle, populated end, empty tail.
    nb.neighbor_offsets = vec![0, 0, 2, 2, 4, 4];
    nb.neighbor_indices = vec![2, 5, 1, 6];
    let pairs: Vec<(usize, usize)> = nb.pairs(5).collect();
    assert_eq!(pairs, vec![(1, 2), (1, 5), (3, 1), (3, 6)]);

    // Prefix nlocal < offsets.len() - 1 only yields pairs for 0..nlocal.
    let prefix: Vec<(usize, usize)> = nb.pairs(2).collect();
    assert_eq!(prefix, vec![(1, 2), (1, 5)]);
}

fn run_bin_neighbor_case(
    positions: &[[f64; 3]],
    radii: &[f64],
    nlocal: usize,
    newton: bool,
    kernel: NeighborDistanceKernel,
    rebuild_twice: bool,
) -> Vec<(usize, usize)> {
    let mut app = App::new();
    let mut atom = Atom::new();
    for (i, (&pos, &r)) in positions.iter().zip(radii).enumerate() {
        // SAFETY: core-only fixture with no registered extensions; layout set immediately below.
        unsafe { atom.push_test_atom(i as u32, pos, r, 1.0) };
        if i >= nlocal {
            atom.is_ghost[i] = true;
        }
    }
    let nghost = positions.len() - nlocal;
    // SAFETY: `nlocal + nghost == atom.len()`, no registered extensions.
    unsafe { atom.set_layout_unchecked(nlocal as u32, nghost as u32, nlocal as u64) };

    let mut domain = Domain::new();
    domain.sub_domain_low = [0.0, 0.0, 0.0];
    domain.sub_domain_high = [3.0, 3.0, 3.0];
    domain.sub_length = [3.0, 3.0, 3.0];

    let mut neighbor = Neighbor::new();
    neighbor.skin_fraction = 1.0;
    neighbor.bin_min_size = 1.0;
    neighbor.newton = newton;
    neighbor.distance_kernel = kernel;

    app.add_resource(atom);
    app.add_resource(neighbor);
    app.add_resource(domain);
    app.add_resource(NeighborConfig {
        newton,
        distance_kernel: kernel,
        ..NeighborConfig::default()
    });
    app.add_resource(CurrentState(CommState::FullRebuild));
    app.add_resource(CommResource(Box::new(SingleProcessComm::new())));
    app.add_setup_system(neighbor_setup, ScheduleSetupSet::PostSetup);
    app.add_update_system(bin_neighbor_list, ParticleSimScheduleSet::Neighbor);
    app.organize_systems();
    app.setup();
    app.run();
    if rebuild_twice {
        app.run();
    }

    let neigh = app.get_resource_ref::<Neighbor>().unwrap();
    let mut pairs: Vec<(usize, usize)> = neigh.pairs(nlocal).collect();
    pairs.sort();
    pairs
}

#[test]
fn bin_neighbor_list_scalar_uniform_and_polydisperse_with_ghosts_and_realloc() {
    // 6 local + 2 ghost atoms spanning multiple cells.
    let positions = [
        [0.50, 0.50, 0.50],
        [0.80, 0.50, 0.50],
        [1.20, 0.50, 0.50],
        [1.50, 0.50, 0.50],
        [2.50, 2.50, 2.50],
        [2.70, 2.50, 2.50],
        [0.35, 0.50, 0.50], // ghost near atom 0
        [2.85, 2.50, 2.50], // ghost near atom 5
    ];
    let uniform = [0.35; 8];
    let polydisperse = [0.30, 0.45, 0.25, 0.40, 0.35, 0.50, 0.30, 0.40];

    for newton in [true, false] {
        for radii in [&uniform[..], &polydisperse[..]] {
            let scalar_pairs = run_bin_neighbor_case(
                &positions,
                radii,
                6,
                newton,
                NeighborDistanceKernel::Scalar,
                true,
            );
            assert!(
                scalar_pairs.iter().any(|&(_, j)| j >= 6),
                "expected ghost neighbor in CSR output"
            );
            assert!(!scalar_pairs.iter().any(|&(i, j)| i == j));

            let simd_pairs = run_bin_neighbor_case(
                &positions,
                radii,
                6,
                newton,
                NeighborDistanceKernel::Simd,
                false,
            );
            assert_eq!(scalar_pairs, simd_pairs);
        }
    }

    // Empty local set (nlocal == 0) exercises zero-length CSR offsets and writer.
    let empty_pairs =
        run_bin_neighbor_case(&[], &[], 0, true, NeighborDistanceKernel::Scalar, false);
    assert!(empty_pairs.is_empty());

    // Dense single-cell cluster forces `candidate_capacity > cap` (45 * 44 > 45 * 40)
    // right before `NeighborIndexWriter::new(indices.as_mut_ptr(), cap)` and `set_len`.
    let n_dense = 45usize;
    let dense_pos: Vec<[f64; 3]> = (0..n_dense)
        .map(|i| [0.5 + (i as f64) * 1e-4, 0.5, 0.5])
        .collect();
    let dense_rad = vec![0.5; n_dense];
    let dense_pairs = run_bin_neighbor_case(
        &dense_pos,
        &dense_rad,
        n_dense,
        false,
        NeighborDistanceKernel::Scalar,
        false,
    );
    assert_eq!(dense_pairs.len(), n_dense * (n_dense - 1));
}
