//! MPI test: an insertion that fails on one rank must leave every rank as it was.

use std::{any::Any, process::ExitCode};

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use soil_core::{
    apply_permutation_in_place, finalize_mpi, register_atom_data_in_app, Atom, AtomData,
    AtomDataRegistrationError, AtomDataRegistry, AtomPlugin, BondEntry, BondPlugin, BondStore,
    CommResource, CommunicationPlugin, Config, Domain, DomainPlugin, NeighborPlugin, ParticleStore,
    ParticleStoreError, RunPlugin, ScheduleSetupSet, DOMAIN_READ_INPUT,
};
use soil_verlet::VelocityVerletPlugin;

const BOX: f64 = 12.0;
const ATOMS: usize = 240;
const STEPS: usize = 40;

/// Two columns; on request the next insertion stops after the first of them.
#[derive(Clone, Default)]
struct Fragile {
    first: Vec<f64>,
    second: Vec<[f64; 3]>,
    fail: bool,
}

impl AtomData for Fragile {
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
        self.first.len()
    }
    fn validate_rows(&self, expected: usize) -> Result<(), AtomDataRegistrationError> {
        for actual in [self.first.len(), self.second.len()] {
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
    // SAFETY: caller appends the matching core and extension rows or rolls back.
    unsafe fn push_default(&mut self) {
        self.first.push(0.0);
        if std::mem::take(&mut self.fail) {
            panic!("simulated failure in the middle of an insertion");
        }
        self.second.push([0.0; 3]);
    }
    // SAFETY: caller truncates the core and every other extension to the same length.
    unsafe fn truncate(&mut self, n: usize) {
        self.first.truncate(n);
        self.second.truncate(n);
    }
    // SAFETY: caller removes the same row from the core and every other extension.
    unsafe fn swap_remove(&mut self, i: usize) {
        self.first.swap_remove(i);
        self.second.swap_remove(i);
    }
    fn pack(&self, i: usize, buf: &mut Vec<f64>) {
        buf.push(self.first[i]);
        buf.extend(self.second[i]);
    }
    // SAFETY: caller appends the matching core and extension rows or rolls back.
    unsafe fn unpack(&mut self, buf: &[f64]) -> usize {
        self.first.push(buf[0]);
        self.second.push([buf[1], buf[2], buf[3]]);
        4
    }
    // SAFETY: caller applies the same permutation to the core and every other extension.
    unsafe fn apply_permutation(&mut self, perm: &[usize], n: usize) {
        let mut visited = Vec::new();
        apply_permutation_in_place(&mut self.first, perm, n, &mut visited);
        apply_permutation_in_place(&mut self.second, perm, n, &mut visited);
    }
}

/// Every value of the core and of all extensions on this rank, as bits.
fn state(atoms: &Atom, registry: &AtomDataRegistry) -> Vec<u64> {
    let counts = [atoms.nlocal() as u64, atoms.nghost() as u64, atoms.natoms()];
    let mut values = vec![atoms.dt];
    for i in 0..atoms.len() {
        values.extend([atoms.tag[i], atoms.atom_type[i]].map(f64::from));
        values.extend(atoms.pos[i]);
        values.extend(atoms.vel[i]);
        values.extend(atoms.force[i]);
        values.extend([atoms.mass[i], atoms.inv_mass[i], atoms.cutoff_radius[i]]);
        values.extend(atoms.image[i].map(f64::from));
        values.extend([
            f64::from(atoms.origin_index[i]),
            f64::from(u8::from(atoms.is_ghost[i])),
        ]);
    }
    for column in registry.pack_all_for_restart(atoms.len()) {
        values.push(column.len() as f64);
        values.extend(column);
    }
    let bits = values.into_iter().map(f64::to_bits);
    counts.into_iter().chain(bits).collect()
}

/// Seeds the atoms; `failing` is the rank on which one insertion fails halfway.
fn build(decomp: [i32; 3], failing: Option<i32>) -> App {
    let [px, py, pz] = decomp;
    let mut app = App::new();
    app.add_resource(Config::from_str(&format!(
        "[domain]\nx_high = {BOX:?}\ny_high = {BOX:?}\nz_high = {BOX:?}\n\
         [comm]\nprocessors_x = {px}\nprocessors_y = {py}\nprocessors_z = {pz}\n\
         [neighbor]\nskin_fraction = 1.3\n"
    )));
    app.add_plugins(AtomPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(CommunicationPlugin)
        .add_plugins(BondPlugin)
        .add_plugins(RunPlugin)
        .add_plugins(VelocityVerletPlugin::new());
    register_atom_data_in_app(&mut app, Fragile::default());
    app.add_setup_system(
        (move |mut atoms: ResMut<Atom>,
               registry: Res<AtomDataRegistry>,
               domain: Res<Domain>,
               comm: Res<CommResource>| {
            atoms.dt = 0.02;
            for tag in 0..ATOMS {
                let pos = [0.754877666, 0.569840291, 0.362437105]
                    .map(|g: f64| BOX * ((g * (tag + 1) as f64) % 1.0));
                if (0..3).any(|d| {
                    pos[d] < domain.sub_domain_low[d] || pos[d] >= domain.sub_domain_high[d]
                }) {
                    continue;
                }
                if failing == Some(comm.rank()) && atoms.len() == 20 {
                    let before = state(&atoms, &registry);
                    registry.expect_mut::<Fragile>("rollback").fail = true;
                    let result = ParticleStore::new(&mut atoms, &registry).push_default_local(1);
                    assert_eq!(result, Err(ParticleStoreError::MalformedExtensionRecord));
                    assert!(before == state(&atoms, &registry), "the state changed");
                }
                ParticleStore::new(&mut atoms, &registry)
                    .push_default_local(ATOMS as u64)
                    .expect("seed atom");
                let i = atoms.len() - 1;
                atoms.tag[i] = tag as u32;
                atoms.pos[i] = pos;
                atoms.vel[i] = [tag % 7, tag % 5, tag % 3].map(|v| v as f64 - 1.5);
                atoms.cutoff_radius[i] = 0.5;
                let mut fragile = registry.expect_mut::<Fragile>("rollback");
                fragile.first[i] = tag as f64 + 0.5;
                fragile.second[i] = pos;
                let mut bonds = registry.expect_mut::<BondStore>("rollback");
                bonds.bonds[i].push(BondEntry {
                    partner_tag: tag as u32 ^ 1,
                    bond_type: 1,
                    r0: pos[0],
                });
            }
        })
        .after(DOMAIN_READ_INPUT),
        ScheduleSetupSet::Setup,
    );
    app
}

fn sum(app: &App, local: f64) -> f64 {
    app.get_resource_ref::<CommResource>()
        .unwrap()
        .all_reduce_sum_f64(local)
}

/// State of this rank after setup and after atoms have changed rank.
fn run(decomp: [i32; 3], failing: Option<i32>) -> (Vec<u64>, Vec<u64>) {
    let mut app = build(decomp, failing);
    app.prepare();
    let capture = |app: &App| {
        let atoms = app.get_resource_ref::<Atom>().unwrap();
        state(&atoms, &app.get_resource_ref::<AtomDataRegistry>().unwrap())
    };
    let start = capture(&app);
    for _ in 0..STEPS {
        app.run();
    }
    let nlocal = app.get_resource_ref::<Atom>().unwrap().nlocal();
    assert_eq!(
        sum(&app, f64::from(nlocal)),
        ATOMS as f64,
        "atoms were lost"
    );
    (start, capture(&app))
}

fn main() -> ExitCode {
    let mut probe = App::new();
    probe.add_resource(Config::from_str(""));
    probe.add_plugins(CommunicationPlugin);
    let (rank, size) = {
        let comm = probe.get_resource_ref::<CommResource>().unwrap();
        (comm.rank(), comm.size())
    };
    let decomps: &[[i32; 3]] = match size {
        1 => &[[1, 1, 1]],
        2 => &[[2, 1, 1], [1, 1, 2]],
        4 => &[[2, 2, 1], [1, 4, 1]],
        _ => panic!("insertion_rollback runs on 1, 2 or 4 ranks"),
    };
    let mut failures = 0.0;
    for &decomp in decomps {
        let expected = run(decomp, None);
        for failing in 0..size {
            let same = run(decomp, Some(failing)) == expected;
            let wrong = sum(&probe, f64::from(u8::from(!same)));
            failures += wrong;
            if rank == 0 {
                let verdict = if wrong == 0.0 { "ok  " } else { "FAIL" };
                println!("RESULT {verdict} {decomp:?}: insertion fails on rank {failing}");
            }
        }
    }
    finalize_mpi();
    ExitCode::from(u8::from(failures > 0.0))
}
