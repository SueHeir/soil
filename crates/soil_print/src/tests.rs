use super::*;
use crate::restart::{serialization::read_bincode, write_restart_inner, RestartData};
use crate::thermo::{capitalize, default_columns, parse_thermo_column, print_thermo, setup_thermo};
use grass_app::prelude::*;
use grass_scheduler::{Res, ResMut, Scheduler};
use soil_core::{
    apply_permutation_in_place, Accum, Atom, AtomData, AtomDataRegistry, AtomPlugin, CommResource,
    Config, Domain, DomainPlugin, GroupPlugin, GroupRegistry, Input, Neighbor, NeighborPlugin,
    ParticleSimScheduleSet, ParticleStore, Real, RunConfig, RunPlugin, RunState, ScheduleSetupSet,
    SingleProcessComm,
};
use std::any::Any;
use std::fs::{self, File};

#[test]
fn test_default_columns_backward_compat() {
    let config = ThermoConfig::default();
    assert!(config.columns.is_none());
    let cols = config.columns.unwrap_or_else(default_columns);
    assert_eq!(
        cols,
        vec!["step", "atoms", "ke", "neighbors", "walltime", "stepps"]
    );
}

#[test]
fn test_column_parsing() {
    let col = parse_thermo_column("temp/mobile");
    assert_eq!(col.compute_name, "temp");
    assert_eq!(col.group_name.as_deref(), Some("mobile"));
    assert_eq!(col.header, "Temp/mobile");

    let col2 = parse_thermo_column("step");
    assert_eq!(col2.compute_name, "step");
    assert!(col2.group_name.is_none());
    assert_eq!(col2.header, "Step");
}

#[test]
fn test_user_value_set_and_read() {
    let mut thermo = Thermo::new();
    assert!(!thermo.values.contains_key("pe"));
    thermo.set("pe", 42.0);
    assert_eq!(*thermo.values.get("pe").unwrap(), 42.0);
    thermo.set("pe", 99.0);
    assert_eq!(*thermo.values.get("pe").unwrap(), 99.0);
}

#[test]
fn test_capitalize() {
    assert_eq!(capitalize("step"), "Step");
    assert_eq!(capitalize("ke"), "Ke");
    assert_eq!(capitalize(""), "");
    assert_eq!(capitalize("a"), "A");
}

#[test]
fn test_dump_registry_has_callbacks() {
    let reg = DumpRegistry::new();
    assert!(!reg.has_callbacks());
    reg.register_scalar("test", |_atoms, _reg| vec![]);
    assert!(reg.has_callbacks());
}

#[test]
fn test_column_width_minimum() {
    let col = parse_thermo_column("ke");
    assert_eq!(col.width, 12);
}

#[test]
fn test_column_width_long_header() {
    let col = parse_thermo_column("virial_xx/long_group_name");
    assert!(col.width >= 12);
    assert_eq!(col.width, col.header.len());
}

#[test]
fn thermo_systems_do_not_require_group_registry_without_group_columns() {
    let mut scheduler = Scheduler::default();
    scheduler.add_scheduler_manager();
    scheduler.add_resource(RunConfig::default());
    scheduler.add_resource(ThermoConfig {
        columns: Some(vec!["step".into(), "atoms".into(), "ke".into()]),
    });
    scheduler.add_resource(CommResource(Box::new(SingleProcessComm::new())));
    scheduler.add_resource(RunState::new());
    scheduler.add_resource(Thermo::new());
    scheduler.add_resource(Atom::new());
    scheduler.add_resource(Neighbor::new());

    scheduler.add_setup_system(setup_thermo, ScheduleSetupSet::PostSetup);
    scheduler.add_update_system(print_thermo, ParticleSimScheduleSet::PostFinalIntegration);
    scheduler.organize_systems();
}

#[test]
fn thermo_interval_zero_skips_step_zero() {
    let mut scheduler = Scheduler::default();
    scheduler.add_resource(CommResource(Box::new(SingleProcessComm::new())));
    scheduler.add_resource(RunState::new());
    let mut thermo = Thermo::new();
    thermo.interval = 0;
    thermo.last_printed_step = 7;
    scheduler.add_resource(thermo);
    scheduler.add_resource(Atom::new());
    scheduler.add_resource(Neighbor::new());
    scheduler.add_update_system(print_thermo, ParticleSimScheduleSet::PostFinalIntegration);
    scheduler.organize_systems();
    scheduler.run();

    assert_eq!(
        scheduler
            .get_resource_ref::<Thermo>()
            .unwrap()
            .last_printed_step,
        7
    );
}

#[derive(Default, Clone, PartialEq, Debug)]
struct GenericColumn {
    scalar: Vec<f64>,
    vector: Vec<[f64; 3]>,
}

impl AtomData for GenericColumn {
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
        self.scalar.len()
    }
    unsafe fn push_default(&mut self) {
        self.scalar.push(0.0);
        self.vector.push([0.0; 3]);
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
        // SAFETY: Caller upholds `apply_permutation`'s contract that `perm[0..n]`
        // is a valid permutation applied uniformly across the core store and all extensions.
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

#[allow(clippy::type_complexity)]
fn fixture_atoms() -> (
    Vec<(
        u32,
        u32,
        [f64; 3],
        [f64; 3],
        [f64; 3],
        f64,
        f64,
        [i32; 3],
        f64,
        [f64; 3],
    )>,
) {
    (vec![
        (
            7,
            2,
            [1.0 / 3.0, -std::f64::consts::E, 6.0],
            [-0.577350269, std::f64::consts::SQRT_2, -9.8],
            [123.456789, -0.0009765625, std::f64::consts::PI],
            1.234_567_890_123_456_7,
            0.05,
            [-3, 4, -1],
            0.333333333333,
            [1e-7, -2.5e6, 42.0],
        ),
        (
            11,
            0,
            [9.999999, 0.1, -0.1],
            [1e-12, -1e12, 0.25],
            [-273.15, 88.0, -0.5],
            2.5,
            0.1234567,
            [0, 0, 7],
            -1.0 / 7.0,
            [0.0, -0.0, 100.0],
        ),
        (
            42,
            1,
            [7.0, 5.0, 2.5],
            [0.0, 0.0, 0.0],
            [-1.5, 2.5, -3.5],
            0.75,
            0.03125,
            [5, -5, 0],
            987654.321,
            [1.0 / 9.0, 2.0 / 9.0, 4.0 / 9.0],
        ),
    ],)
}

fn registry_with_column() -> AtomDataRegistry {
    let mut reg = AtomDataRegistry::new();
    reg.register_for_atoms(GenericColumn::default(), &Atom::new())
        .unwrap();
    reg
}

#[allow(clippy::unnecessary_cast)]
fn build_source() -> (Atom, AtomDataRegistry) {
    let (rows,) = fixture_atoms();
    let mut atoms = Atom::new();
    let reg = registry_with_column();
    for (tag, atype, pos, vel, force, mass, cutoff, image, cs, cv) in &rows {
        let i = {
            let mut store = ParticleStore::new(&mut atoms, &reg);
            store.push_default_local(rows.len() as u64).unwrap();
            store.atoms().len() - 1
        };
        atoms.tag[i] = *tag;
        atoms.atom_type[i] = *atype;
        atoms.pos[i] = [pos[0] as Real, pos[1] as Real, pos[2] as Real];
        atoms.vel[i] = [vel[0] as Real, vel[1] as Real, vel[2] as Real];
        atoms.force[i] = [force[0] as Accum, force[1] as Accum, force[2] as Accum];
        atoms.mass[i] = *mass as Real;
        atoms.inv_mass[i] = (1.0 / *mass) as Real;
        atoms.cutoff_radius[i] = *cutoff as Real;
        atoms.image[i] = *image;
        let mut col = reg.get_mut::<GenericColumn>().unwrap();
        col.scalar[i] = *cs;
        col.vector[i] = *cv;
    }
    atoms.dt = 1.0 / 4096.0;
    (atoms, reg)
}

fn real_bits_eq(a: Real, b: Real) -> bool {
    a.to_bits() == b.to_bits()
}

fn accum_bits_eq(a: Accum, b: Accum) -> bool {
    a.to_bits() == b.to_bits()
}

fn assert_restart_fields_bit_identical(
    src: &Atom,
    src_reg: &AtomDataRegistry,
    dst: &Atom,
    dst_reg: &AtomDataRegistry,
) {
    let n = src.nlocal() as usize;
    assert_eq!(dst.nlocal(), src.nlocal(), "nlocal mismatch");
    assert_eq!(dst.natoms(), src.natoms(), "natoms mismatch");
    assert_eq!(dst.dt.to_bits(), src.dt.to_bits(), "dt not bit-identical");
    for i in 0..n {
        assert_eq!(dst.tag[i], src.tag[i], "tag[{i}]");
        assert_eq!(dst.atom_type[i], src.atom_type[i], "atom_type[{i}]");
        assert!(real_bits_eq(dst.mass[i], src.mass[i]), "mass[{i}]");
        assert!(
            real_bits_eq(dst.cutoff_radius[i], src.cutoff_radius[i]),
            "cutoff_radius[{i}]"
        );
        for d in 0..3 {
            assert!(real_bits_eq(dst.pos[i][d], src.pos[i][d]), "pos[{i}][{d}]");
            assert!(real_bits_eq(dst.vel[i][d], src.vel[i][d]), "vel[{i}][{d}]");
            assert!(
                accum_bits_eq(dst.force[i][d], src.force[i][d]),
                "force[{i}][{d}]"
            );
        }
    }
    let sc = src_reg.get::<GenericColumn>().unwrap();
    let dc = dst_reg.get::<GenericColumn>().unwrap();
    assert_eq!(dc.scalar.len(), n, "restored column length");
    assert_eq!(dc.vector.len(), n, "restored column length");
    for i in 0..n {
        assert_eq!(
            dc.scalar[i].to_bits(),
            sc.scalar[i].to_bits(),
            "column scalar[{i}]"
        );
        for d in 0..3 {
            assert_eq!(
                dc.vector[i][d].to_bits(),
                sc.vector[i][d].to_bits(),
                "column vector[{i}][{d}]"
            );
        }
    }
}

fn restore_from_restart(data: &RestartData) -> (Atom, AtomDataRegistry) {
    let rows = data.to_local_atom_rows();
    let mut atoms = Atom::new();
    let reg = registry_with_column();
    ParticleStore::new(&mut atoms, &reg)
        .replace_from_restart_rows(data.natoms, data.dt, rows, &data.atom_data_buffers)
        .expect("test restart rows are aligned");
    (atoms, reg)
}

fn restart_file_roundtrip_case(format: &str) {
    let (src, src_reg) = build_source();
    let step = 128usize;
    let rank = 0i32;

    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let uniq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let base_dir = std::env::temp_dir()
        .join(format!(
            "soil_rrt_{}_{}_{}_{}",
            std::process::id(),
            format,
            step,
            uniq
        ))
        .to_string_lossy()
        .into_owned();
    let _ = fs::remove_dir_all(&base_dir);
    fs::create_dir_all(&base_dir).unwrap();

    let cfg = RestartConfig {
        interval: 1,
        format: format.to_string(),
        read: true,
    };
    let data = RestartData::from_atoms(&src, &src_reg, step, 1);
    write_restart_inner(&data, &base_dir, step, rank, &cfg).expect("restart write");

    let ext = if format == "json" { "json" } else { "bin" };
    let filename = format!("{}/restart_{}_rank{}.{}", base_dir, step, rank, ext);
    let file = File::open(&filename).expect("reopen restart");
    let read_back: RestartData = if ext == "json" {
        serde_json::from_reader(std::io::BufReader::new(file)).expect("parse json")
    } else {
        bincode::deserialize_from(std::io::BufReader::new(file)).expect("parse bincode")
    };
    assert_eq!(read_back.total_cycle, step, "step counter round-trip");

    let (dst, dst_reg) = restore_from_restart(&read_back);
    assert_restart_fields_bit_identical(&src, &src_reg, &dst, &dst_reg);

    let _ = fs::remove_dir_all(&base_dir);
}

#[test]
#[cfg_attr(
    miri,
    ignore = "requires host filesystem access disabled under Miri isolation"
)]
fn substrate_restart_roundtrip_bincode_bit_identical() {
    restart_file_roundtrip_case("bincode");
}

#[test]
#[cfg_attr(
    miri,
    ignore = "requires host filesystem access disabled under Miri isolation"
)]
fn substrate_restart_roundtrip_json_bit_identical() {
    restart_file_roundtrip_case("json");
}

#[test]
fn substrate_restart_in_memory_roundtrip_bit_identical() {
    let (src, src_reg) = build_source();
    let step = 128usize;
    let data = RestartData::from_atoms(&src, &src_reg, step, 1);

    let bin_bytes = bincode::serialize(&data).expect("serialize bincode");
    let bin_back: RestartData = bincode::deserialize(&bin_bytes).expect("deserialize bincode");
    assert_eq!(bin_back.total_cycle, step);
    let (dst_bin, dst_bin_reg) = restore_from_restart(&bin_back);
    assert_restart_fields_bit_identical(&src, &src_reg, &dst_bin, &dst_bin_reg);

    let json_bytes = serde_json::to_vec(&data).expect("serialize json");
    let json_back: RestartData = serde_json::from_slice(&json_bytes).expect("deserialize json");
    assert_eq!(json_back.total_cycle, step);
    let (dst_json, dst_json_reg) = restore_from_restart(&json_back);
    assert_restart_fields_bit_identical(&src, &src_reg, &dst_json, &dst_json_reg);
}

#[test]
#[cfg_attr(
    miri,
    ignore = "requires host filesystem access disabled under Miri isolation"
)]
fn production_read_restart_restores_every_image_row() {
    let (src, src_reg) = build_source();
    assert!(src.image.iter().any(|&image| image != [0; 3]));
    let step = 317usize;
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let uniq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let output_dir = std::env::temp_dir().join(format!(
        "soil_production_restart_{}_{}",
        std::process::id(),
        uniq
    ));
    let restart_dir = output_dir.join("restart");
    fs::create_dir_all(&restart_dir).unwrap();

    let config = RestartConfig {
        interval: 1,
        format: "bincode".to_string(),
        read: true,
    };
    let data = RestartData::from_atoms(&src, &src_reg, step, 1);
    write_restart_inner(&data, restart_dir.to_str().unwrap(), step, 0, &config)
        .expect("restart write");

    let mut scheduler = Scheduler::default();
    scheduler.add_resource(config);
    scheduler.add_resource(CommResource(Box::new(SingleProcessComm::new())));
    scheduler.add_resource(Input {
        filename: "production-restart-test.toml".to_string(),
        output_dir: Some(output_dir.to_string_lossy().into_owned()),
    });
    scheduler.add_resource(Atom::new());
    scheduler.add_resource(registry_with_column());
    scheduler.add_resource(RunState::new());
    scheduler.add_setup_system(read_restart, ScheduleSetupSet::PostSetup);
    scheduler.organize_systems();
    scheduler.setup();

    let restored = scheduler.get_resource_ref::<Atom>().unwrap();
    let registry = scheduler.get_resource_ref::<AtomDataRegistry>().unwrap();
    let n = src.nlocal() as usize;
    assert!(restored.validate_rows(), "all Atom core rows are aligned");
    assert!(registry.validate_rows(n), "extension rows are aligned");
    assert_eq!(restored.image[..], src.image[..n]);
    assert_restart_fields_bit_identical(&src, &src_reg, &restored, &registry);
    assert_eq!(
        scheduler
            .get_resource_ref::<RunState>()
            .unwrap()
            .total_cycle,
        step + 1
    );

    let _ = fs::remove_dir_all(&output_dir);
}

#[test]
#[allow(clippy::unnecessary_cast, clippy::useless_conversion)]
fn substrate_migration_across_domain_boundary_bit_identical() {
    let mut domain = Domain::new();
    domain.boundaries_low = [0.0; 3];
    domain.boundaries_high = [10.0; 3];
    domain.sub_domain_low = [0.0, 0.0, 0.0];
    domain.sub_domain_high = [5.0, 10.0, 10.0];
    domain.update_derived();

    let (mut src, src_reg) = build_source();

    let migrant = src
        .tag
        .iter()
        .position(|&t| t == 42)
        .expect("migrant present");
    assert!(
        f64::from(src.pos[migrant][0]) >= domain.sub_domain_high[0]
            && f64::from(src.pos[migrant][0]) < domain.boundaries_high[0],
        "migrant must lie in the destination subdomain, across the boundary",
    );

    let exp_tag = src.tag[migrant];
    let exp_type = src.atom_type[migrant];
    let exp_pos = src.pos[migrant];
    let exp_vel = src.vel[migrant];
    let exp_force = src.force[migrant];
    let exp_mass = src.mass[migrant];
    let exp_cut = src.cutoff_radius[migrant];
    let exp_image = src.image[migrant];
    let (exp_cs, exp_cv) = {
        let c = src_reg.get::<GenericColumn>().unwrap();
        (c.scalar[migrant], c.vector[migrant])
    };

    let mut buf: Vec<f64> = Vec::new();
    ParticleStore::new(&mut src, &src_reg)
        .pack_migrant(migrant, &mut buf)
        .unwrap();
    ParticleStore::new(&mut src, &src_reg)
        .swap_remove(migrant)
        .unwrap();
    assert!(
        !src.tag.contains(&exp_tag),
        "migrant still on source after eviction"
    );
    assert_eq!(
        src_reg.get::<GenericColumn>().unwrap().scalar.len(),
        src.nlocal() as usize
    );

    let (mut dst, dst_reg) = build_source();
    let dst_before = dst.nlocal() as usize;
    ParticleStore::new(&mut dst, &dst_reg)
        .append_migrant(&buf)
        .unwrap();

    let j = dst.len() - 1;
    assert!(
        !dst.is_ghost[j],
        "migrated atom must be a real local atom, not a ghost"
    );

    assert_eq!(dst.tag[j], exp_tag, "tag");
    assert_eq!(dst.atom_type[j], exp_type, "atom_type");
    assert_eq!(dst.image[j], exp_image, "image flags");
    assert!(real_bits_eq(dst.mass[j], exp_mass), "mass");
    assert!(real_bits_eq(dst.cutoff_radius[j], exp_cut), "cutoff_radius");
    assert!(
        real_bits_eq(dst.inv_mass[j], (1.0 / f64::from(exp_mass)) as Real),
        "inv_mass"
    );
    for d in 0..3 {
        assert!(real_bits_eq(dst.pos[j][d], exp_pos[d]), "pos[{d}]");
        assert!(real_bits_eq(dst.vel[j][d], exp_vel[d]), "vel[{d}]");
        assert!(accum_bits_eq(dst.force[j][d], exp_force[d]), "force[{d}]");
    }

    let dc = dst_reg.get::<GenericColumn>().unwrap();
    assert_eq!(
        dc.scalar.len(),
        dst.nlocal() as usize,
        "column stays sized to nlocal"
    );
    assert_eq!(
        dc.scalar.len(),
        dst_before + 1,
        "exactly one atom migrated in"
    );
    assert_eq!(
        dc.scalar[j].to_bits(),
        exp_cs.to_bits(),
        "column scalar bit-identity"
    );
    for (d, &exp) in exp_cv.iter().enumerate() {
        assert_eq!(
            dc.vector[j][d].to_bits(),
            exp.to_bits(),
            "column vector[{d}] bit-identity"
        );
    }
}

#[test]
#[cfg_attr(
    miri,
    ignore = "requires host filesystem access disabled under Miri isolation"
)]
fn substrate_restart_and_migration_roundtrip() {
    restart_file_roundtrip_case("bincode");
    substrate_migration_across_domain_boundary_bit_identical();
}

const GROUP_A: &str = r#"
[[group]]
name = "A"
region = { type = "block", min = [8, 0, 0], max = [10, 10, 10] }
dynamic = false
"#;

const GROUP_B: &str = r#"
[[group]]
name = "B"
region = { type = "block", min = [0, 0, 0], max = [2, 10, 10] }
dynamic = false
"#;

const TYPED_GROUP: &str = "[[group]]\nname = \"typed\"\ntype = [0]\n";

struct GroupRestart {
    output_dir: std::path::PathBuf,
    format: &'static str,
    print_first: bool,
}

impl GroupRestart {
    fn app(&self, read: bool, groups: &str) -> App {
        let mut app = App::new();
        app.add_resource(Config::from_str(&format!(
            r#"
[domain]
x_high = 10.0
y_high = 10.0
z_high = 10.0

[restart]
interval = 1
format = "{}"
read = {read}
{groups}"#,
            self.format
        )));
        app.add_resource(CommResource(Box::new(SingleProcessComm::new())));
        app.add_resource(Input {
            filename: "static-group-restart.toml".to_string(),
            output_dir: Some(self.output_dir.to_string_lossy().into_owned()),
        });
        app.add_plugins(AtomPlugin)
            .add_plugins(DomainPlugin)
            .add_plugins(NeighborPlugin)
            .add_plugins(RunPlugin);
        if self.print_first {
            app.add_plugins(PrintPlugin).add_plugins(GroupPlugin);
        } else {
            app.add_plugins(GroupPlugin).add_plugins(PrintPlugin);
        }
        soil_core::register_atom_data_in_app(&mut app, GenericColumn::default());
        app
    }

    /// Checkpoints a run in which membership and position disagree.
    ///
    /// The groups select A = [0, 1] and B = [2] at setup; the final positions would select
    /// A = [0, 3] and B = [1, 2].
    fn write(&self, groups: &str) {
        let mut app = self.app(false, groups);
        for (tag, x) in [(0, 9.0), (1, 8.5), (2, 1.0)] {
            push_tagged_atom(&app, tag, x);
        }
        app.prepare();
        app.run();
        push_tagged_atom(&app, 3, 9.5);
        {
            let atoms = app.resource_cell(std::any::TypeId::of::<Atom>()).unwrap();
            let mut atoms = atoms.borrow_mut();
            let atoms = atoms.downcast_mut::<Atom>().unwrap();
            let i = atoms.tag.iter().position(|&tag| tag == 1).unwrap();
            atoms.pos[i][0] = 1.5;
        }
        app.run();
    }

    /// Restarts and checks membership from the first force-free phase of the first step onwards.
    fn read(&self, groups: &str, expected: &'static [(&'static str, &'static [u32])]) {
        let mut app = self.app(true, groups);
        app.add_update_system(
            move |atoms: Res<Atom>, groups: Res<GroupRegistry>| {
                for (name, tags) in expected {
                    assert_eq!(member_tags(&atoms, &groups, name), *tags, "group {name}");
                }
            },
            ParticleSimScheduleSet::PreInitialIntegration,
        );
        app.prepare();
        app.run();
        app.run();
        let atoms = app.get_resource_ref::<Atom>().unwrap();
        let registry = app.get_resource_ref::<AtomDataRegistry>().unwrap();
        let column = registry.get::<GenericColumn>().unwrap();
        assert_eq!(atoms.nlocal(), 4);
        assert!(registry.validate_rows(atoms.len()));
        for i in 0..4 {
            assert_eq!(column.scalar[i], tag_scalar(atoms.tag[i]));
        }
    }
}

fn tag_scalar(tag: u32) -> f64 {
    f64::from(tag) + 0.25
}

fn push_tagged_atom(app: &App, tag: u32, x: f64) {
    let atoms = app.resource_cell(std::any::TypeId::of::<Atom>()).unwrap();
    let mut atoms = atoms.borrow_mut();
    let atoms = atoms.downcast_mut::<Atom>().unwrap();
    let registry = app.get_resource_ref::<AtomDataRegistry>().unwrap();
    let mut store = ParticleStore::new(atoms, &registry);
    store.discard_ghosts().unwrap();
    store.push_default_local(u64::from(tag) + 1).unwrap();
    let i = atoms.nlocal() as usize - 1;
    atoms.tag[i] = tag;
    atoms.pos[i] = [x as Real, 5.0, 5.0];
    atoms.cutoff_radius[i] = 0.5;
    registry.get_mut::<GenericColumn>().unwrap().scalar[i] = tag_scalar(tag);
}

fn member_tags(atoms: &Atom, groups: &GroupRegistry, name: &str) -> Vec<u32> {
    let group = groups.expect(name);
    assert_eq!(group.mask.len(), atoms.nlocal() as usize);
    let mut tags: Vec<u32> = (0..group.mask.len())
        .filter(|&i| group.mask[i])
        .map(|i| atoms.tag[i])
        .collect();
    assert_eq!(group.count, tags.len());
    tags.sort_unstable();
    tags
}

/// Runs `check` in both plugin orders and both checkpoint formats.
fn for_each_group_restart(label: &str, check: impl Fn(&GroupRestart)) {
    for print_first in [false, true] {
        for format in ["bincode", "json"] {
            let run = GroupRestart {
                output_dir: std::env::temp_dir().join(format!(
                    "soil_group_restart_{}_{label}_{print_first}_{format}",
                    std::process::id()
                )),
                format,
                print_first,
            };
            let _ = fs::remove_dir_all(&run.output_dir);
            check(&run);
            let _ = fs::remove_dir_all(&run.output_dir);
        }
    }
}

macro_rules! group_restart_tests {
    ($($name:ident: $before:expr => $after:expr, $expected:expr;)*) => {$(
        #[test]
        #[cfg_attr(
            miri,
            ignore = "requires host filesystem access disabled under Miri isolation"
        )]
        fn $name() {
            for_each_group_restart(stringify!($name), |run| {
                run.write(&$before);
                run.read(&$after, $expected);
            });
        }
    )*};
}

group_restart_tests! {
    unchanged_static_groups_keep_their_members:
        [GROUP_A, GROUP_B].concat() => [GROUP_A, GROUP_B].concat(), &[("A", &[0, 1]), ("B", &[2])];
    reordered_static_groups_keep_their_members:
        [GROUP_A, GROUP_B].concat() => [GROUP_B, GROUP_A].concat(), &[("A", &[0, 1]), ("B", &[2])];
    a_static_group_added_last_is_selected_at_restart:
        GROUP_A => [GROUP_A, GROUP_B].concat(), &[("A", &[0, 1]), ("B", &[1, 2])];
    a_static_group_added_first_is_selected_at_restart:
        GROUP_A => [GROUP_B, GROUP_A].concat(), &[("A", &[0, 1]), ("B", &[1, 2])];
    the_first_static_group_is_selected_at_restart:
        "" => GROUP_A, &[("A", &[0, 3])];
    removing_the_only_static_group_leaves_other_data_intact:
        GROUP_A => "", &[("all", &[0, 1, 2, 3])];
    removing_one_static_group_keeps_the_other:
        [GROUP_A, GROUP_B].concat() => GROUP_B, &[("B", &[2])];
    a_type_group_added_first_does_not_shift_static_groups:
        [GROUP_A, GROUP_B].concat() => [TYPED_GROUP, GROUP_A, GROUP_B].concat(),
        &[("typed", &[0, 1, 2, 3]), ("A", &[0, 1]), ("B", &[2])];
    a_type_group_removed_does_not_shift_static_groups:
        [TYPED_GROUP, GROUP_A, GROUP_B].concat() => [GROUP_A, GROUP_B].concat(),
        &[("A", &[0, 1]), ("B", &[2])];
    a_changed_region_is_selected_at_restart:
        [GROUP_A, GROUP_B].concat() => [&GROUP_A.replace("[8,", "[9.2,"), GROUP_B].concat(),
        &[("A", &[3]), ("B", &[2])];
    a_changed_type_filter_is_selected_at_restart:
        GROUP_A => GROUP_A.replace("dynamic", "type = [0]\ndynamic"), &[("A", &[0, 3])];
    a_dynamic_group_made_static_is_selected_at_restart:
        GROUP_A.replace("false", "true") => GROUP_A, &[("A", &[0, 3])];
}

#[test]
fn bincode_reader_accepts_older_layouts_only_when_complete() {
    let (src, src_reg) = build_source();
    let mut data = RestartData::from_atoms(&src, &src_reg, 5, 3);
    let bytes = bincode::serialize(&data).unwrap();
    let whole = read_bincode(&bytes[..]).unwrap();
    assert_eq!((whole.ranks, &whole.values), (3, &data.values));
    // Without the values, which every newer file has, it is an older layout or truncated.
    let values = bincode::serialized_size(&data.values).unwrap() as usize;
    for missing in 1..values {
        let result = read_bincode(&bytes[..bytes.len() - missing]);
        assert!(result.is_err(), "{missing} of {values} bytes missing");
    }
    let bytes = &bytes[..bytes.len() - values];
    let older = read_bincode(bytes).unwrap();
    assert!(older.ranks == 3 && older.values.is_empty());
    // Older layouts lack the number of ranks, and also the list, which is one u64 length if empty.
    let older = &bytes[..bytes.len() - 16];
    assert_eq!(read_bincode(&bytes[..bytes.len() - 8]).unwrap().ranks, 0);
    let read_back = read_bincode(older).unwrap();
    assert!(read_back.static_groups.is_empty() && read_back.ranks == 0);
    let (dst, dst_reg) = restore_from_restart(&read_back);
    assert_restart_fields_bit_identical(&src, &src_reg, &dst, &dst_reg);

    data.static_groups = vec![soil_core::StaticGroupRecord {
        name: "wall".to_string(),
        selection: String::new(),
        members: vec![true; src.nlocal() as usize + 8],
    }];
    data.values.clear();
    let bytes = bincode::serialize(&data).unwrap();
    let bytes = &bytes[..bytes.len() - 8];
    assert_eq!(
        read_bincode(bytes).unwrap().static_groups,
        data.static_groups
    );
    let without_ranks = read_bincode(&bytes[..bytes.len() - 8]).unwrap();
    assert_eq!(without_ranks.static_groups, data.static_groups);
    assert_eq!(without_ranks.ranks, 0);
    for missing in (1..bytes.len() - older.len()).filter(|&missing| missing != 8) {
        assert!(
            read_bincode(&bytes[..bytes.len() - missing]).is_err(),
            "{missing} bytes missing"
        );
    }
}

#[test]
fn json_reader_accepts_a_checkpoint_without_the_newer_fields() {
    let (src, src_reg) = build_source();
    let data = RestartData::from_atoms(&src, &src_reg, 5, 3);
    let mut json = serde_json::to_value(&data).unwrap();
    for field in ["static_groups", "ranks", "values"] {
        json.as_object_mut().unwrap().remove(field).unwrap();
    }
    let read_back: RestartData = serde_json::from_value(json).unwrap();
    assert!(read_back.static_groups.is_empty() && read_back.ranks == 0);
}

#[test]
#[cfg_attr(
    miri,
    ignore = "requires host filesystem access disabled under Miri isolation"
)]
fn a_restart_with_other_per_atom_columns_names_the_mismatch() {
    for_each_group_restart("other_columns", |run| {
        run.write(GROUP_A);
        let file = format!("{}/restart", run.output_dir.to_string_lossy());
        for entry in fs::read_dir(&file).unwrap() {
            let path = entry.unwrap().path();
            let name = path.to_string_lossy().into_owned();
            let ext = if run.format == "json" { "json" } else { "bin" };
            let mut data = crate::restart::read_restart_file(&name, ext).unwrap();
            data.atom_data_buffers.push(vec![0.0; data.tag.len()]);
            let config = RestartConfig {
                interval: 1,
                format: run.format.to_string(),
                read: true,
            };
            write_restart_inner(&data, &file, data.total_cycle, 0, &config).unwrap();
        }
        let mut app = run.app(true, GROUP_A);
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            app.prepare();
        }))
        .expect_err("mismatched columns must be refused");
        let message = panic.downcast_ref::<String>().unwrap();
        assert!(
            message.contains("holds 2 per-atom data columns, but this run registers 1"),
            "{message}"
        );
    });
}

/// Runs `steps` steps that each move one atom by 0.5, writes every step, and returns the numbers
/// of the steps.
fn numbered_steps(output_dir: &std::path::Path, steps: usize, read: bool) -> Vec<usize> {
    let mut app = App::new();
    app.add_resource(Config::from_str(&format!(
        "[domain]\nx_high = 10.0\ny_high = 10.0\nz_high = 10.0\n\
         [dump]\ninterval = 1\nformat = \"text\"\n\
         [restart]\ninterval = 1\nformat = \"json\"\nread = {read}\n\
         [run]\nsteps = {steps}\ndt = 0.5\n"
    )));
    app.add_resource(CommResource(Box::new(SingleProcessComm::new())));
    app.add_resource(Input {
        filename: String::new(),
        output_dir: Some(output_dir.to_string_lossy().into_owned()),
    });
    app.add_plugins(AtomPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(GroupPlugin)
        .add_plugins(RunPlugin)
        .add_plugins(PrintPlugin);
    soil_core::register_atom_data_in_app(&mut app, GenericColumn::default());
    if !read {
        push_tagged_atom(&app, 1, 1.0);
    }
    let numbers = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = std::sync::Arc::clone(&numbers);
    app.add_update_system(
        move |mut atoms: ResMut<Atom>, run_state: Res<RunState>| {
            atoms.pos[0][0] += 0.5;
            sink.lock().unwrap().push(run_state.total_cycle);
        },
        ParticleSimScheduleSet::InitialIntegration,
    );
    app.start();
    let numbers = numbers.lock().unwrap().clone();
    numbers
}

#[test]
#[cfg_attr(
    miri,
    ignore = "requires host filesystem access disabled under Miri isolation"
)]
fn a_resumed_run_continues_the_step_numbers() {
    let base = std::env::temp_dir().join(format!("soil_step_numbers_{}", std::process::id()));
    let (whole, parts) = (base.join("whole"), base.join("parts"));
    let expected = numbered_steps(&whole, 7, false);
    let mut resumed = numbered_steps(&parts, 3, false);
    resumed.extend(numbered_steps(&parts, 2, true));
    resumed.extend(numbered_steps(&parts, 2, true));

    let files = |run: &std::path::Path, kind: &str| {
        let entries = fs::read_dir(run.join(kind)).unwrap();
        let mut files: Vec<_> = entries
            .map(|entry| entry.unwrap())
            .map(|entry| (entry.file_name(), fs::read_to_string(entry.path()).unwrap()))
            .collect();
        files.sort();
        files
    };
    let kinds = ["dump", "restart"];
    let [same_dumps, same_checkpoints] =
        kinds.map(|kind| files(&whole, kind) == files(&parts, kind));
    fs::remove_dir_all(&base).unwrap();
    assert_eq!(expected, [0, 1, 2, 3, 4, 5, 6]);
    assert_eq!(resumed, expected);
    assert!(same_dumps, "dump files");
    assert!(same_checkpoints, "checkpoints");
}
