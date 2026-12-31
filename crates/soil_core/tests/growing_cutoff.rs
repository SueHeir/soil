//! A full rebuild must find contacts beyond the initial bin stencil.

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use soil_core::{
    Atom, AtomDataRegistry, AtomPlugin, CommResource, Config, Domain, DomainPlugin, Neighbor,
    NeighborPlugin, ParticleSimScheduleSet, ParticleStore, Real, RunPlugin, SingleProcessComm,
};

fn insert(atoms: &mut Atom, registry: &AtomDataRegistry, tag: u32, x: Real, radius: Real) {
    let i = atoms.len();
    ParticleStore::new(atoms, registry)
        .push_default_local((i + 1) as u64)
        .unwrap();
    atoms.tag[i] = tag;
    atoms.pos[i] = [x, 10.0, 10.0];
    atoms.cutoff_radius[i] = radius;
}

fn check_contacts(grow: bool) {
    let mut app = App::new();
    app.add_resource(Config::from_str(
        r#"
[domain]
x_high = 20.0
y_high = 20.0
z_high = 20.0
[neighbor]
skin_fraction = 1.0
[[run]]
steps = 1
[[run]]
steps = 1
"#,
    ));
    app.add_plugins(AtomPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(RunPlugin)
        .add_resource(CommResource(Box::new(SingleProcessComm::new())));
    app.add_setup_system(
        (move |mut atoms: ResMut<Atom>, registry: Res<AtomDataRegistry>| {
            atoms.dt = 0.01;
            let spacing = if grow { 5.0 } else { 3.0 };
            insert(&mut atoms, &registry, 0, 10.0 - spacing, 0.5);
            insert(&mut atoms, &registry, 2, 10.0 + spacing, 0.5);
            if grow {
                insert(&mut atoms, &registry, 1, 10.0, 0.5);
            }
        })
        .run_if(first_stage_only()),
        ScheduleSetupSet::Setup,
    );
    app.add_update_system(
        move |mut atoms: ResMut<Atom>,
              registry: Res<AtomDataRegistry>,
              stage: Res<SchedulerManager>| {
            if stage.index == 1 {
                if grow {
                    for i in 0..atoms.nlocal() as usize {
                        atoms.cutoff_radius[i] = 3.0;
                    }
                } else {
                    insert(&mut atoms, &registry, 1, 10.0, 3.0);
                }
            }
        },
        ParticleSimScheduleSet::InitialIntegration,
    );
    app.start();
    let atoms = app.get_resource_ref::<Atom>().unwrap();
    let neighbor = app.get_resource_ref::<Neighbor>().unwrap();
    let domain = app.get_resource_ref::<Domain>().unwrap();
    let mut pairs: Vec<_> = neighbor
        .pairs(atoms.nlocal() as usize)
        .map(|(i, j)| {
            let mut pair = [atoms.tag[i], atoms.tag[j]];
            pair.sort();
            pair
        })
        .collect();
    pairs.sort();
    assert_eq!(
        (pairs, neighbor.cached_max_cutoff, domain.ghost_cutoff),
        (vec![[0, 1], [1, 2]], 6.0, 6.0)
    );
}

#[test]
fn growing_radii_find_both_pairs() {
    check_contacts(true);
}

#[test]
fn stage_two_insertion_finds_both_pairs() {
    check_contacts(false);
}
