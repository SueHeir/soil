use super::core_api::*;
use grass_app::prelude::*;

pub fn check_border(
    comm: impl CommBackend + 'static,
    origin: f64,
    length: f64,
    boundary: BoundaryType,
) {
    let border = origin + ((origin + length) - origin) / f64::from(comm.size());
    check_exchange(
        comm,
        origin,
        length,
        boundary,
        [
            (border.next_down(), 0, 0),
            (border, 1, 1),
            (border.next_up(), 1, 1),
        ],
    );
}

pub fn check_migrants(comm: impl CommBackend + 'static, origin: f64, length: f64) {
    let size = comm.size();
    let width = ((origin + length) - origin) / f64::from(size);
    let mut probes = vec![((origin + length).next_down(), 0, size - 1)];
    for right in 1..size {
        let face = origin + width * f64::from(right);
        probes.push((face.next_down(), right, right - 1));
        probes.push((face.next_up(), right - 1, right));
    }
    check_exchange(comm, origin, length, BoundaryType::Periodic, probes);
}

pub fn check_wrap(comm: impl CommBackend + 'static) {
    let last = comm.size() - 1;
    check_exchange(
        comm,
        -0.5,
        1.0,
        BoundaryType::Periodic,
        [(0.5_f64.next_down(), 0, last)],
    );
}

fn check_exchange(
    comm: impl CommBackend + 'static,
    origin: f64,
    length: f64,
    boundary: BoundaryType,
    probes: impl IntoIterator<Item = (f64, i32, i32)>,
) {
    let config = DomainConfig {
        x_low: origin,
        x_high: origin + length,
        boundary_x: boundary,
        ..Default::default()
    };
    let domain = decompose_domain(&config, &comm);
    let mut atoms = Atom::new();
    let registry = AtomDataRegistry::new();
    let rank = comm.rank();
    let mut expected = Vec::new();
    for (tag, (x, source, owner)) in probes.into_iter().enumerate() {
        let tag = tag as u32 + 1;
        let pos = [x, 0.5, 0.5];
        if rank == owner {
            assert!(domain.sub_domain_low[0] <= x && x < domain.sub_domain_high[0]);
            expected.push((tag, pos));
        }
        if rank == source {
            let i = atoms.len();
            ParticleStore::new(&mut atoms, &registry)
                .push_default_local(3)
                .unwrap();
            atoms.tag[i] = tag;
            atoms.pos[i] = pos;
        }
    }
    let mut app = App::new();
    app.add_resource(atoms);
    app.add_resource(domain);
    app.add_resource(registry);
    app.add_resource(CommResource(Box::new(comm)));
    app.add_resource(CommBuffers::default());
    app.add_resource(CommTopology {
        swap_directions: [[-1; 3]; 2],
        periodic_swap: [[0.0; 3]; 2],
        swap_data: Vec::new(),
        maxneed: [0; 3],
    });
    app.add_update_system(comm_setup, ParticleSimScheduleSet::Setup);
    app.add_update_system(exchange, ParticleSimScheduleSet::PreNeighbor);
    app.prepare();
    app.run();
    let atoms = app.get_resource_ref::<Atom>().unwrap();
    assert_eq!(atoms.nlocal() as usize, expected.len(), "rank {rank}");
    let mut actual: Vec<_> = atoms
        .tag
        .iter()
        .copied()
        .zip(atoms.pos.iter().copied())
        .collect();
    actual.sort_by_key(|&(tag, _)| tag);
    assert_eq!(actual, expected, "rank {rank}");
}
