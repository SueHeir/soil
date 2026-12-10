//! Minimal serial SOIL simulation assembling the core substrate plugins.

use std::any::TypeId;

use grass_app::prelude::*;
use soil_core::{
    Atom, AtomPlugin, CommunicationPlugin, Domain, DomainPlugin, Neighbor, NeighborPlugin,
};

fn main() {
    let mut app = App::new();

    app.add_plugins(AtomPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(CommunicationPlugin);

    app.prepare();

    {
        let cell = app
            .get_mut_resource(TypeId::of::<Atom>())
            .expect("AtomPlugin registers the Atom resource");
        let mut binder = cell.borrow_mut();
        let atoms = binder.downcast_mut::<Atom>().unwrap();
        // SAFETY: No AtomData columns are registered, so pushing directly preserves row alignment.
        unsafe { atoms.push_test_atom(0, [0.25, 0.5, 0.5], 0.3, 1.0) };
        // SAFETY: Same as above.
        unsafe { atoms.push_test_atom(1, [0.55, 0.5, 0.5], 0.3, 1.0) };
        // SAFETY: Same as above.
        unsafe { atoms.push_test_atom(2, [0.85, 0.5, 0.5], 0.3, 1.0) };
        // SAFETY: Matches the 3 pushed local atoms and 0 ghosts.
        unsafe { atoms.set_layout_unchecked(3, 0, 3) };
    }

    for _ in 0..3 {
        app.run();
    }

    let atoms = app.get_resource_ref::<Atom>().unwrap();
    let domain = app.get_resource_ref::<Domain>().unwrap();
    let neighbor = app.get_resource_ref::<Neighbor>().unwrap();
    let nlocal = atoms.nlocal() as usize;

    println!(
        "box = [{:?} .. {:?}], {} local atoms",
        domain.boundaries_low, domain.boundaries_high, nlocal
    );
    let mut npairs = 0usize;
    for (i, j) in neighbor.pairs(nlocal) {
        npairs += 1;
        println!("pair ({i}, {j})");
    }
    println!("{npairs} neighbor pair(s) within cutoff");
}
