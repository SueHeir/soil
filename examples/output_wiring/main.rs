//! Registers custom `soil_print` dump columns, dump formats, and thermo values.

use std::any::TypeId;

use grass_app::prelude::*;
use soil_core::{Atom, AtomDataRegistry, AtomPlugin};
use soil_print::{DumpFrame, DumpRegistry, PrintPlugin, Thermo};

fn main() {
    let mut app = App::new();

    app.add_plugins(AtomPlugin).add_plugins(PrintPlugin);

    {
        let dump_reg = app.get_resource_ref::<DumpRegistry>().unwrap();

        dump_reg.register_scalar("speed", |atoms: &Atom, _reg: &AtomDataRegistry| {
            let n = atoms.nlocal() as usize;
            (0..n)
                .map(|i| {
                    let v = atoms.vel[i];
                    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
                })
                .collect()
        });

        dump_reg.register_vector("force", |atoms: &Atom, _reg: &AtomDataRegistry| {
            let n = atoms.nlocal() as usize;
            (0..n).map(|i| atoms.force[i]).collect()
        });

        dump_reg.register_format("xyz", |frame: &DumpFrame| {
            let mut s = format!("{}\n\n", frame.n());
            for p in &frame.pos[..frame.n()] {
                s.push_str(&format!("C {} {} {}\n", p[0], p[1], p[2]));
            }
            let _ = s;
            Ok(())
        });

        println!("registered dump formats: {:?}", dump_reg.format_names());
        println!("has per-atom callbacks: {}", dump_reg.has_callbacks());
    }

    {
        let cell = app.get_mut_resource(TypeId::of::<Thermo>()).unwrap();
        let mut binder = cell.borrow_mut();
        let thermo = binder.downcast_mut::<Thermo>().unwrap();
        thermo.set("pe", 1.234e-3);
        println!("thermo interval = {} steps", thermo.interval);
    }
}
