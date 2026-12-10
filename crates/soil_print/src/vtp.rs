use std::{
    fs::{self, File},
    io::{BufWriter, Write},
};

use grass_scheduler::prelude::*;
use serde::{Deserialize, Serialize};
use soil_core::{Atom, AtomDataRegistry, CommResource, Input, RunConfig, RunState};

use crate::DumpRegistry;

/// TOML `[vtp]` configuration for ParaView `.vtp` output.
#[derive(Serialize, Deserialize, Clone, Default)]
#[serde(deny_unknown_fields)]
pub struct VtpConfig {
    /// Write VTP every N steps (`0` disables output).
    #[serde(default)]
    pub interval: usize,
}

fn write_vtp_data_array(
    w: &mut impl Write,
    vtp_type: &str,
    name: &str,
    n: usize,
    value_fn: impl Fn(usize) -> String,
) -> std::io::Result<()> {
    writeln!(
        w,
        "<DataArray type=\"{}\" Name=\"{}\" format=\"ascii\">",
        vtp_type, name
    )?;
    for i in 0..n {
        writeln!(w, "{}", value_fn(i))?;
    }
    writeln!(w, "</DataArray>")?;
    Ok(())
}

/// Write per-rank ParaView `.vtp` files at the configured interval.
#[allow(clippy::too_many_arguments)]
pub fn print_vtp(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    run_state: Res<RunState>,
    comm: Res<CommResource>,
    input: Res<Input>,
    vtp_config: Res<VtpConfig>,
    run_config: Res<RunConfig>,
    scheduler_manager: Res<SchedulerManager>,
    dump_registry: Res<DumpRegistry>,
) {
    let count = run_state.total_cycle;
    let rank = comm.rank();
    let stage = run_config.current_stage(scheduler_manager.index);
    let interval = stage
        .overrides
        .get("vtp_interval")
        .and_then(|v| v.as_integer())
        .and_then(|i| usize::try_from(i).ok())
        .unwrap_or(vtp_config.interval);
    if interval == 0 || !count.is_multiple_of(interval) {
        return;
    }
    if let Err(e) = print_vtp_inner(&atoms, &registry, count, rank, &input, &dump_registry) {
        eprintln!("WARNING: VTP write failed at step {}: {}", count, e);
    }
}

fn print_vtp_inner(
    atoms: &Atom,
    registry: &AtomDataRegistry,
    count: usize,
    rank: i32,
    input: &Input,
    dump_reg: &DumpRegistry,
) -> std::io::Result<()> {
    let base_dir = match input.output_dir.as_deref() {
        Some(dir) => format!("{}/vtp", dir),
        None => "vtp".to_string(),
    };
    let filename = format!("{}/{}CYCLE_{}RANK.vtp", base_dir, count, rank);
    fs::create_dir_all(&base_dir)?;
    let mut w = BufWriter::new(File::create(&filename)?);

    let n = atoms.len();
    let nlocal = atoms.nlocal() as usize;

    write!(
        w,
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<VTKFile type=\"PolyData\" version=\"0.1\" byte_order=\"LittleEndian\">\n<PolyData>\n"
    )?;
    writeln!(w, "<Piece NumberOfPoints=\"{}\">", n)?;

    writeln!(
        w,
        "<Points><DataArray type=\"Float32\" NumberOfComponents=\"3\" format=\"ascii\">"
    )?;
    for i in 0..n {
        writeln!(
            w,
            "{} {} {}",
            atoms.pos[i][0], atoms.pos[i][1], atoms.pos[i][2]
        )?;
    }
    write!(w, "</DataArray>\n</Points>\n")?;

    writeln!(w, "<PointData Scalars=\"\" Vectors=\"\">")?;
    write_vtp_data_array(&mut w, "Float32", "Radius", n, |i| {
        format!("{}", atoms.cutoff_radius[i])
    })?;
    write_vtp_data_array(&mut w, "Float32", "Vel_Mag", n, |i| {
        let vmag =
            (atoms.vel[i][0].powi(2) + atoms.vel[i][1].powi(2) + atoms.vel[i][2].powi(2)).sqrt();
        format!("{vmag}")
    })?;
    write_vtp_data_array(&mut w, "Int32", "IsGhost", n, |i| {
        if i >= nlocal {
            "1".to_string()
        } else {
            "0".to_string()
        }
    })?;

    for (name, f) in dump_reg.scalar_fns.borrow().iter() {
        let data = f(atoms, registry);
        write_vtp_data_array(&mut w, "Float32", name, n, |i| {
            if i < data.len() {
                format!("{}", data[i])
            } else {
                "0".to_string()
            }
        })?;
    }

    for (name, f) in dump_reg.vector_fns.borrow().iter() {
        let data = f(atoms, registry);
        writeln!(
            w,
            "<DataArray type=\"Float32\" Name=\"{}\" NumberOfComponents=\"3\" format=\"ascii\">",
            name
        )?;
        for i in 0..n {
            if i < data.len() {
                writeln!(w, "{} {} {}", data[i][0], data[i][1], data[i][2])?;
            } else {
                writeln!(w, "0 0 0")?;
            }
        }
        writeln!(w, "</DataArray>")?;
    }

    write!(w, "</PointData>\n</Piece>\n</PolyData>\n</VTKFile>\n")?;
    Ok(())
}
