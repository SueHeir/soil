use std::{
    fs::{self, File},
    io::{BufReader, BufWriter, Read},
};

use serde::{Deserialize, Serialize};
use soil_core::{
    static_group_records, Accum, Atom, AtomDataRegistry, LocalAtomRows, Real, SavedValues,
    StaticGroupRecord,
};

use super::RestartConfig;

/// Name of the image flags in [`RestartData::values`].
pub(crate) const IMAGE: &str = "image";

#[derive(Serialize, Deserialize)]
pub(crate) struct RestartData {
    pub(crate) natoms: u64,
    pub(crate) total_cycle: usize,
    pub(crate) dt: f64,
    pub(crate) tag: Vec<u32>,
    pub(crate) atom_type: Vec<u32>,
    pub(crate) pos_x: Vec<f64>,
    pub(crate) pos_y: Vec<f64>,
    pub(crate) pos_z: Vec<f64>,
    pub(crate) vel_x: Vec<f64>,
    pub(crate) vel_y: Vec<f64>,
    pub(crate) vel_z: Vec<f64>,
    pub(crate) force_x: Vec<f64>,
    pub(crate) force_y: Vec<f64>,
    pub(crate) force_z: Vec<f64>,
    pub(crate) mass: Vec<f64>,
    pub(crate) cutoff_radius: Vec<f64>,
    pub(crate) atom_data_buffers: Vec<Vec<f64>>,
    // Retained as empty serde defaults so older bincode/JSON checkpoints still deserialize.
    #[serde(default)]
    pub(crate) omega_x: Vec<f64>,
    #[serde(default)]
    pub(crate) omega_y: Vec<f64>,
    #[serde(default)]
    pub(crate) omega_z: Vec<f64>,
    #[serde(default)]
    pub(crate) torque_x: Vec<f64>,
    #[serde(default)]
    pub(crate) torque_y: Vec<f64>,
    #[serde(default)]
    pub(crate) torque_z: Vec<f64>,
    #[serde(default)]
    pub(crate) ang_mom_x: Vec<f64>,
    #[serde(default)]
    pub(crate) ang_mom_y: Vec<f64>,
    #[serde(default)]
    pub(crate) ang_mom_z: Vec<f64>,
    #[serde(default)]
    pub(crate) quaternion: Vec<[f64; 4]>,
    /// Older bincode checkpoints end before this field.
    #[serde(default)]
    pub(crate) static_groups: Vec<StaticGroupRecord>,
    /// Number of ranks of the run that wrote the file; 0 in older checkpoints, which end before it.
    #[serde(default)]
    pub(crate) ranks: u64,
    /// State that is not per atom, and [`IMAGE`]; empty only in older checkpoints, which end before it.
    #[serde(default)]
    pub(crate) values: SavedValues,
}

impl RestartData {
    #[allow(clippy::useless_conversion)]
    pub(crate) fn from_atoms(
        atoms: &Atom,
        registry: &AtomDataRegistry,
        step: usize,
        ranks: i32,
    ) -> Self {
        let nlocal = atoms.nlocal() as usize;
        let image = atoms.image[..nlocal].iter().flatten();
        let image = image.map(|&n| f64::from(n)).collect();
        RestartData {
            natoms: atoms.natoms(),
            total_cycle: step,
            dt: atoms.dt,
            tag: atoms.tag[..nlocal].to_vec(),
            atom_type: atoms.atom_type[..nlocal].to_vec(),
            pos_x: atoms.pos[..nlocal]
                .iter()
                .map(|p| f64::from(p[0]))
                .collect(),
            pos_y: atoms.pos[..nlocal]
                .iter()
                .map(|p| f64::from(p[1]))
                .collect(),
            pos_z: atoms.pos[..nlocal]
                .iter()
                .map(|p| f64::from(p[2]))
                .collect(),
            vel_x: atoms.vel[..nlocal]
                .iter()
                .map(|v| f64::from(v[0]))
                .collect(),
            vel_y: atoms.vel[..nlocal]
                .iter()
                .map(|v| f64::from(v[1]))
                .collect(),
            vel_z: atoms.vel[..nlocal]
                .iter()
                .map(|v| f64::from(v[2]))
                .collect(),
            force_x: atoms.force[..nlocal]
                .iter()
                .map(|v| f64::from(v[0]))
                .collect(),
            force_y: atoms.force[..nlocal]
                .iter()
                .map(|v| f64::from(v[1]))
                .collect(),
            force_z: atoms.force[..nlocal]
                .iter()
                .map(|v| f64::from(v[2]))
                .collect(),
            mass: atoms.mass[..nlocal].iter().map(|&m| f64::from(m)).collect(),
            cutoff_radius: atoms.cutoff_radius[..nlocal]
                .iter()
                .map(|&r| f64::from(r))
                .collect(),
            atom_data_buffers: registry.pack_all_for_restart(nlocal),
            omega_x: Vec::new(),
            omega_y: Vec::new(),
            omega_z: Vec::new(),
            torque_x: Vec::new(),
            torque_y: Vec::new(),
            torque_z: Vec::new(),
            ang_mom_x: Vec::new(),
            ang_mom_y: Vec::new(),
            ang_mom_z: Vec::new(),
            quaternion: Vec::new(),
            static_groups: static_group_records(atoms, registry),
            ranks: ranks as u64,
            values: [(IMAGE.to_string(), image)]
                .into_iter()
                .chain(registry.saved_values())
                .collect(),
        }
    }

    #[allow(clippy::unnecessary_cast)]
    pub(crate) fn to_local_atom_rows(&self) -> LocalAtomRows {
        LocalAtomRows {
            tag: self.tag.clone(),
            atom_type: self.atom_type.clone(),
            pos: self
                .pos_x
                .iter()
                .zip(&self.pos_y)
                .zip(&self.pos_z)
                .map(|((&x, &y), &z)| [x as Real, y as Real, z as Real])
                .collect(),
            vel: self
                .vel_x
                .iter()
                .zip(&self.vel_y)
                .zip(&self.vel_z)
                .map(|((&x, &y), &z)| [x as Real, y as Real, z as Real])
                .collect(),
            force: self
                .force_x
                .iter()
                .zip(&self.force_y)
                .zip(&self.force_z)
                .map(|((&x, &y), &z)| [x as Accum, y as Accum, z as Accum])
                .collect(),
            mass: self.mass.iter().map(|&m| m as Real).collect(),
            cutoff_radius: self.cutoff_radius.iter().map(|&r| r as Real).collect(),
        }
    }
}

pub(crate) fn write_restart_inner(
    data: &RestartData,
    base_dir: &str,
    step: usize,
    rank: i32,
    restart_config: &RestartConfig,
) -> Result<(), Box<dyn std::error::Error>> {
    fs::create_dir_all(base_dir)?;
    match restart_config.format.as_str() {
        "json" => {
            let filename = format!("{}/restart_{}_rank{}.json", base_dir, step, rank);
            let file = File::create(&filename)?;
            serde_json::to_writer(BufWriter::new(file), data)?;
        }
        _ => {
            let filename = format!("{}/restart_{}_rank{}.bin", base_dir, step, rank);
            let file = File::create(&filename)?;
            bincode::serialize_into(BufWriter::new(file), data)?;
        }
    }
    Ok(())
}

/// Reads a checkpoint in either format, with or without the fields that older ones lack.
pub(crate) fn read_restart_file(filename: &str, ext: &str) -> Result<RestartData, String> {
    let file = File::open(filename)
        .map_err(|error| format!("failed to open restart file '{filename}': {error}"))?;
    let reader = BufReader::new(file);
    if ext == "json" {
        serde_json::from_reader(reader)
            .map_err(|error| format!("failed to parse restart JSON '{filename}': {error}"))
    } else {
        read_bincode(reader)
            .map_err(|error| format!("failed to deserialize restart bincode '{filename}': {error}"))
    }
}

/// Decodes a bincode checkpoint, reading missing `static_groups`, `ranks` and `values` as zeros.
pub(crate) fn read_bincode(reader: impl Read) -> Result<RestartData, String> {
    // An empty list or map, which is its length, and a number take 8 bytes each.
    let mut padding = [0; 24].as_slice();
    let data: RestartData =
        bincode::deserialize_from(reader.chain(&mut padding)).map_err(|error| error.to_string())?;
    let complete = match padding.len() {
        24 => true,
        _ if !data.values.is_empty() => false,
        16 => true,
        8 => data.ranks == 0,
        0 => data.ranks == 0 && data.static_groups.is_empty(),
        _ => false,
    };
    if complete {
        Ok(data)
    } else {
        Err("the file is truncated".to_string())
    }
}
