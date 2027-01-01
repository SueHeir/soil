//! MPI and single-process ghost communication, atom migration, and reverse force reduction.

use std::ops::Range;

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use serde::{Deserialize, Serialize};

pub use grass_mpi::{finalize_mpi, CommBackend, CommResource, SendRecvOp, SingleProcessComm};
#[cfg(feature = "mpi_backend")]
pub use grass_mpi::{get_mpi_world, MpiCommBackend};

use crate::{
    debug_assert_particle_invariant, Accum, Atom, AtomDataRegistry, CommState, Config, Domain,
    Neighbor, ParticleSimScheduleSet, ParticleStore, Real, ScheduleSetupSet,
};

/// Type-level label for [`borders`].
pub struct BordersSystem;
impl SystemLabel for BordersSystem {
    const NAME: &'static str = "borders";
}
/// Stable scheduler key for [`borders`].
pub const BORDERS: SystemKey<BordersSystem> = SystemKey::new();

/// Type-level label for [`reverse_send_force`].
pub struct ReverseSendForceSystem;
impl SystemLabel for ReverseSendForceSystem {
    const NAME: &'static str = "reverse_send_force";
}
/// Stable scheduler key for [`reverse_send_force`].
pub const REVERSE_SEND_FORCE: SystemKey<ReverseSendForceSystem> = SystemKey::new();

/// Type-level label for [`exchange`].
pub struct ExchangeSystem;
impl SystemLabel for ExchangeSystem {
    const NAME: &'static str = "exchange";
}
/// Stable scheduler key for [`exchange`].
pub const EXCHANGE: SystemKey<ExchangeSystem> = SystemKey::new();

// ── CommConfig ──────────────────────────────────────────────────────────────

#[inline]
fn to_f64(x: impl Into<f64>) -> f64 {
    x.into()
}

fn default_one_i32() -> i32 {
    1
}

/// Precision for base position/velocity payloads in forward ghost communication.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
#[serde(rename_all = "lowercase")]
pub enum ForwardCommPrecision {
    /// Full `f64` forward payload.
    #[default]
    F64,
    /// Round base ghost positions and velocities to `f32` before forwarding.
    F32,
}

/// TOML `[comm]` MPI processor grid configuration.
#[derive(Serialize, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct CommConfig {
    /// Number of MPI ranks in x.
    #[serde(default = "default_one_i32")]
    pub processors_x: i32,
    /// Number of MPI ranks in y.
    #[serde(default = "default_one_i32")]
    pub processors_y: i32,
    /// Number of MPI ranks in z.
    #[serde(default = "default_one_i32")]
    pub processors_z: i32,
    /// Precision for per-step forward ghost position/velocity updates.
    #[serde(default)]
    pub forward_precision: ForwardCommPrecision,
}

impl Default for CommConfig {
    fn default() -> Self {
        CommConfig {
            processors_x: 1,
            processors_y: 1,
            processors_z: 1,
            forward_precision: ForwardCommPrecision::F64,
        }
    }
}

// ── CommBuffers ──────────────────────────────────────────────────────────────

/// Per-swap send/recv scratch buffers for overlapped ghost communication.
#[derive(Default)]
pub struct SwapScratch {
    /// Outgoing `f64` payload buffer.
    pub send: Vec<f64>,
    /// Incoming `f64` payload buffer.
    pub recv: Vec<f64>,
    /// Outgoing `f32` base pos/vel buffer.
    pub send_f32: Vec<f32>,
    /// Incoming `f32` base pos/vel buffer.
    pub recv_f32: Vec<f32>,
    /// Outgoing `f64` transport bridge for `f32` forward payloads.
    pub send_bridge: Vec<f64>,
    /// Incoming `f64` transport bridge for `f32` forward payloads.
    pub recv_bridge: Vec<f64>,
    /// Outgoing `f64` extension-field buffer alongside `f32` forwarding.
    pub send_extra: Vec<f64>,
    /// Incoming `f64` extension-field buffer alongside `f32` forwarding.
    pub recv_extra: Vec<f64>,
}

/// Persistent communication buffers reused across timesteps.
#[derive(Default)]
pub struct CommBuffers {
    /// Send buffer for ghost border rebuilds.
    pub border_send_buff: Vec<f64>,
    /// Per-direction exchange scratch buffers.
    pub exchange_buffs: Vec<Vec<f64>>,
    /// Receive buffer for per-step ghost communication.
    pub recv_buff: Vec<f64>,
    /// Send buffer for reverse force communication.
    pub reverse_send_buff: Vec<f64>,
    /// Per-swap scratch for forward ghost communication.
    pub forward_scratch: Vec<SwapScratch>,
    /// Per-swap scratch for reverse force communication.
    pub reverse_scratch: Vec<SwapScratch>,
    /// Receive buffer for count-first border and exchange payloads.
    pub border_recv_buff: Vec<f64>,
}

/// Saved sendlist and metadata for a single border swap.
pub struct SwapData {
    /// Local atom indices packed in this swap.
    pub send_indices: Vec<usize>,
    /// First ghost index where received atoms are stored.
    pub recv_start: usize,
    /// Number of ghosts received in this swap.
    pub recv_count: usize,
    /// Destination rank.
    pub to_proc: i32,
    /// Source rank.
    pub from_proc: i32,
    /// Periodic position shift applied to ghosts.
    pub periodic_offset: [f64; 3],
    /// Lees–Edwards streaming-velocity shift applied to ghosts.
    pub vel_offset: [f64; 3],
}

/// Neighbor ranks, periodic shifts, and saved sendlists for ghost communication.
pub struct CommTopology {
    /// Neighbor rank per swap slot (lower/upper) in each dimension (`-1` = none).
    pub swap_directions: [[i32; 3]; 2],
    /// Periodic shift sign per swap slot (lower/upper) in each dimension.
    pub periodic_swap: [[f64; 3]; 2],
    /// Per-swap sendlists recorded at the last ghost rebuild; a multi-hop round sends only
    /// ghosts received by the previous round in the same direction.
    pub swap_data: Vec<SwapData>,
    /// Number of swap layers needed per dimension (`0` = uninitialized).
    pub maxneed: [i32; 3],
}

fn newton_on(neighbor: Res<Neighbor>) -> bool {
    neighbor.newton
}

/// Registers processor-grid setup, ghost communication, exchange, and reverse force reduction.
pub struct CommunicationPlugin;

impl Plugin for CommunicationPlugin {
    fn default_config(&self) -> Option<&str> {
        Some(
            r#"[comm]
# Number of MPI processors in each dimension
processors_x = 1
processors_y = 1
processors_z = 1
# Forward ghost position/velocity precision: "f64" (default) or "f32"
forward_precision = "f64""#,
        )
    }

    fn build(&self, app: &mut App) {
        Config::load::<CommConfig>(app, "comm");

        // Select backend based on feature flag
        #[cfg(feature = "mpi_backend")]
        {
            let world = get_mpi_world();
            app.add_resource(CommResource(Box::new(MpiCommBackend::new(world))));
        }
        #[cfg(not(feature = "mpi_backend"))]
        {
            app.add_resource(CommResource(Box::new(SingleProcessComm::new())));
        }

        app.add_resource(CommBuffers::default());
        app.add_resource(CommTopology {
            swap_directions: [[-1, -1, -1], [-1, -1, -1]],
            periodic_swap: [[0.0; 3], [0.0; 3]],
            swap_data: Vec::new(),
            maxneed: [0, 0, 0],
        });

        app.add_fallible_setup_system(
            "validate communication processor grid",
            |app: &mut App| {
                let config = app.get_resource_ref::<CommConfig>().ok_or_else(|| {
                    AppError::message("CommunicationPlugin did not register CommConfig")
                })?;
                let comm = app.get_resource_ref::<CommResource>().ok_or_else(|| {
                    AppError::message("CommunicationPlugin did not register CommResource")
                })?;
                if config.processors_x <= 0 || config.processors_y <= 0 || config.processors_z <= 0
                {
                    return Err(AppError::message(format!(
                        "[comm] processor counts must be positive, got {} {} {}",
                        config.processors_x, config.processors_y, config.processors_z
                    )));
                }
                let configured = config
                    .processors_x
                    .checked_mul(config.processors_y)
                    .and_then(|v| v.checked_mul(config.processors_z));
                if configured != Some(comm.size()) {
                    return Err(AppError::message(format!(
                        "[comm] processors {} {} {} do not match communicator size {}",
                        config.processors_x,
                        config.processors_y,
                        config.processors_z,
                        comm.size()
                    )));
                }
                Ok(())
            },
            ScheduleSetupSet::PreSetup,
        );

        app.add_setup_system(
            comm_read_input.run_if(first_stage_only()),
            ScheduleSetupSet::PreSetup,
        )
        .add_setup_system(
            comm_setup.run_if(first_stage_only()),
            ScheduleSetupSet::PostSetup,
        )
        .add_update_system(
            borders
                .label(BORDERS)
                .requires(crate::SORT_ATOMS)
                .run_if(in_state(CommState::FullRebuild)),
            ParticleSimScheduleSet::PreNeighbor,
        )
        .add_update_system(
            forward_comm_borders.run_if(in_state(CommState::CommunicateOnly)),
            ParticleSimScheduleSet::PreNeighbor,
        )
        .add_update_system(
            reverse_send_force
                .label(REVERSE_SEND_FORCE)
                .run_if(newton_on),
            ParticleSimScheduleSet::PostForce,
        );

        #[cfg(feature = "mpi_backend")]
        app.add_update_system(
            exchange
                .label(EXCHANGE)
                .run_if(in_state(CommState::FullRebuild)),
            ParticleSimScheduleSet::Exchange,
        );

        app.add_cleanup(finalize_mpi);
    }
}

// ── Shared systems ───────────────────────────────────────────────────────────

/// Read `[comm]` config and set up the processor grid decomposition.
pub fn comm_read_input(config: Res<CommConfig>, mut comm: ResMut<CommResource>) {
    if comm.rank() == 0 {
        println!(
            "Comm: processors {} {} {}",
            config.processors_x, config.processors_y, config.processors_z
        );
    }

    let decomp = [
        config.processors_x,
        config.processors_y,
        config.processors_z,
    ];
    let valid_positive =
        config.processors_x > 0 && config.processors_y > 0 && config.processors_z > 0;
    let mul = config
        .processors_x
        .checked_mul(config.processors_y)
        .and_then(|v| v.checked_mul(config.processors_z));
    if !valid_positive || mul != Some(comm.size()) {
        panic!("processor grid does not match communicator size");
    }

    let rank = comm.rank();
    let pz = config.processors_z;
    let py = config.processors_y;
    let position = [rank / (py * pz), (rank / pz) % py, rank % pz];

    comm.set_processor_grid(decomp, position);
}

fn pos_to_rank(pos: [i32; 3], decomp: [i32; 3]) -> i32 {
    pos[0] * decomp[1] * decomp[2] + pos[1] * decomp[2] + pos[2]
}

/// Compute neighbor ranks and periodic swap offsets for each dimension.
pub fn comm_setup(comm: Res<CommResource>, mut topo: ResMut<CommTopology>, domain: Res<Domain>) {
    let decomp = comm.processor_decomposition();
    let pos = comm.processor_position();
    let periodic = domain.periodic_flags();

    topo.swap_directions = [[-1; 3]; 2];
    topo.periodic_swap = [[0.0; 3]; 2];

    for dim in 0..3 {
        if pos[dim] + 1 < decomp[dim] {
            let mut neighbor_pos = pos;
            neighbor_pos[dim] += 1;
            topo.swap_directions[1][dim] = pos_to_rank(neighbor_pos, decomp);
        } else if periodic[dim] {
            let mut neighbor_pos = pos;
            neighbor_pos[dim] = 0;
            topo.swap_directions[1][dim] = pos_to_rank(neighbor_pos, decomp);
            topo.periodic_swap[1][dim] = -1.0;
        }

        if pos[dim] >= 1 {
            let mut neighbor_pos = pos;
            neighbor_pos[dim] -= 1;
            topo.swap_directions[0][dim] = pos_to_rank(neighbor_pos, decomp);
        } else if periodic[dim] {
            let mut neighbor_pos = pos;
            neighbor_pos[dim] = decomp[dim] - 1;
            topo.swap_directions[0][dim] = pos_to_rank(neighbor_pos, decomp);
            topo.periodic_swap[0][dim] = 1.0;
        }
    }
}

// ── Helpers ───────────────────────────────────────────────────────────────────

struct BorderSwap {
    dim: usize,
    swap: usize,
    change_pos: [f64; 3],
    vel_offset: [f64; 3],
    /// Halo depth (`0` = four cutoff radii per atom).
    reach: f64,
    /// Rows eligible for sending: everything on the first hop, received ghosts on later hops.
    scan: Range<usize>,
}

/// Halo depth along `dim` for `cutoff`, inflated on sheared faces so border selection stays conservative.
fn border_reach(domain: &Domain, dim: usize, cutoff: f64) -> f64 {
    let inflate = if domain.triclinic {
        match dim {
            0 => {
                1.0 + domain.tilt[0].abs() / domain.size[1] + domain.tilt[1].abs() / domain.size[2]
            }
            1 => 1.0 + domain.tilt[2].abs() / domain.size[2],
            _ => 1.0,
        }
    } else {
        1.0
    };
    cutoff * inflate
}

/// Farthest any rank's local atom lies beyond a face shared with another rank or image.
fn max_excursion(
    atoms: &Atom,
    domain: &Domain,
    topo: &CommTopology,
    comm: &dyn CommBackend,
) -> f64 {
    let mut lowest = [f64::INFINITY; 3];
    let mut highest = [f64::NEG_INFINITY; 3];
    for &pos in &atoms.pos[..atoms.nlocal as usize] {
        let mut p = pos.map(to_f64);
        if domain.triclinic {
            p = domain.x2lamda(p);
        }
        for dim in 0..3 {
            lowest[dim] = lowest[dim].min(p[dim]);
            highest[dim] = highest[dim].max(p[dim]);
        }
    }
    let (low, high, scale) = if domain.triclinic {
        (domain.sub_lamda_low, domain.sub_lamda_high, domain.size)
    } else {
        (domain.sub_domain_low, domain.sub_domain_high, [1.0; 3])
    };
    let mut excursion = 0.0f64;
    for dim in 0..3 {
        if topo.swap_directions[0][dim] != -1 {
            excursion = excursion.max((low[dim] - lowest[dim]) * scale[dim]);
        }
        if topo.swap_directions[1][dim] != -1 {
            excursion = excursion.max((highest[dim] - high[dim]) * scale[dim]);
        }
    }
    -comm.all_reduce_min_f64(-excursion)
}

fn pack_border_atoms(
    atoms: &mut Atom,
    registry: &AtomDataRegistry,
    neighbor: Option<&Neighbor>,
    params: &BorderSwap,
    domain: &Domain,
    send_buff: &mut Vec<f64>,
    packed_indices: &mut Vec<usize>,
) -> i32 {
    let mut count = 0i32;
    packed_indices.clear();
    let ghost_cutoff = params.reach;
    let use_fixed_cut = ghost_cutoff > 0.0;
    let dim = params.dim;
    let swap = params.swap;

    if domain.triclinic {
        let lo_face = domain.sub_lamda_low[dim];
        let hi_face = domain.sub_lamda_high[dim];
        let cut_l = border_reach(domain, dim, ghost_cutoff) / domain.size[dim];
        for i in params.scan.clone() {
            let pr = atoms.pos[i];
            let lam_dim = domain.x2lamda([to_f64(pr[0]), to_f64(pr[1]), to_f64(pr[2])])[dim];
            let cut = if use_fixed_cut {
                cut_l
            } else {
                border_reach(domain, dim, to_f64(atoms.cutoff_radius[i]) * 4.0) / domain.size[dim]
            };
            let in_skin = if swap == 0 {
                lam_dim < lo_face + cut
            } else {
                lam_dim >= hi_face - cut
            };
            if in_skin {
                ParticleStore::new(atoms, registry)
                    .pack_border(i, params.change_pos, params.vel_offset, send_buff)
                    .expect("border packing found invalid particle columns");
                packed_indices.push(i);
                count += 1;
            }
        }
        return count;
    }

    let lo_face = domain.sub_domain_low[dim];
    let hi_face = domain.sub_domain_high[dim];
    let fixed_thresh = if swap == 0 {
        lo_face + ghost_cutoff
    } else {
        hi_face - ghost_cutoff
    };

    if use_fixed_cut {
        if let Some(neighbor) = neighbor {
            if neighbor.local_cells_valid
                && neighbor.sorted_local_cell.len() >= atoms.nlocal as usize
                && neighbor.bin_total_cells > 0
                && pack_orthogonal_border_bins(
                    atoms,
                    registry,
                    neighbor,
                    params,
                    fixed_thresh,
                    send_buff,
                    packed_indices,
                )
            {
                return packed_indices.len() as i32;
            }
        }
    }

    for i in params.scan.clone() {
        let pos_dim = atoms.pos_component(i, dim);
        let in_skin = if use_fixed_cut {
            if swap == 0 {
                pos_dim < fixed_thresh
            } else {
                pos_dim >= fixed_thresh
            }
        } else {
            let cut = to_f64(atoms.cutoff_radius[i]) * 4.0;
            if swap == 0 {
                pos_dim < lo_face + cut
            } else {
                pos_dim >= hi_face - cut
            }
        };
        if in_skin {
            ParticleStore::new(atoms, registry)
                .pack_border(i, params.change_pos, params.vel_offset, send_buff)
                .expect("border packing found invalid particle columns");
            packed_indices.push(i);
            count += 1;
        }
    }
    count
}

fn pack_orthogonal_border_bins(
    atoms: &mut Atom,
    registry: &AtomDataRegistry,
    neighbor: &Neighbor,
    params: &BorderSwap,
    fixed_thresh: f64,
    send_buff: &mut Vec<f64>,
    packed_indices: &mut Vec<usize>,
) -> bool {
    let dim = params.dim;
    let swap = params.swap;
    let nlocal = atoms.nlocal as usize;
    let covers_locals = params.scan.start == 0 && params.scan.end >= nlocal;
    if nlocal == 0 || !covers_locals || neighbor.bin_size[dim] <= 0.0 {
        return false;
    }

    let cells = &neighbor.sorted_local_cell[..nlocal];
    let [nx, ny, nz] = neighbor.bin_count;
    if nx <= 0 || ny <= 0 || nz <= 0 {
        return false;
    }

    let mut pack_cell = |cell: i32| {
        let cell = cell as u32;
        let mut start = lower_bound_u32(cells, cell);
        while start < nlocal && cells[start] == cell {
            let i = start;
            let pos_dim = atoms.pos_component(i, dim);
            let in_skin = if swap == 0 {
                pos_dim < fixed_thresh
            } else {
                pos_dim >= fixed_thresh
            };
            if in_skin {
                ParticleStore::new(atoms, registry)
                    .pack_border(i, params.change_pos, params.vel_offset, send_buff)
                    .expect("border packing found invalid particle columns");
                packed_indices.push(i);
            }
            start += 1;
        }
    };

    let [ox, oy, oz] = neighbor.bin_origin;
    let [bsx, bsy, bsz] = neighbor.bin_size;
    let coord_range = |origin: f64, bin_size: f64, n: i32| -> (i32, i32) {
        if swap == 0 {
            (
                0,
                (((fixed_thresh - origin) / bin_size).ceil() as i32 - 1).clamp(0, n - 1),
            )
        } else {
            (
                (((fixed_thresh - origin) / bin_size).floor() as i32).clamp(0, n - 1),
                n - 1,
            )
        }
    };

    match dim {
        0 => {
            let (cx0, cx1) = coord_range(ox, bsx, nx);
            for cx in cx0..=cx1 {
                for cy in 0..ny {
                    for cz in 0..nz {
                        pack_cell(cx * ny * nz + cy * nz + cz);
                    }
                }
            }
        }
        1 => {
            let (cy0, cy1) = coord_range(oy, bsy, ny);
            for cx in 0..nx {
                for cy in cy0..=cy1 {
                    for cz in 0..nz {
                        pack_cell(cx * ny * nz + cy * nz + cz);
                    }
                }
            }
        }
        _ => {
            let (cz0, cz1) = coord_range(oz, bsz, nz);
            for cx in 0..nx {
                for cy in 0..ny {
                    for cz in cz0..=cz1 {
                        pack_cell(cx * ny * nz + cy * nz + cz);
                    }
                }
            }
        }
    }

    // Ghosts received in earlier swaps are outside sorted_local_cell but eligible for corner forwarding.
    for i in nlocal..params.scan.end {
        let pos_dim = atoms.pos_component(i, dim);
        let in_skin = if swap == 0 {
            pos_dim < fixed_thresh
        } else {
            pos_dim >= fixed_thresh
        };
        if in_skin {
            ParticleStore::new(atoms, registry)
                .pack_border(i, params.change_pos, params.vel_offset, send_buff)
                .expect("border packing found invalid particle columns");
            packed_indices.push(i);
        }
    }

    true
}

fn lower_bound_u32(values: &[u32], target: u32) -> usize {
    values.partition_point(|&v| v < target)
}

fn unpack_ghost_payload(atoms: &mut Atom, registry: &AtomDataRegistry, data: &[f64], count: usize) {
    ParticleStore::new(atoms, registry)
        .append_ghost_records(data, count)
        .expect("ghost exchange payload is malformed");
}

#[cfg(any(feature = "mpi_backend", test))]
fn unpack_exchanged(atoms: &mut Atom, registry: &AtomDataRegistry, data: &[f64], count: usize) {
    ParticleStore::new(atoms, registry)
        .append_migrant_records(data, count)
        .expect("exchange payload is malformed");
}

/// Count-first 2-message exchange (`[count, payload_len]`, then payload); returns received item count.
fn exchange_counted_payload(
    comm: &dyn CommBackend,
    to_proc: i32,
    from_proc: i32,
    send_count: usize,
    send_buff: &[f64],
    recv_buff: &mut Vec<f64>,
) -> usize {
    if to_proc != -1 && from_proc != -1 {
        let send_meta = [send_count as f64, send_buff.len() as f64];
        let mut recv_meta = [0.0f64; 2];
        comm.sendrecv_f64_into(to_proc, &send_meta, from_proc, &mut recv_meta);
        recv_buff.resize(recv_meta[1] as usize, 0.0);
        comm.sendrecv_f64_into(to_proc, send_buff, from_proc, recv_buff);
        recv_meta[0] as usize
    } else if to_proc != -1 {
        let send_meta = [send_count as f64, send_buff.len() as f64];
        comm.send_f64(to_proc, &send_meta);
        comm.send_f64(to_proc, send_buff);
        0
    } else if from_proc != -1 {
        let mut recv_meta = [0.0f64; 2];
        comm.sendrecv_batch_f64_into(&mut [SendRecvOp {
            dest: -1,
            send_buf: &[],
            source: from_proc,
            recv_buf: &mut recv_meta,
        }]);
        recv_buff.resize(recv_meta[1] as usize, 0.0);
        comm.sendrecv_batch_f64_into(&mut [SendRecvOp {
            dest: -1,
            send_buf: &[],
            source: from_proc,
            recv_buf: recv_buff,
        }]);
        recv_meta[0] as usize
    } else {
        0
    }
}

// ── Forward comm (lightweight ghost position update) ─────────────────────────

/// Per-atom stride in forward_comm: pos(3) + vel(3) = 6 f64s (base fields only).
const FORWARD_PACK_SIZE: usize = 6;

fn unpack_forward(
    msg: &[f64],
    atoms: &mut Atom,
    registry: &AtomDataRegistry,
    recv_start: usize,
    recv_count: usize,
    extra_per_atom: usize,
) {
    let stride = FORWARD_PACK_SIZE + extra_per_atom;
    for k in 0..recv_count {
        let base = k * stride;
        atoms.pos[recv_start + k] = [
            msg[base] as Real,
            msg[base + 1] as Real,
            msg[base + 2] as Real,
        ];
        atoms.vel[recv_start + k] = [
            msg[base + 3] as Real,
            msg[base + 4] as Real,
            msg[base + 5] as Real,
        ];
        if extra_per_atom > 0 {
            registry.unpack_forward_all(recv_start + k, &msg[base + FORWARD_PACK_SIZE..]);
        }
    }
}

fn unpack_forward_f32(
    base_msg: &[f32],
    extra_msg: &[f64],
    atoms: &mut Atom,
    registry: &AtomDataRegistry,
    recv_start: usize,
    recv_count: usize,
    extra_per_atom: usize,
) {
    for k in 0..recv_count {
        let base = k * FORWARD_PACK_SIZE;
        atoms.pos[recv_start + k] = [
            base_msg[base] as Real,
            base_msg[base + 1] as Real,
            base_msg[base + 2] as Real,
        ];
        atoms.vel[recv_start + k] = [
            base_msg[base + 3] as Real,
            base_msg[base + 4] as Real,
            base_msg[base + 5] as Real,
        ];
        if extra_per_atom > 0 {
            let extra_base = k * extra_per_atom;
            registry.unpack_forward_all(
                recv_start + k,
                &extra_msg[extra_base..extra_base + extra_per_atom],
            );
        }
    }
}

// Keep swap.periodic_offset fixed between rebuilds; recomputing it if an atom
// drifts across PBC would jump the ghost by a full box length and break contacts.
fn pack_forward_into(
    swap: &SwapData,
    buf: &mut Vec<f64>,
    atoms: &Atom,
    registry: &AtomDataRegistry,
) {
    let offset = swap.periodic_offset;
    let voff = swap.vel_offset;
    for &idx in &swap.send_indices {
        let base = [
            to_f64(atoms.pos[idx][0]) + offset[0],
            to_f64(atoms.pos[idx][1]) + offset[1],
            to_f64(atoms.pos[idx][2]) + offset[2],
            to_f64(atoms.vel[idx][0]) + voff[0],
            to_f64(atoms.vel[idx][1]) + voff[1],
            to_f64(atoms.vel[idx][2]) + voff[2],
        ];
        buf.extend_from_slice(&base);
        registry.pack_forward_all(idx, buf);
    }
}

fn pack_forward_base_f32_into(swap: &SwapData, buf: &mut Vec<f32>, atoms: &Atom) {
    let offset = swap.periodic_offset;
    let voff = swap.vel_offset;
    for &idx in &swap.send_indices {
        buf.push((to_f64(atoms.pos[idx][0]) + offset[0]) as f32);
        buf.push((to_f64(atoms.pos[idx][1]) + offset[1]) as f32);
        buf.push((to_f64(atoms.pos[idx][2]) + offset[2]) as f32);
        buf.push((to_f64(atoms.vel[idx][0]) + voff[0]) as f32);
        buf.push((to_f64(atoms.vel[idx][1]) + voff[1]) as f32);
        buf.push((to_f64(atoms.vel[idx][2]) + voff[2]) as f32);
    }
}

fn pack_forward_extra_into(swap: &SwapData, buf: &mut Vec<f64>, registry: &AtomDataRegistry) {
    for &idx in &swap.send_indices {
        registry.pack_forward_all(idx, buf);
    }
}

fn forward_prepare_swap<'s>(
    swap: &SwapData,
    scratch: &'s mut SwapScratch,
    atoms: &mut Atom,
    registry: &AtomDataRegistry,
    rank: i32,
    stride: usize,
    extra: usize,
) -> Option<SendRecvOp<'s>> {
    let buf = &mut scratch.send;
    buf.clear();
    buf.reserve(swap.send_indices.len() * stride);
    pack_forward_into(swap, buf, atoms, registry);

    if swap.to_proc == rank {
        unpack_forward(
            &scratch.send,
            atoms,
            registry,
            swap.recv_start,
            swap.recv_count,
            extra,
        );
        return None;
    }

    let source = swap.from_proc;
    let recv_len = if source != -1 {
        swap.recv_count * stride
    } else {
        0
    };
    scratch.recv.resize(recv_len, 0.0);
    Some(SendRecvOp {
        dest: swap.to_proc,
        send_buf: &scratch.send,
        source,
        recv_buf: &mut scratch.recv,
    })
}

fn forward_comm_f32(
    atoms: &mut Atom,
    registry: &AtomDataRegistry,
    topo: &CommTopology,
    comm: &dyn CommBackend,
    pool: &mut Vec<SwapScratch>,
) {
    let rank = comm.rank();
    let extra = registry.forward_comm_size();
    let swaps = &topo.swap_data;
    if pool.len() < swaps.len() {
        pool.resize_with(swaps.len(), SwapScratch::default);
    }

    let mut r = 0;
    while r < swaps.len() {
        let end = (r + 2).min(swaps.len());

        if end == r + 2 && round_aggregatable(&swaps[r], &swaps[r + 1], rank) {
            let lo = &swaps[r];
            let hi = &swaps[r + 1];
            let scratch = &mut pool[r];

            scratch.send_f32.clear();
            scratch
                .send_f32
                .reserve((lo.send_indices.len() + hi.send_indices.len()) * FORWARD_PACK_SIZE);
            pack_forward_base_f32_into(lo, &mut scratch.send_f32, atoms);
            pack_forward_base_f32_into(hi, &mut scratch.send_f32, atoms);

            scratch.send_bridge.clear();
            scratch
                .send_bridge
                .extend(scratch.send_f32.iter().map(|&x| x as f64));
            scratch
                .recv_bridge
                .resize((lo.recv_count + hi.recv_count) * FORWARD_PACK_SIZE, 0.0);
            comm.sendrecv_f64_into(
                lo.to_proc,
                &scratch.send_bridge,
                lo.from_proc,
                &mut scratch.recv_bridge,
            );

            scratch.recv_f32.clear();
            scratch
                .recv_f32
                .extend(scratch.recv_bridge.iter().map(|&x| x as f32));

            if extra > 0 {
                scratch.send_extra.clear();
                scratch
                    .send_extra
                    .reserve((lo.send_indices.len() + hi.send_indices.len()) * extra);
                pack_forward_extra_into(lo, &mut scratch.send_extra, registry);
                pack_forward_extra_into(hi, &mut scratch.send_extra, registry);
                scratch
                    .recv_extra
                    .resize((lo.recv_count + hi.recv_count) * extra, 0.0);
                comm.sendrecv_f64_into(
                    lo.to_proc,
                    &scratch.send_extra,
                    lo.from_proc,
                    &mut scratch.recv_extra,
                );
            } else {
                scratch.recv_extra.clear();
            }

            let lo_base = lo.recv_count * FORWARD_PACK_SIZE;
            let lo_extra = lo.recv_count * extra;
            unpack_forward_f32(
                &scratch.recv_f32[..lo_base],
                &scratch.recv_extra[..lo_extra],
                atoms,
                registry,
                lo.recv_start,
                lo.recv_count,
                extra,
            );
            unpack_forward_f32(
                &scratch.recv_f32[lo_base..],
                &scratch.recv_extra[lo_extra..],
                atoms,
                registry,
                hi.recv_start,
                hi.recv_count,
                extra,
            );

            r = end;
            continue;
        }

        for (idx, swap) in swaps[r..end].iter().enumerate() {
            let idx = r + idx;
            let scratch = &mut pool[idx];
            scratch.send_f32.clear();
            scratch
                .send_f32
                .reserve(swap.send_indices.len() * FORWARD_PACK_SIZE);
            pack_forward_base_f32_into(swap, &mut scratch.send_f32, atoms);

            scratch.send_extra.clear();
            if extra > 0 {
                scratch.send_extra.reserve(swap.send_indices.len() * extra);
                pack_forward_extra_into(swap, &mut scratch.send_extra, registry);
            }

            if swap.to_proc == rank {
                unpack_forward_f32(
                    &scratch.send_f32,
                    &scratch.send_extra,
                    atoms,
                    registry,
                    swap.recv_start,
                    swap.recv_count,
                    extra,
                );
                continue;
            }

            let recv_base_len = if swap.from_proc != -1 {
                swap.recv_count * FORWARD_PACK_SIZE
            } else {
                0
            };
            scratch.send_bridge.clear();
            scratch
                .send_bridge
                .extend(scratch.send_f32.iter().map(|&x| x as f64));
            scratch.recv_bridge.resize(recv_base_len, 0.0);
            comm.sendrecv_batch_f64_into(&mut [SendRecvOp {
                dest: swap.to_proc,
                send_buf: &scratch.send_bridge,
                source: swap.from_proc,
                recv_buf: &mut scratch.recv_bridge,
            }]);

            if extra > 0 {
                let recv_extra_len = if swap.from_proc != -1 {
                    swap.recv_count * extra
                } else {
                    0
                };
                scratch.recv_extra.resize(recv_extra_len, 0.0);
                comm.sendrecv_batch_f64_into(&mut [SendRecvOp {
                    dest: swap.to_proc,
                    send_buf: &scratch.send_extra,
                    source: swap.from_proc,
                    recv_buf: &mut scratch.recv_extra,
                }]);
            } else {
                scratch.recv_extra.clear();
            }

            if swap.from_proc != -1 {
                scratch.recv_f32.clear();
                scratch
                    .recv_f32
                    .extend(scratch.recv_bridge.iter().map(|&x| x as f32));
                unpack_forward_f32(
                    &scratch.recv_f32,
                    &scratch.recv_extra,
                    atoms,
                    registry,
                    swap.recv_start,
                    swap.recv_count,
                    extra,
                );
            }
        }
        r = end;
    }
}

// True when both swaps of a round target the same non-self neighbor (periodic 2-rank case).
fn round_aggregatable(lo: &SwapData, hi: &SwapData, rank: i32) -> bool {
    lo.to_proc != rank
        && lo.from_proc != rank
        && lo.to_proc != -1
        && lo.from_proc != -1
        && lo.to_proc == hi.to_proc
        && lo.from_proc == hi.from_proc
}

// Rounds stay ordered for multi-hop corner forwarding; the two swaps within a round overlap.
fn forward_comm(
    atoms: &mut Atom,
    registry: &AtomDataRegistry,
    topo: &CommTopology,
    comm: &dyn CommBackend,
    pool: &mut Vec<SwapScratch>,
) {
    let rank = comm.rank();
    let extra = registry.forward_comm_size();
    let stride = FORWARD_PACK_SIZE + extra;
    let swaps = &topo.swap_data;
    if pool.len() < swaps.len() {
        pool.resize_with(swaps.len(), SwapScratch::default);
    }

    let mut r = 0;
    while r < swaps.len() {
        let end = (r + 2).min(swaps.len());

        if end == r + 2 && round_aggregatable(&swaps[r], &swaps[r + 1], rank) {
            let lo = &swaps[r];
            let hi = &swaps[r + 1];
            let lo_rc = lo.recv_count;
            let hi_rc = hi.recv_count;
            {
                let scratch = &mut pool[r];
                scratch.send.clear();
                scratch
                    .send
                    .reserve((lo.send_indices.len() + hi.send_indices.len()) * stride);
                pack_forward_into(lo, &mut scratch.send, atoms, registry);
                pack_forward_into(hi, &mut scratch.send, atoms, registry);
                scratch.recv.resize((lo_rc + hi_rc) * stride, 0.0);
                comm.sendrecv_f64_into(lo.to_proc, &scratch.send, lo.from_proc, &mut scratch.recv);
            }
            let recv = &pool[r].recv;
            unpack_forward(
                &recv[..lo_rc * stride],
                atoms,
                registry,
                lo.recv_start,
                lo_rc,
                extra,
            );
            unpack_forward(
                &recv[lo_rc * stride..],
                atoms,
                registry,
                hi.recv_start,
                hi_rc,
                extra,
            );
            r = end;
            continue;
        }

        let mut jobs: [usize; 2] = [0, 0];
        let mut njobs = 0;
        {
            let round = &mut pool[r..end];
            let (first, rest) = round.split_first_mut().unwrap();
            let mut ops: Vec<SendRecvOp> = Vec::with_capacity(2);
            if let Some(op) =
                forward_prepare_swap(&swaps[r], first, atoms, registry, rank, stride, extra)
            {
                ops.push(op);
                jobs[njobs] = r;
                njobs += 1;
            }
            if end > r + 1 {
                if let Some(op) = forward_prepare_swap(
                    &swaps[r + 1],
                    &mut rest[0],
                    atoms,
                    registry,
                    rank,
                    stride,
                    extra,
                ) {
                    ops.push(op);
                    jobs[njobs] = r + 1;
                    njobs += 1;
                }
            }
            if !ops.is_empty() {
                comm.sendrecv_batch_f64_into(&mut ops);
            }
        }

        for &j in &jobs[..njobs] {
            let swap = &swaps[j];
            if swap.from_proc != -1 {
                unpack_forward(
                    &pool[j].recv,
                    atoms,
                    registry,
                    swap.recv_start,
                    swap.recv_count,
                    extra,
                );
            }
        }
        r = end;
    }
}

/// Update ghost positions and velocities from saved border sendlists without a full rebuild.
pub fn forward_comm_borders(
    comm: Res<CommResource>,
    config: Res<CommConfig>,
    topo: Res<CommTopology>,
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    mut buffers: ResMut<CommBuffers>,
) {
    debug_assert_particle_invariant(&atoms, &registry, "forward ghost communication (entry)");
    let mut pool = std::mem::take(&mut buffers.forward_scratch);
    match config.forward_precision {
        ForwardCommPrecision::F64 => forward_comm(&mut atoms, &registry, &topo, &**comm, &mut pool),
        ForwardCommPrecision::F32 => {
            forward_comm_f32(&mut atoms, &registry, &topo, &**comm, &mut pool)
        }
    }
    buffers.forward_scratch = pool;
    debug_assert_particle_invariant(&atoms, &registry, "forward ghost communication (exit)");
}

/// Run forward ghost communication while executing `overlap(atoms)` during the first MPI round.
///
/// Always invokes `overlap` exactly once, even when no MPI swaps are posted.
pub fn forward_comm_overlap(
    atoms: &mut Atom,
    registry: &AtomDataRegistry,
    topo: &CommTopology,
    comm: &dyn CommBackend,
    pool: &mut Vec<SwapScratch>,
    overlap: &mut dyn FnMut(&mut Atom),
) {
    let rank = comm.rank();
    let extra = registry.forward_comm_size();
    let stride = FORWARD_PACK_SIZE + extra;
    let swaps = &topo.swap_data;
    if pool.len() < swaps.len() {
        pool.resize_with(swaps.len(), SwapScratch::default);
    }

    let mut overlap_done = false;
    let mut r = 0;
    while r < swaps.len() {
        let end = (r + 2).min(swaps.len());
        let mut jobs: [usize; 2] = [0, 0];
        let mut njobs = 0;
        {
            let round = &mut pool[r..end];
            let (first, rest) = round.split_first_mut().unwrap();
            let mut ops: Vec<SendRecvOp> = Vec::with_capacity(2);
            if let Some(op) =
                forward_prepare_swap(&swaps[r], first, atoms, registry, rank, stride, extra)
            {
                ops.push(op);
                jobs[njobs] = r;
                njobs += 1;
            }
            if end > r + 1 {
                if let Some(op) = forward_prepare_swap(
                    &swaps[r + 1],
                    &mut rest[0],
                    atoms,
                    registry,
                    rank,
                    stride,
                    extra,
                ) {
                    ops.push(op);
                    jobs[njobs] = r + 1;
                    njobs += 1;
                }
            }
            if !ops.is_empty() {
                if overlap_done {
                    comm.sendrecv_batch_f64_into(&mut ops);
                } else {
                    let mut wrapped = || overlap(atoms);
                    comm.sendrecv_batch_overlap_f64_into(&mut ops, &mut wrapped);
                    overlap_done = true;
                }
            }
        }
        for &j in &jobs[..njobs] {
            let swap = &swaps[j];
            if swap.from_proc != -1 {
                unpack_forward(
                    &pool[j].recv,
                    atoms,
                    registry,
                    swap.recv_start,
                    swap.recv_count,
                    extra,
                );
            }
        }
        r = end;
    }

    if !overlap_done {
        overlap(atoms);
    }
}

/// Rebuild ghost atoms by packing near-boundary atoms and exchanging them with neighbors.
///
/// The halo is `Domain::ghost_cutoff` deep, or deeper if local atoms outside their sub-domain need it.
pub fn borders(
    comm: Res<CommResource>,
    mut topo: ResMut<CommTopology>,
    mut atoms: ResMut<Atom>,
    domain: Res<Domain>,
    neighbor: Option<Res<Neighbor>>,
    registry: Res<AtomDataRegistry>,
    mut buffers: ResMut<CommBuffers>,
) {
    debug_assert_particle_invariant(&atoms, &registry, "ghost rebuild (entry)");
    let mut send_buff = std::mem::take(&mut buffers.border_send_buff);
    let mut recv_buff = std::mem::take(&mut buffers.border_recv_buff);

    ParticleStore::new(&mut atoms, &registry)
        .begin_ghost_rebuild()
        .expect("borders found misaligned particle columns");

    // Both ranks of a pair must see it, although each atom may lie outside its sub-domain.
    let pair_cutoff = neighbor.as_ref().map_or(0.0, |n| n.cached_max_cutoff);
    let excursion = if pair_cutoff > 0.0 {
        max_excursion(&atoms, &domain, &topo, &**comm)
    } else {
        0.0
    };
    let halo = domain.ghost_cutoff.max(pair_cutoff + excursion);
    let hop_span = domain.ghost_cutoff.max(pair_cutoff + 2.0 * excursion);

    if topo.maxneed == [0, 0, 0] || hop_span > domain.ghost_cutoff {
        let known = topo.maxneed;
        for (dim, &sub_len) in domain.sub_length.iter().enumerate() {
            let hops = (border_reach(&domain, dim, hop_span) / sub_len)
                .ceil()
                .max(1.0);
            // Widths can differ in the last bit; every rank must post the same swaps.
            topo.maxneed[dim] = known[dim].max(-comm.all_reduce_min_f64(-hops) as i32);
        }
        if comm.rank() == 0 {
            for dim in 0..3 {
                if topo.maxneed[dim] > known[dim].max(1) {
                    let dim_name = ["x", "y", "z"][dim];
                    println!(
                        "Comm: multi-hop ghost communication in dim {}: need={}",
                        dim_name, topo.maxneed[dim]
                    );
                }
            }
        }
    }

    let mut swap_idx = 0usize;
    let rank = comm.rank();

    for dim in 0..3 {
        // Per direction, the next hop relays only what the previous one received: rescanning
        // earlier rows would duplicate ghosts and send them back to their origin.
        let mut scan = [0..atoms.len(), 0..atoms.len()];
        for _need in 0..topo.maxneed[dim] {
            for (swap, scan) in scan.iter_mut().enumerate() {
                let to_proc = topo.swap_directions[swap][dim];
                let from_proc = topo.swap_directions[(swap + 1) % 2][dim];
                let po = topo.periodic_swap[swap][dim];
                send_buff.clear();

                let pbc_shift = match dim {
                    0 => [po * domain.size[0], 0.0, 0.0],
                    1 => [po * domain.tilt[0], po * domain.size[1], 0.0],
                    _ => [
                        po * domain.tilt[1],
                        po * domain.tilt[2],
                        po * domain.size[2],
                    ],
                };
                let vel_shift = if dim == 1 {
                    [
                        po * domain.boundary_vel[0],
                        po * domain.boundary_vel[1],
                        po * domain.boundary_vel[2],
                    ]
                } else {
                    [0.0; 3]
                };

                if swap_idx == topo.swap_data.len() {
                    topo.swap_data.push(SwapData {
                        send_indices: Vec::new(),
                        recv_start: 0,
                        recv_count: 0,
                        to_proc: -1,
                        from_proc: -1,
                        periodic_offset: [0.0; 3],
                        vel_offset: [0.0; 3],
                    });
                }
                let mut packed_indices = std::mem::take(&mut topo.swap_data[swap_idx].send_indices);

                let params = BorderSwap {
                    dim,
                    swap,
                    change_pos: pbc_shift,
                    vel_offset: vel_shift,
                    reach: halo,
                    scan: scan.clone(),
                };
                let count = pack_border_atoms(
                    &mut atoms,
                    &registry,
                    neighbor.as_deref(),
                    &params,
                    &domain,
                    &mut send_buff,
                    &mut packed_indices,
                );
                let swap_recv_start = atoms.len();
                let swap_recv_count = if to_proc == rank {
                    unpack_ghost_payload(&mut atoms, &registry, &send_buff, count as usize);
                    count as usize
                } else {
                    let recv_count = exchange_counted_payload(
                        &**comm,
                        to_proc,
                        from_proc,
                        count as usize,
                        &send_buff,
                        &mut recv_buff,
                    );
                    if from_proc != -1 {
                        unpack_ghost_payload(&mut atoms, &registry, &recv_buff, recv_count);
                    }
                    recv_count
                };

                let entry = &mut topo.swap_data[swap_idx];
                entry.send_indices = packed_indices;
                entry.recv_start = swap_recv_start;
                entry.recv_count = swap_recv_count;
                entry.to_proc = to_proc;
                entry.from_proc = from_proc;
                entry.periodic_offset = pbc_shift;
                entry.vel_offset = vel_shift;
                *scan = swap_recv_start..swap_recv_start + swap_recv_count;
                swap_idx += 1;
            }
        }
    }
    topo.swap_data.truncate(swap_idx);

    buffers.border_send_buff = send_buff;
    buffers.border_recv_buff = recv_buff;
    debug_assert_particle_invariant(&atoms, &registry, "ghost rebuild (exit)");
}

fn reverse_accumulate(
    swap: &SwapData,
    recv: &[f64],
    atoms: &mut Atom,
    registry: &AtomDataRegistry,
    per_atom: usize,
) {
    for (k, &origin) in swap.send_indices.iter().enumerate() {
        let base = k * per_atom;
        atoms.force[origin][0] += recv[base] as Accum;
        atoms.force[origin][1] += recv[base + 1] as Accum;
        atoms.force[origin][2] += recv[base + 2] as Accum;
        if per_atom > 3 {
            registry.unpack_reverse_all(origin, &recv[base + 3..]);
        }
    }
}

fn pack_reverse_into(
    swap: &SwapData,
    buf: &mut Vec<f64>,
    atoms: &Atom,
    registry: &AtomDataRegistry,
) {
    for i in swap.recv_start..(swap.recv_start + swap.recv_count) {
        debug_assert!(
            atoms.is_ghost[i],
            "reverse_send_force: atom {} is not ghost",
            i
        );
        buf.push(to_f64(atoms.force[i][0]));
        buf.push(to_f64(atoms.force[i][1]));
        buf.push(to_f64(atoms.force[i][2]));
        registry.pack_reverse_all(i, buf);
    }
}

fn reverse_prepare_swap<'s>(
    swap: &SwapData,
    scratch: &'s mut SwapScratch,
    atoms: &mut Atom,
    registry: &AtomDataRegistry,
    rank: i32,
    per_atom: usize,
) -> Option<SendRecvOp<'s>> {
    let buf = &mut scratch.send;
    buf.clear();
    buf.reserve(swap.recv_count * per_atom);
    pack_reverse_into(swap, buf, atoms, registry);

    if swap.from_proc == rank {
        let send = std::mem::take(&mut scratch.send);
        reverse_accumulate(swap, &send, atoms, registry, per_atom);
        scratch.send = send;
        return None;
    }

    let source = swap.to_proc;
    let recv_len = if source != -1 {
        swap.send_indices.len() * per_atom
    } else {
        0
    };
    scratch.recv.resize(recv_len, 0.0);
    Some(SendRecvOp {
        dest: swap.from_proc,
        send_buf: &scratch.send,
        source,
        recv_buf: &mut scratch.recv,
    })
}

/// Accumulate ghost forces back onto their owner atoms in reverse swap order.
pub fn reverse_send_force(
    comm: Res<CommResource>,
    topo: Res<CommTopology>,
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    mut buffers: ResMut<CommBuffers>,
) {
    let mut pool = std::mem::take(&mut buffers.reverse_scratch);
    reverse_send_force_impl(&**comm, &topo, &mut atoms, &registry, &mut pool);
    buffers.reverse_scratch = pool;
}

fn reverse_send_force_impl(
    comm: &dyn CommBackend,
    topo: &CommTopology,
    atoms: &mut Atom,
    registry: &AtomDataRegistry,
    pool: &mut Vec<SwapScratch>,
) {
    let rank = comm.rank();
    let per_atom = 3 + registry.reverse_comm_size();

    let swaps = &topo.swap_data;
    if pool.len() < swaps.len() {
        pool.resize_with(swaps.len(), SwapScratch::default);
    }

    // Visit rounds in reverse so intermediate ranks accumulate multi-hop ghost forces first.
    let mut end = swaps.len();
    while end > 0 {
        let start = end.saturating_sub(2);

        if start + 2 == end && round_aggregatable(&swaps[start], &swaps[start + 1], rank) {
            let lo = &swaps[start];
            let hi = &swaps[start + 1];
            {
                let scratch = &mut pool[start];
                scratch.send.clear();
                scratch
                    .send
                    .reserve((lo.recv_count + hi.recv_count) * per_atom);
                pack_reverse_into(lo, &mut scratch.send, atoms, registry);
                pack_reverse_into(hi, &mut scratch.send, atoms, registry);
                let recv_len = (lo.send_indices.len() + hi.send_indices.len()) * per_atom;
                scratch.recv.resize(recv_len, 0.0);
                comm.sendrecv_f64_into(lo.from_proc, &scratch.send, lo.to_proc, &mut scratch.recv);
            }
            let lo_split = lo.send_indices.len() * per_atom;
            reverse_accumulate(lo, &pool[start].recv[..lo_split], atoms, registry, per_atom);
            reverse_accumulate(hi, &pool[start].recv[lo_split..], atoms, registry, per_atom);
            end = start;
            continue;
        }

        let mut jobs: [usize; 2] = [0, 0];
        let mut njobs = 0;
        {
            let round = &mut pool[start..end];
            let (first, rest) = round.split_first_mut().unwrap();
            let mut ops: Vec<SendRecvOp> = Vec::with_capacity(2);
            if let Some(op) =
                reverse_prepare_swap(&swaps[start], first, atoms, registry, rank, per_atom)
            {
                ops.push(op);
                jobs[njobs] = start;
                njobs += 1;
            }
            if end > start + 1 {
                if let Some(op) = reverse_prepare_swap(
                    &swaps[start + 1],
                    &mut rest[0],
                    atoms,
                    registry,
                    rank,
                    per_atom,
                ) {
                    ops.push(op);
                    jobs[njobs] = start + 1;
                    njobs += 1;
                }
            }
            if !ops.is_empty() {
                comm.sendrecv_batch_f64_into(&mut ops);
            }
        }

        for &j in &jobs[..njobs] {
            let swap = &swaps[j];
            if swap.to_proc != -1 {
                reverse_accumulate(swap, &pool[j].recv, atoms, registry, per_atom);
            }
        }
        end = start;
    }
}

#[cfg(any(feature = "mpi_backend", test))]
fn exchange_same_neighbor(
    comm: &dyn CommBackend,
    peer: i32,
    atoms: &mut Atom,
    registry: &AtomDataRegistry,
    lo: (&[f64], usize),
    hi: (&[f64], usize),
    scratch: (&mut Vec<f64>, &mut Vec<f64>),
) {
    let (lo_buf, lo_count) = lo;
    let (hi_buf, hi_count) = hi;
    let (aggregate, recv_buff) = scratch;

    let send_meta = [
        lo_count as f64,
        lo_buf.len() as f64,
        hi_count as f64,
        hi_buf.len() as f64,
    ];
    let mut recv_meta = [0.0f64; 4];
    comm.sendrecv_f64_into(peer, &send_meta, peer, &mut recv_meta);

    aggregate.clear();
    aggregate.reserve(lo_buf.len() + hi_buf.len());
    aggregate.extend_from_slice(lo_buf);
    aggregate.extend_from_slice(hi_buf);

    let recv_lo_len = recv_meta[1] as usize;
    let recv_hi_len = recv_meta[3] as usize;
    recv_buff.resize(recv_lo_len + recv_hi_len, 0.0);
    comm.sendrecv_f64_into(peer, aggregate, peer, recv_buff);
    unpack_exchanged(
        atoms,
        registry,
        &recv_buff[..recv_lo_len],
        recv_meta[0] as usize,
    );
    unpack_exchanged(
        atoms,
        registry,
        &recv_buff[recv_lo_len..],
        recv_meta[2] as usize,
    );
}

/// The way on which [`exchange`] sends a particle along an axis with `ranks` ranks: to the lower
/// (-1) or upper (1) neighbor of the rank that owns `[sub_lo, sub_hi)`, or 0 if it stays.
#[cfg(feature = "mpi_backend")]
fn direction(
    coord: f64,
    [sub_lo, sub_hi]: [f64; 2],
    box_size: f64,
    periodic: bool,
    ranks: usize,
) -> i32 {
    let direction = classify(coord, sub_lo, sub_hi, box_size, periodic);
    // With two ranks both faces lead to the same rank.
    if periodic && ranks > 2 && direction != 0 {
        nearer_face(coord, sub_lo, sub_hi, box_size)
    } else {
        direction
    }
}

/// Return -1 for a lower neighbor, 1 for an upper neighbor, or 0 for local ownership.
///
/// On a periodic axis, this takes the nearest image of the lower border first, which is wrong beyond
/// the upper border of a subdomain that is about half as long as the box; see [`nearer_face`].
#[cfg(any(feature = "mpi_backend", test))]
fn classify(coord: f64, sub_lo: f64, sub_hi: f64, box_size: f64, periodic: bool) -> i32 {
    // Sent on, a NaN would vanish at a fixed end or circle on a periodic axis.
    if coord.is_nan() {
        return 0;
    }
    // On two ranks the opposite face can round past half a box at an owned border.
    if sub_lo <= coord && coord < sub_hi {
        return 0;
    }

    let half = 0.5 * box_size;
    let min_image = |delta: f64| {
        if periodic && delta > half {
            delta - box_size
        } else if periodic && delta < -half {
            delta + box_size
        } else {
            delta
        }
    };
    let disp_lo = min_image(coord - sub_lo);
    let disp_hi = min_image(coord - sub_hi);
    if disp_lo < 0.0 {
        return -1;
    }
    if disp_hi >= 0.0 {
        return 1;
    }
    // A wrapped crossing can round to zero displacement at the lower face.
    if disp_lo.abs() <= disp_hi.abs() {
        -1
    } else {
        1
    }
}

/// The way to the nearer border of a subdomain, for a coordinate outside it on a periodic axis.
#[cfg(feature = "mpi_backend")]
fn nearer_face(coord: f64, sub_lo: f64, sub_hi: f64, box_size: f64) -> i32 {
    let below = coord < sub_lo;
    let distance = if below {
        sub_lo - coord
    } else {
        coord - sub_hi
    };
    let other_way = box_size - (sub_hi - sub_lo) - distance;
    if below == (distance <= other_way) {
        -1
    } else {
        1
    }
}

#[cfg(feature = "mpi_backend")]
/// Migrate local atoms that crossed a sub-domain boundary to their new owning rank.
///
/// Panics if any atom remains outside this rank's sub-domain after one hop per dimension.
pub fn exchange(
    comm: Res<CommResource>,
    topo: Res<CommTopology>,
    mut atoms: ResMut<Atom>,
    domain: Res<Domain>,
    registry: Res<AtomDataRegistry>,
    mut buffers: ResMut<CommBuffers>,
) {
    debug_assert_particle_invariant(&atoms, &registry, "particle exchange (entry)");
    let decomp = comm.processor_decomposition();

    let mut atoms_buff = std::mem::take(&mut buffers.exchange_buffs);
    atoms_buff.resize_with(3, Vec::new);
    let mut recv_buff = std::mem::take(&mut buffers.border_recv_buff);

    for dim in 0..3usize {
        if decomp[dim] == 1 {
            continue;
        }

        let lo_proc = topo.swap_directions[0][dim];
        let hi_proc = topo.swap_directions[1][dim];

        atoms_buff[0].clear();
        atoms_buff[1].clear();
        let mut lo_count = 0usize;
        let mut hi_count = 0usize;

        let periodic = domain.periodic_flags()[dim];
        let triclinic = domain.triclinic;
        let box_size = if triclinic { 1.0 } else { domain.size[dim] };
        let (sub_lo, sub_hi) = if triclinic {
            (domain.sub_lamda_low[dim], domain.sub_lamda_high[dim])
        } else {
            (domain.sub_domain_low[dim], domain.sub_domain_high[dim])
        };
        for i in (0..atoms.nlocal as usize).rev() {
            let pr = atoms.pos[i];
            let pf = [to_f64(pr[0]), to_f64(pr[1]), to_f64(pr[2])];
            let coord = if triclinic {
                domain.x2lamda(pf)[dim]
            } else {
                pf[dim]
            };
            let ranks = decomp[dim] as usize;
            let direction = direction(coord, [sub_lo, sub_hi], box_size, periodic, ranks);
            if direction < 0 {
                lo_count += 1;
                ParticleStore::new(&mut atoms, &registry)
                    .pack_migrant(i, &mut atoms_buff[0])
                    .expect("exchange found invalid particle columns");
                ParticleStore::new(&mut atoms, &registry)
                    .swap_remove(i)
                    .expect("exchange found an invalid local particle index");
            } else if direction > 0 {
                hi_count += 1;
                ParticleStore::new(&mut atoms, &registry)
                    .pack_migrant(i, &mut atoms_buff[1])
                    .expect("exchange found invalid particle columns");
                ParticleStore::new(&mut atoms, &registry)
                    .swap_remove(i)
                    .expect("exchange found an invalid local particle index");
            }
        }

        if lo_proc != -1 && lo_proc == hi_proc {
            let (lo_hi, aggregate) = atoms_buff.split_at_mut(2);
            exchange_same_neighbor(
                &**comm,
                lo_proc,
                &mut atoms,
                &registry,
                (&lo_hi[0], lo_count),
                (&lo_hi[1], hi_count),
                (&mut aggregate[0], &mut recv_buff),
            );
            continue;
        }

        let recv_hi_count = exchange_counted_payload(
            &**comm,
            lo_proc,
            hi_proc,
            lo_count,
            &atoms_buff[0],
            &mut recv_buff,
        );
        if hi_proc != -1 {
            unpack_exchanged(&mut atoms, &registry, &recv_buff, recv_hi_count);
        }

        let recv_lo_count = exchange_counted_payload(
            &**comm,
            hi_proc,
            lo_proc,
            hi_count,
            &atoms_buff[1],
            &mut recv_buff,
        );
        if lo_proc != -1 {
            unpack_exchanged(&mut atoms, &registry, &recv_buff, recv_lo_count);
        }
    }

    buffers.exchange_buffs = atoms_buff;
    buffers.border_recv_buff = recv_buff;

    // Fail hard if single-hop migration left any local atom outside this rank's sub-domain.
    let mut lost = 0usize;
    for i in 0..atoms.nlocal as usize {
        let lam = if domain.triclinic {
            let pr = atoms.pos[i];
            Some(domain.x2lamda([to_f64(pr[0]), to_f64(pr[1]), to_f64(pr[2])]))
        } else {
            None
        };
        for dim in 0..3usize {
            if decomp[dim] == 1 {
                continue;
            }
            let (coord, lo, hi) = match lam {
                Some(l) => (
                    l[dim],
                    domain.sub_lamda_low[dim],
                    domain.sub_lamda_high[dim],
                ),
                None => (
                    to_f64(atoms.pos[i][dim]),
                    domain.sub_domain_low[dim],
                    domain.sub_domain_high[dim],
                ),
            };
            if coord < lo || coord >= hi {
                lost += 1;
                break;
            }
        }
    }
    if lost > 0 {
        panic!(
            "SOIL exchange left {lost} local atom(s) outside rank {}'s subdomain after one migration pass",
            comm.rank()
        );
    }
    debug_assert_particle_invariant(&atoms, &registry, "particle exchange (exit)");
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(all(test, feature = "precision-double", feature = "mpi_backend"))]
use crate as core_api;
#[cfg(all(test, feature = "precision-double", feature = "mpi_backend"))]
#[path = "../tests/support/border.rs"]
mod border;

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Default)]
    struct CountingComm {
        sendrecv_into_calls: AtomicUsize,
        batch_calls: AtomicUsize,
    }

    impl CountingComm {
        fn sendrecv_into_calls(&self) -> usize {
            self.sendrecv_into_calls.load(Ordering::SeqCst)
        }
    }

    impl CommBackend for CountingComm {
        fn rank(&self) -> i32 {
            0
        }
        fn size(&self) -> i32 {
            2
        }
        fn processor_decomposition(&self) -> [i32; 3] {
            [2, 1, 1]
        }
        fn processor_position(&self) -> [i32; 3] {
            [0, 0, 0]
        }
        fn set_processor_grid(&mut self, _decomp: [i32; 3], _position: [i32; 3]) {}
        fn all_reduce_sum_f64(&self, local: f64) -> f64 {
            local
        }
        fn all_reduce_min_f64(&self, local: f64) -> f64 {
            local
        }
        fn barrier(&self) {}
        fn send_f64(&self, _dest: i32, _buf: &[f64]) {
            unreachable!("CountingComm only supports sendrecv in comm aggregation tests");
        }
        fn recv_f64(&self, _source: i32) -> Vec<f64> {
            unreachable!("CountingComm only supports sendrecv in comm aggregation tests");
        }
        fn recv_f64_any(&self) -> Vec<f64> {
            unreachable!("CountingComm only supports sendrecv in comm aggregation tests");
        }
        fn sendrecv_f64(&self, _dest: i32, _send_buf: &[f64], _source: i32) -> Vec<f64> {
            unreachable!("CountingComm only supports sendrecv_f64_into in comm aggregation tests");
        }
        fn sendrecv_f64_into(
            &self,
            _dest: i32,
            send_buf: &[f64],
            _source: i32,
            recv_buf: &mut [f64],
        ) {
            self.sendrecv_into_calls.fetch_add(1, Ordering::SeqCst);
            assert_eq!(send_buf.len(), recv_buf.len());
            recv_buf.copy_from_slice(send_buf);
        }
        fn sendrecv_batch_f64_into(&self, ops: &mut [SendRecvOp<'_>]) {
            self.batch_calls.fetch_add(1, Ordering::SeqCst);
            for op in ops {
                assert_eq!(op.send_buf.len(), op.recv_buf.len());
                op.recv_buf.copy_from_slice(op.send_buf);
            }
        }
    }

    #[test]
    fn pos_to_rank_basic() {
        let decomp = [2, 2, 1];
        assert_eq!(pos_to_rank([0, 0, 0], decomp), 0);
        assert_eq!(pos_to_rank([0, 1, 0], decomp), 1);
        assert_eq!(pos_to_rank([1, 0, 0], decomp), 2);
        assert_eq!(pos_to_rank([1, 1, 0], decomp), 3);
    }

    #[test]
    fn pos_to_rank_3d() {
        let decomp = [2, 2, 2];
        assert_eq!(pos_to_rank([0, 0, 0], decomp), 0);
        assert_eq!(pos_to_rank([0, 0, 1], decomp), 1);
        assert_eq!(pos_to_rank([0, 1, 0], decomp), 2);
        assert_eq!(pos_to_rank([1, 0, 0], decomp), 4);
        assert_eq!(pos_to_rank([1, 1, 1], decomp), 7);
    }

    #[test]
    fn lower_bound_u32_finds_first_matching_cell() {
        let cells = [0, 0, 2, 2, 2, 5];
        assert_eq!(lower_bound_u32(&cells, 0), 0);
        assert_eq!(lower_bound_u32(&cells, 2), 2);
        assert_eq!(lower_bound_u32(&cells, 4), 5);
        assert_eq!(lower_bound_u32(&cells, 6), 6);
    }

    fn border_pack_fixture() -> (Atom, Domain, Neighbor, AtomDataRegistry) {
        let mut atoms = Atom::new();
        for (tag, x) in [0.2, 0.8, 1.3, 2.9, 3.8].into_iter().enumerate() {
            atoms.push_test_atom(tag as u32, [x, 0.5, 0.5], 0.25, 1.0);
        }
        atoms.push_test_atom(99, [0.4, 0.5, 0.5], 0.25, 1.0);
        atoms.nlocal = 5;
        atoms.nghost = 1;
        atoms.is_ghost[5] = true;

        let mut domain = Domain::new();
        domain.sub_domain_low = [0.0, 0.0, 0.0];
        domain.sub_domain_high = [4.0, 4.0, 4.0];
        domain.sub_length = [4.0, 4.0, 4.0];
        domain.ghost_cutoff = 1.0;

        let mut neighbor = Neighbor::new();
        neighbor.local_cells_valid = true;
        neighbor.sorted_local_cell = vec![0, 0, 1, 2, 3];
        neighbor.bin_count = [4, 1, 1];
        neighbor.bin_size = [1.0, 4.0, 4.0];
        neighbor.bin_origin = [0.0, 0.0, 0.0];
        neighbor.bin_total_cells = 4;

        (atoms, domain, neighbor, AtomDataRegistry::new())
    }

    #[test]
    fn binned_border_pack_matches_linear_scan_order() {
        let (mut linear_atoms, domain, _neighbor, registry) = border_pack_fixture();
        let mut linear_buff = Vec::new();
        let mut linear_indices = Vec::new();
        let params = BorderSwap {
            dim: 0,
            swap: 0,
            change_pos: [0.0; 3],
            vel_offset: [0.0; 3],
            reach: domain.ghost_cutoff,
            scan: 0..6,
        };
        pack_border_atoms(
            &mut linear_atoms,
            &registry,
            None,
            &params,
            &domain,
            &mut linear_buff,
            &mut linear_indices,
        );

        let (mut binned_atoms, domain, neighbor, registry) = border_pack_fixture();
        let mut binned_buff = Vec::new();
        let mut binned_indices = Vec::new();
        pack_border_atoms(
            &mut binned_atoms,
            &registry,
            Some(&neighbor),
            &params,
            &domain,
            &mut binned_buff,
            &mut binned_indices,
        );

        assert_eq!(binned_indices, linear_indices);
        assert_eq!(binned_buff, linear_buff);
    }

    #[test]
    fn exchange_classification_keeps_nan_local() {
        for periodic in [false, true] {
            for rank in 0..4 {
                let lo = 4.0 * f64::from(rank);
                assert_eq!(classify(f64::NAN, lo, lo + 4.0, 16.0, periodic), 0);
            }
        }
    }

    #[test]
    fn exchange_classification_periodic_wrap_4procs() {
        // Box [0,16), 4 ranks in this periodic dim → subdomain width 4.
        let box_size = 16.0;
        // Rank 0: [0,4). An atom that left at x<0 is PBC-wrapped to ≈15.9.
        // It must be routed LO (to the far-high-edge rank), not HI.
        assert_eq!(
            classify(15.9, 0.0, 4.0, box_size, true),
            -1,
            "wrapped low→ lo"
        );
        // A genuine forward migrant just past sub_high stays HI.
        assert_eq!(classify(4.1, 0.0, 4.0, box_size, true), 1, "forward → hi");
        // Interior atom stays local.
        assert_eq!(
            classify(2.0, 0.0, 4.0, box_size, true),
            0,
            "interior → local"
        );

        // Rank 3 (high edge): [12,16). An atom that left at x≥16 is wrapped to ≈0.1
        // and must be routed HI (to rank 0), not LO.
        assert_eq!(
            classify(0.1, 12.0, 16.0, box_size, true),
            1,
            "wrapped high → hi"
        );
        // Backward migrant just below sub_low stays LO.
        assert_eq!(
            classify(11.9, 12.0, 16.0, box_size, true),
            -1,
            "backward → lo"
        );
    }

    #[test]
    fn exchange_classification_nonperiodic() {
        // Non-periodic dim: plain comparison, no wrap.
        let box_size = 16.0;
        assert_eq!(classify(4.1, 0.0, 4.0, box_size, false), 1);
        assert_eq!(classify(-0.1, 0.0, 4.0, box_size, false), -1);
        assert_eq!(classify(2.0, 0.0, 4.0, box_size, false), 0);
    }

    #[test]
    fn swap_data_records_correct_info() {
        let swap = SwapData {
            send_indices: vec![0, 3, 7],
            recv_start: 100,
            recv_count: 5,
            to_proc: 1,
            from_proc: 2,
            periodic_offset: [10.0, 0.0, 0.0],
            vel_offset: [0.0, 0.0, 0.0],
        };
        assert_eq!(swap.send_indices.len(), 3);
        assert_eq!(swap.recv_start, 100);
        assert_eq!(swap.recv_count, 5);
        assert_eq!(swap.to_proc, 1);
        assert_eq!(swap.from_proc, 2);
    }

    fn same_neighbor_round_fixture() -> (Atom, CommTopology, AtomDataRegistry) {
        let mut atoms = Atom::new();
        atoms.push_test_atom(0, [1.0, 0.0, 0.0], 0.5, 1.0);
        atoms.push_test_atom(1, [2.0, 0.0, 0.0], 0.5, 1.0);
        atoms.push_test_atom(2, [0.0, 0.0, 0.0], 0.5, 1.0);
        atoms.push_test_atom(3, [0.0, 0.0, 0.0], 0.5, 1.0);
        atoms.vel[0] = [0.1, 0.2, 0.3];
        atoms.vel[1] = [0.4, 0.5, 0.6];
        atoms.nlocal = 2;
        atoms.nghost = 2;
        atoms.is_ghost[2] = true;
        atoms.is_ghost[3] = true;

        let topo = CommTopology {
            swap_directions: [[1, -1, -1], [1, -1, -1]],
            periodic_swap: [[0.0; 3], [0.0; 3]],
            swap_data: vec![
                SwapData {
                    send_indices: vec![0],
                    recv_start: 2,
                    recv_count: 1,
                    to_proc: 1,
                    from_proc: 1,
                    periodic_offset: [10.0, 0.0, 0.0],
                    vel_offset: [0.0; 3],
                },
                SwapData {
                    send_indices: vec![1],
                    recv_start: 3,
                    recv_count: 1,
                    to_proc: 1,
                    from_proc: 1,
                    periodic_offset: [20.0, 0.0, 0.0],
                    vel_offset: [0.0; 3],
                },
            ],
            maxneed: [1, 0, 0],
        };

        (atoms, topo, AtomDataRegistry::new())
    }

    #[test]
    fn forward_comm_aggregates_same_neighbor_round() {
        let (mut atoms, topo, registry) = same_neighbor_round_fixture();
        let comm = CountingComm::default();
        let mut pool = Vec::new();

        forward_comm(&mut atoms, &registry, &topo, &comm, &mut pool);

        assert_eq!(
            comm.sendrecv_into_calls(),
            1,
            "two same-neighbor swaps use one message"
        );
        assert_eq!(atoms.pos[2], [11.0 as Real, 0.0, 0.0]);
        assert_eq!(atoms.pos[3], [22.0 as Real, 0.0, 0.0]);
        assert_eq!(atoms.vel[2], [0.1 as Real, 0.2 as Real, 0.3 as Real]);
        assert_eq!(atoms.vel[3], [0.4 as Real, 0.5 as Real, 0.6 as Real]);
    }

    #[test]
    fn reverse_comm_aggregates_same_neighbor_round() {
        let (mut atoms, topo, registry) = same_neighbor_round_fixture();
        atoms.force[2] = [1.0 as Accum, 2.0 as Accum, 3.0 as Accum];
        atoms.force[3] = [4.0 as Accum, 5.0 as Accum, 6.0 as Accum];
        let comm = CountingComm::default();
        let mut pool = Vec::new();

        reverse_send_force_impl(&comm, &topo, &mut atoms, &registry, &mut pool);

        assert_eq!(
            comm.sendrecv_into_calls(),
            1,
            "two same-neighbor reverse swaps use one message"
        );
        assert_eq!(atoms.force[0], [1.0 as Accum, 2.0 as Accum, 3.0 as Accum]);
        assert_eq!(atoms.force[1], [4.0 as Accum, 5.0 as Accum, 6.0 as Accum]);
    }

    #[test]
    fn exchange_aggregates_same_neighbor_meta_and_payload() {
        let registry = AtomDataRegistry::new();
        let mut source = Atom::new();
        source.push_test_atom(10, [0.1, 0.0, 0.0], 0.5, 1.0);
        source.push_test_atom(20, [0.9, 0.0, 0.0], 0.5, 1.0);
        source.nlocal = 2;

        let mut lo = Vec::new();
        let mut hi = Vec::new();
        ParticleStore::new(&mut source, &registry)
            .pack_migrant(0, &mut lo)
            .unwrap();
        ParticleStore::new(&mut source, &registry)
            .pack_migrant(1, &mut hi)
            .unwrap();

        let mut atoms = Atom::new();
        let comm = CountingComm::default();
        let mut aggregate = Vec::new();
        let mut recv = Vec::new();
        exchange_same_neighbor(
            &comm,
            1,
            &mut atoms,
            &registry,
            (&lo, 1),
            (&hi, 1),
            (&mut aggregate, &mut recv),
        );

        assert_eq!(
            comm.sendrecv_into_calls(),
            2,
            "same-neighbor exchange uses one meta message and one payload message"
        );
        assert_eq!(atoms.len(), 2);
        assert_eq!(
            atoms.tag,
            vec![10, 20],
            "lo payload is unpacked before hi payload, matching the old path"
        );
    }

    fn overlap_fixture() -> (Atom, CommTopology, AtomDataRegistry) {
        let mut atoms = Atom::new();
        atoms.push_test_atom(0, [1.0, 2.0, 3.0], 0.5, 1.0);
        atoms.push_test_atom(1, [4.0, 5.0, 6.0], 0.5, 1.0);
        atoms.push_test_atom(2, [0.0, 0.0, 0.0], 0.5, 1.0);
        atoms.vel[0] = [0.1, 0.2, 0.3];
        atoms.nlocal = 2;
        atoms.nghost = 1;

        let topo = CommTopology {
            swap_directions: [[-1, -1, -1], [-1, -1, -1]],
            periodic_swap: [[0.0; 3], [0.0; 3]],
            swap_data: vec![SwapData {
                send_indices: vec![0],
                recv_start: 2,
                recv_count: 1,
                to_proc: 0,
                from_proc: 0,
                periodic_offset: [10.0, 0.0, 0.0],
                vel_offset: [0.0, 0.0, 0.0],
            }],
            maxneed: [1, 0, 0],
        };
        (atoms, topo, AtomDataRegistry::new())
    }

    #[test]
    fn forward_comm_overlap_matches_forward_comm_and_runs_closure() {
        let comm = SingleProcessComm::new();

        let (mut ref_atoms, topo, registry) = overlap_fixture();
        let mut pool = Vec::new();
        forward_comm(&mut ref_atoms, &registry, &topo, &comm, &mut pool);

        let (mut atoms, topo2, registry2) = overlap_fixture();
        let mut pool2 = Vec::new();
        let mut ran = false;
        {
            let mut overlap = |_a: &mut Atom| {
                ran = true;
            };
            forward_comm_overlap(
                &mut atoms,
                &registry2,
                &topo2,
                &comm,
                &mut pool2,
                &mut overlap,
            );
        }

        assert!(
            ran,
            "overlap closure must execute during forward_comm_overlap"
        );
        assert_eq!(
            atoms.pos[2], ref_atoms.pos[2],
            "ghost pos must match forward_comm"
        );
        assert_eq!(
            atoms.vel[2], ref_atoms.vel[2],
            "ghost vel must match forward_comm"
        );
        assert_eq!(
            to_f64(atoms.pos[2][0]),
            11.0,
            "pos[0]+offset applied to ghost"
        );
        assert_eq!(
            atoms.vel[2][0], 0.1 as Real,
            "ghost velocity copied from owner"
        );
    }

    // ── Ghost construction on several ranks, one thread each ────────────────

    use std::sync::mpsc::{channel, Receiver, Sender};
    use std::sync::Mutex;
    use std::time::Duration;

    /// Thread-backed ranks joined by one ordered channel per (source, destination) pair.
    pub(crate) struct ThreadComm {
        rank: i32,
        decomp: [i32; 3],
        to: Vec<Mutex<Sender<Vec<f64>>>>,
        from: Vec<Mutex<Receiver<Vec<f64>>>>,
    }

    impl ThreadComm {
        pub(crate) fn grid(decomp: [i32; 3]) -> Vec<Self> {
            let size = (decomp[0] * decomp[1] * decomp[2]) as usize;
            let mut ranks: Vec<Self> = (0..size)
                .map(|rank| ThreadComm {
                    rank: rank as i32,
                    decomp,
                    to: Vec::new(),
                    from: Vec::new(),
                })
                .collect();
            for source in 0..size {
                for dest in 0..size {
                    let (sender, receiver) = channel();
                    ranks[source].to.push(Mutex::new(sender));
                    ranks[dest].from.push(Mutex::new(receiver));
                }
            }
            ranks
        }

        fn reduce(&self, local: f64, op: fn(f64, f64) -> f64) -> f64 {
            if self.rank != 0 {
                self.send_f64(0, &[local]);
                return self.recv_f64(0)[0];
            }
            let total = (1..self.size()).fold(local, |acc, r| op(acc, self.recv_f64(r)[0]));
            (1..self.size()).for_each(|r| self.send_f64(r, &[total]));
            total
        }
    }

    impl CommBackend for ThreadComm {
        fn rank(&self) -> i32 {
            self.rank
        }
        fn size(&self) -> i32 {
            self.decomp.iter().product()
        }
        fn processor_decomposition(&self) -> [i32; 3] {
            self.decomp
        }
        fn processor_position(&self) -> [i32; 3] {
            let [_, py, pz] = self.decomp;
            [self.rank / (py * pz), (self.rank / pz) % py, self.rank % pz]
        }
        fn set_processor_grid(&mut self, _decomp: [i32; 3], _position: [i32; 3]) {}
        fn all_reduce_sum_f64(&self, local: f64) -> f64 {
            self.reduce(local, |a, b| a + b)
        }
        fn all_reduce_min_f64(&self, local: f64) -> f64 {
            self.reduce(local, f64::min)
        }
        fn barrier(&self) {
            self.reduce(0.0, |a, _| a);
        }
        fn send_f64(&self, dest: i32, buf: &[f64]) {
            let sender = self.to[dest as usize].lock().unwrap();
            sender.send(buf.to_vec()).expect("peer rank stopped");
        }
        fn recv_f64(&self, source: i32) -> Vec<f64> {
            let receiver = self.from[source as usize].lock().unwrap();
            receiver
                .recv_timeout(Duration::from_secs(20))
                .expect("ranks disagree on the message sequence")
        }
        fn recv_f64_any(&self) -> Vec<f64> {
            unreachable!("ghost communication names its source")
        }
        fn sendrecv_f64(&self, dest: i32, send_buf: &[f64], source: i32) -> Vec<f64> {
            self.send_f64(dest, send_buf);
            self.recv_f64(source)
        }
        fn sendrecv_f64_into(&self, dest: i32, send_buf: &[f64], source: i32, recv: &mut [f64]) {
            recv.copy_from_slice(&self.sendrecv_f64(dest, send_buf, source));
        }
        fn sendrecv_batch_f64_into(&self, ops: &mut [SendRecvOp<'_>]) {
            for op in ops.iter().filter(|op| op.dest != -1) {
                self.send_f64(op.dest, op.send_buf);
            }
            for op in ops.iter_mut().filter(|op| op.source != -1) {
                op.recv_buf.copy_from_slice(&self.recv_f64(op.source));
            }
        }
    }

    #[cfg(all(feature = "precision-double", feature = "mpi_backend"))]
    mod border_ownership {
        use super::{border::check_border, ThreadComm};
        use crate::BoundaryType;

        fn check(size: i32, origin: f64, length: f64, boundary: BoundaryType) {
            std::thread::scope(|scope| {
                for comm in ThreadComm::grid([size, 1, 1]) {
                    scope.spawn(move || check_border(comm, origin, length, boundary));
                }
            });
        }

        #[test]
        fn periodic_migrants() {
            for size in 2..=7 {
                for (origin, length) in [(-0.5, 1.0), (0.1, 1.1), (0.0, 1.0)] {
                    std::thread::scope(|scope| {
                        for comm in ThreadComm::grid([size, 1, 1]) {
                            scope
                                .spawn(move || super::border::check_migrants(comm, origin, length));
                        }
                    });
                }
            }
        }

        #[test]
        fn wrapped_migrant() {
            std::thread::scope(|scope| {
                for comm in ThreadComm::grid([4, 1, 1]) {
                    scope.spawn(move || super::border::check_wrap(comm));
                }
            });
        }

        #[test]
        fn periodic_01_11() {
            check(2, 0.1, 1.1, BoundaryType::Periodic);
        }

        #[test]
        fn periodic_03_07() {
            check(2, 0.3, 0.7, BoundaryType::Periodic);
        }

        #[test]
        fn periodic_negative_origin() {
            check(2, -0.2, 0.9, BoundaryType::Periodic);
        }

        #[test]
        fn periodic_unit_box() {
            check(2, 0.0, 1.0, BoundaryType::Periodic);
        }

        #[test]
        fn fixed_and_narrow_periodic_subdomains() {
            for (origin, length) in [(0.1, 1.1), (0.3, 0.7), (-0.2, 0.9), (0.0, 1.0)] {
                for size in 2..=7 {
                    check(size, origin, length, BoundaryType::Fixed);
                    if size > 2 {
                        check(size, origin, length, BoundaryType::Periodic);
                    }
                }
            }
        }
    }

    #[derive(Clone, Copy, Debug)]
    struct GhostCase {
        decomp: [i32; 3],
        periodic: bool,
        ghost_cutoff: f64,
        size: [f64; 3],
        tilt_xy: f64,
    }

    impl GhostCase {
        fn domain(&self, comm: &dyn CommBackend) -> Domain {
            let boundary = if self.periodic { "periodic" } else { "fixed" };
            let config: crate::DomainConfig = toml::from_str(&format!(
                "x_high = {:?}\ny_high = {:?}\nz_high = {:?}\n\
                 boundary_x = '{boundary}'\nboundary_y = '{boundary}'\nboundary_z = '{boundary}'",
                self.size[0], self.size[1], self.size[2],
            ))
            .unwrap();
            let mut domain = crate::decompose_domain(&config, comm);
            domain.ghost_cutoff = self.ghost_cutoff;
            domain.triclinic = self.tilt_xy != 0.0;
            domain.tilt[0] = self.tilt_xy;
            domain
        }

        /// Quasi-random fractional coordinates, the same on every rank.
        fn atoms(&self) -> Vec<[f64; 3]> {
            (0..60)
                .map(|i| [0.754877666, 0.569840291, 0.362437105].map(|g| (g * i as f64) % 1.0))
                .collect()
        }

        /// Every image, by tag and shift, inside this rank's halo, minus the atoms it owns.
        fn expected_ghosts(&self, domain: &Domain) -> Vec<(u32, [i32; 3])> {
            let skew = [1.0 + self.tilt_xy.abs() / self.size[1], 1.0, 1.0];
            let mut ghosts = Vec::new();
            for (tag, lam) in self.atoms().into_iter().enumerate() {
                let halo = |d: usize, shift: i32| {
                    let reach = self.ghost_cutoff * skew[d] / self.size[d];
                    let x = lam[d] + shift as f64;
                    x >= domain.sub_lamda_low[d] - reach && x < domain.sub_lamda_high[d] + reach
                };
                let range = if self.periodic { -1..=1 } else { 0..=0 };
                for sx in range.clone().filter(|&s| halo(0, s)) {
                    for sy in range.clone().filter(|&s| halo(1, s)) {
                        for sz in range.clone().filter(|&s| halo(2, s)) {
                            let shift = [sx, sy, sz];
                            if shift != [0; 3] || !owns(domain, lam) {
                                ghosts.push((tag as u32, shift));
                            }
                        }
                    }
                }
            }
            ghosts.sort_unstable();
            ghosts
        }
    }

    fn owns(domain: &Domain, lam: [f64; 3]) -> bool {
        (0..3).all(|d| lam[d] >= domain.sub_lamda_low[d] && lam[d] < domain.sub_lamda_high[d])
    }

    /// Periodic image of `atoms.pos[i]` relative to the primary position of its tag.
    fn image_shift(case: &GhostCase, domain: &Domain, atoms: &Atom, i: usize) -> [i32; 3] {
        let home = case.atoms()[atoms.tag[i] as usize];
        let lam = domain.x2lamda(atoms.pos[i].map(to_f64));
        std::array::from_fn(|d| {
            let shift = lam[d] - home[d];
            assert!(
                (shift - shift.round()).abs() < 1e-5,
                "ghost is not an image"
            );
            shift.round() as i32
        })
    }

    fn check_ghosts_on_rank(case: GhostCase, comm: ThreadComm) {
        let domain = case.domain(&comm);
        let mut atoms = Atom::new();
        for (tag, lam) in case.atoms().into_iter().enumerate() {
            if owns(&domain, lam) {
                atoms.push_test_atom(tag as u32, domain.lamda2x(lam), 0.1, 1.0);
            }
        }
        atoms.nlocal = atoms.len() as u32;

        let mut app = App::new();
        app.add_resource(atoms);
        app.add_resource(domain);
        app.add_resource(AtomDataRegistry::new());
        app.add_resource(CommResource(Box::new(comm)));
        app.add_resource(CommBuffers::default());
        app.add_resource(CommTopology {
            swap_directions: [[-1; 3]; 2],
            periodic_swap: [[0.0; 3]; 2],
            swap_data: Vec::new(),
            maxneed: [0; 3],
        });
        app.add_update_system(comm_setup, ParticleSimScheduleSet::Setup);
        app.add_update_system(borders, ParticleSimScheduleSet::PreNeighbor);
        app.prepare();
        app.run();

        let cell = app.resource_cell(std::any::TypeId::of::<Atom>()).unwrap();
        let mut atoms = cell.borrow_mut();
        let atoms = atoms.downcast_mut::<Atom>().unwrap();
        let domain = app.get_resource_ref::<Domain>().unwrap();
        let topo = app.get_resource_ref::<CommTopology>().unwrap();
        let registry = app.get_resource_ref::<AtomDataRegistry>().unwrap();
        let comm = app.get_resource_ref::<CommResource>().unwrap();
        let nlocal = atoms.nlocal as usize;

        let mut ghosts: Vec<_> = (nlocal..atoms.len())
            .map(|i| (atoms.tag[i], image_shift(&case, &domain, atoms, i)))
            .collect();
        ghosts.sort_unstable();
        let expected = case.expected_ghosts(&domain);
        assert_eq!(ghosts, expected, "{case:?} rank {}", comm.rank());

        // Forward: ghosts follow a displacement applied to owners only.
        let before: Vec<_> = atoms.pos.to_vec();
        for i in 0..nlocal {
            atoms.pos[i][2] += (0.01 * f64::from(atoms.tag[i])) as Real;
        }
        forward_comm(atoms, &registry, &topo, &**comm, &mut Vec::new());
        for (i, old) in before.iter().enumerate().skip(nlocal) {
            let moved = to_f64(atoms.pos[i][2]) - to_f64(old[2]);
            assert!((moved - 0.01 * f64::from(atoms.tag[i])).abs() < 1e-5);
        }

        // Reverse: every ghost returns exactly one unit to the owner of its tag.
        for i in 0..atoms.len() {
            atoms.force[i] = [1.0, 0.0, 0.0];
        }
        reverse_send_force_impl(&**comm, &topo, atoms, &registry, &mut Vec::new());
        for tag in 0..case.atoms().len() as u32 {
            let copies = comm.all_reduce_sum_f64(
                expected.iter().filter(|(ghost, _)| *ghost == tag).count() as f64,
            );
            if let Some(i) = (0..nlocal).find(|&i| atoms.tag[i] == tag) {
                assert_eq!(to_f64(atoms.force[i][0]), 1.0 + copies, "tag {tag}");
            }
        }
    }

    fn check_ghosts(case: GhostCase) {
        std::thread::scope(|scope| {
            for comm in ThreadComm::grid(case.decomp) {
                scope.spawn(move || check_ghosts_on_rank(case, comm));
            }
        });
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "many threaded cases over safe code; too slow under Miri"
    )]
    fn ghosts_are_complete_and_unique_for_any_hop_count() {
        for decomp in [
            [1, 1, 1],
            [2, 1, 1],
            [4, 1, 1],
            [1, 4, 1],
            [2, 2, 1],
            [2, 1, 3],
        ] {
            for periodic in [false, true] {
                // Sub-domain width is 2 on a four-rank axis and 4 on a two-rank axis.
                for ghost_cutoff in [1.5, 2.0, 3.0, 5.0, 7.5] {
                    check_ghosts(GhostCase {
                        decomp,
                        periodic,
                        ghost_cutoff,
                        size: [8.0; 3],
                        tilt_xy: 0.0,
                    });
                }
            }
        }
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "many threaded cases over safe code; too slow under Miri"
    )]
    fn triclinic_ghosts_cover_the_skewed_halo() {
        for decomp in [[2, 1, 1], [4, 1, 1], [2, 2, 1]] {
            for ghost_cutoff in [1.0, 1.7, 3.0] {
                check_ghosts(GhostCase {
                    decomp,
                    periodic: true,
                    ghost_cutoff,
                    size: [8.0; 3],
                    tilt_xy: 2.5,
                });
            }
        }
    }

    #[test]
    fn hop_count_agrees_when_subdomain_widths_differ_by_rounding() {
        // 0.3 - 0.2 and 0.1 differ in the last bit, which straddles the two-hop limit.
        check_ghosts(GhostCase {
            decomp: [10, 1, 1],
            periodic: true,
            ghost_cutoff: 0.2,
            size: [1.0; 3],
            tilt_xy: 0.0,
        });
    }
}
