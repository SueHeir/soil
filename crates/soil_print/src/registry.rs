use std::cell::RefCell;

use soil_core::{Atom, AtomDataRegistry};

type ScalarFn = Box<dyn Fn(&Atom, &AtomDataRegistry) -> Vec<f64>>;
type VectorFn = Box<dyn Fn(&Atom, &AtomDataRegistry) -> Vec<[f64; 3]>>;
type FormatFn = Box<dyn Fn(&DumpFrame) -> std::io::Result<()>>;

/// Registry of per-atom column callbacks and named format writers for dump and VTP output.
pub struct DumpRegistry {
    pub(crate) scalar_fns: RefCell<Vec<(String, ScalarFn)>>,
    pub(crate) vector_fns: RefCell<Vec<(String, VectorFn)>>,
    pub(crate) format_fns: RefCell<Vec<(String, FormatFn)>>,
    box_info: RefCell<BoxInfo>,
}

/// Global simulation-box snapshot for dump headers.
#[derive(Clone, Copy)]
pub struct BoxInfo {
    /// Global lower box corner `[x, y, z]`.
    pub low: [f64; 3],
    /// Global upper box corner `[x, y, z]`.
    pub high: [f64; 3],
    /// Per-axis periodicity flags `[x, y, z]`.
    pub periodic: [bool; 3],
}

/// One frame of per-atom data ready for serialization by a registered dump format writer.
#[derive(Default)]
pub struct DumpFrame {
    /// Current timestep (total cycle count).
    pub step: usize,
    /// Global simulation box bounds and per-axis periodicity.
    pub box_info: BoxInfo,
    /// Output path without format-specific extension.
    pub path_stem: String,
    /// Per-atom global tag.
    pub tag: Vec<u64>,
    /// Per-atom type index.
    pub atom_type: Vec<u64>,
    /// Per-atom position `[x, y, z]`.
    pub pos: Vec<[f64; 3]>,
    /// Per-atom velocity `[vx, vy, vz]`.
    pub vel: Vec<[f64; 3]>,
    /// Per-atom force `[fx, fy, fz]`.
    pub force: Vec<[f64; 3]>,
    /// Per-atom radius from `cutoff_radius`.
    pub radius: Vec<f64>,
    /// Registered scalar columns `(name, values)`, each of length `n()`.
    pub scalars: Vec<(String, Vec<f64>)>,
    /// Registered vector columns `(name, values)`, each of length `n()`.
    pub vectors: Vec<(String, Vec<[f64; 3]>)>,
    /// Present when ghost atoms are included (`true` marks a ghost atom).
    pub is_ghost: Option<Vec<bool>>,
}

impl Default for BoxInfo {
    fn default() -> Self {
        BoxInfo {
            low: [0.0; 3],
            high: [1.0; 3],
            periodic: [true; 3],
        }
    }
}

impl DumpFrame {
    /// Number of atoms in this frame.
    pub fn n(&self) -> usize {
        self.tag.len()
    }

    fn stride(&self) -> usize {
        // Must match pack / push_unpacked field layout.
        3 + 9 + self.scalars.len() + 3 * self.vectors.len() + self.is_ghost.is_some() as usize
    }

    pub(crate) fn pack(&self) -> Vec<f64> {
        let mut buf = Vec::with_capacity(self.n() * self.stride());
        for i in 0..self.n() {
            buf.push(self.tag[i] as f64);
            buf.push(self.atom_type[i] as f64);
            buf.push(self.radius[i]);
            buf.extend_from_slice(&self.pos[i]);
            buf.extend_from_slice(&self.vel[i]);
            buf.extend_from_slice(&self.force[i]);
            for (_, v) in &self.scalars {
                buf.push(v[i]);
            }
            for (_, v) in &self.vectors {
                buf.extend_from_slice(&v[i]);
            }
            if let Some(g) = &self.is_ghost {
                buf.push(g[i] as u8 as f64);
            }
        }
        buf
    }

    pub(crate) fn push_unpacked(&mut self, buf: &[f64]) {
        let stride = self.stride();
        let incoming = buf.len() / stride;
        self.tag.reserve(incoming);
        self.atom_type.reserve(incoming);
        self.radius.reserve(incoming);
        self.pos.reserve(incoming);
        self.vel.reserve(incoming);
        self.force.reserve(incoming);
        for (_, v) in &mut self.scalars {
            v.reserve(incoming);
        }
        for (_, v) in &mut self.vectors {
            v.reserve(incoming);
        }
        if let Some(g) = &mut self.is_ghost {
            g.reserve(incoming);
        }
        for chunk in buf.chunks_exact(stride) {
            self.tag.push(chunk[0] as u64);
            self.atom_type.push(chunk[1] as u64);
            self.radius.push(chunk[2]);
            self.pos.push([chunk[3], chunk[4], chunk[5]]);
            self.vel.push([chunk[6], chunk[7], chunk[8]]);
            self.force.push([chunk[9], chunk[10], chunk[11]]);
            let mut k = 12;
            for (_, v) in &mut self.scalars {
                v.push(chunk[k]);
                k += 1;
            }
            for (_, v) in &mut self.vectors {
                v.push([chunk[k], chunk[k + 1], chunk[k + 2]]);
                k += 3;
            }
            if let Some(g) = &mut self.is_ghost {
                g.push(chunk[k] != 0.0);
            }
        }
    }
}

impl Default for DumpRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl DumpRegistry {
    /// Create an empty `DumpRegistry`.
    pub fn new() -> Self {
        DumpRegistry {
            scalar_fns: RefCell::new(Vec::new()),
            vector_fns: RefCell::new(Vec::new()),
            format_fns: RefCell::new(Vec::new()),
            box_info: RefCell::new(BoxInfo::default()),
        }
    }

    /// Register a per-atom scalar column callback returning `atoms.nlocal()` values.
    pub fn register_scalar(
        &self,
        name: impl Into<String>,
        f: impl Fn(&Atom, &AtomDataRegistry) -> Vec<f64> + 'static,
    ) {
        self.scalar_fns
            .borrow_mut()
            .push((name.into(), Box::new(f)));
    }

    /// Register a per-atom 3-component vector column callback returning `atoms.nlocal()` values.
    pub fn register_vector(
        &self,
        name: impl Into<String>,
        f: impl Fn(&Atom, &AtomDataRegistry) -> Vec<[f64; 3]> + 'static,
    ) {
        self.vector_fns
            .borrow_mut()
            .push((name.into(), Box::new(f)));
    }

    /// Register a named dump format writer (last registration of a name wins).
    pub fn register_format(
        &self,
        name: impl Into<String>,
        f: impl Fn(&DumpFrame) -> std::io::Result<()> + 'static,
    ) {
        self.format_fns
            .borrow_mut()
            .push((name.into(), Box::new(f)));
    }

    /// Update the cached global box from [`soil_core::Domain`].
    pub fn set_box(&self, info: BoxInfo) {
        *self.box_info.borrow_mut() = info;
    }

    pub(crate) fn box_info(&self) -> BoxInfo {
        *self.box_info.borrow()
    }

    pub(crate) fn write_format(
        &self,
        name: &str,
        frame: &DumpFrame,
    ) -> Option<std::io::Result<()>> {
        let formats = self.format_fns.borrow();
        formats
            .iter()
            .rev()
            .find(|(n, _)| n == name)
            .map(|(_, f)| f(frame))
    }

    /// Names of all registered dump formats in registration order.
    pub fn format_names(&self) -> Vec<String> {
        self.format_fns
            .borrow()
            .iter()
            .map(|(n, _)| n.clone())
            .collect()
    }

    /// Returns `true` if any scalar or vector callbacks are registered.
    pub fn has_callbacks(&self) -> bool {
        !self.scalar_fns.borrow().is_empty() || !self.vector_fns.borrow().is_empty()
    }
}
