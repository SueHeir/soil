//! Physics-agnostic octree and near/far spatial partition for long-range particle methods.

/// Cubic octree cell and its contiguous atom slice `ordered_atoms()[start..start + count]`.
#[derive(Clone, Debug)]
pub struct OctreeNode {
    /// Geometric centre of the cubic cell.
    pub center: [f64; 3],
    /// Half the cube's side length.
    pub half_width: f64,
    /// Distance from `center` to a cube corner (`half_width * √3`); the cell's
    /// bounding radius for the acceptance criterion.
    pub radius: f64,
    /// Start index into [`Octree::ordered_atoms`] of this node's atoms.
    pub start: u32,
    /// Number of atoms in (the whole subtree rooted at) this node.
    pub count: u32,
    /// Child node ids, one per octant; `-1` where an octant is empty. Octant bit
    /// layout: `bit0 = x>cx`, `bit1 = y>cy`, `bit2 = z>cz`.
    pub children: [i32; 8],
    /// True when this node was not subdivided (holds atoms directly).
    pub is_leaf: bool,
}

impl OctreeNode {
    /// Squared minimum distance between this node's cube and `other`'s cube
    /// (0 if they touch or overlap). Used to prune the dual-tree cutoff query.
    #[inline]
    fn box_min_dist_sq(&self, other: &OctreeNode) -> f64 {
        let mut s = 0.0;
        for d in 0..3 {
            let gap =
                (self.center[d] - other.center[d]).abs() - (self.half_width + other.half_width);
            if gap > 0.0 {
                s += gap * gap;
            }
        }
        s
    }
}

/// Node monopole aggregate: total weight and weight-averaged centroid.
#[derive(Clone, Copy, Debug, Default)]
pub struct Monopole {
    /// Sum of caller-supplied weights over the node's atoms.
    pub total_weight: f64,
    /// Weight-averaged position (falls back to cell centre if total weight is zero).
    pub center: [f64; 3],
}

/// Octree over 3D points with cutoff pair queries and Barnes–Hut near/far partitioning.
///
/// Point coordinates are not retained; pass the same `positions` slice to query methods.
pub struct Octree {
    nodes: Vec<OctreeNode>,
    ordered: Vec<u32>,
    root: u32,
    leaf_capacity: usize,
    max_depth: usize,
}

impl Octree {
    /// Build an octree over `positions` with an auto-sized enclosing root cube.
    pub fn build(positions: &[[f64; 3]], leaf_capacity: usize, max_depth: usize) -> Octree {
        let (center, half) = enclosing_cube(positions);
        Octree::build_in_box(positions, center, half, leaf_capacity, max_depth)
    }

    /// Build an octree with an explicit root cube (`center`, `half_width`). All `positions` must lie inside it.
    pub fn build_in_box(
        positions: &[[f64; 3]],
        center: [f64; 3],
        half_width: f64,
        leaf_capacity: usize,
        max_depth: usize,
    ) -> Octree {
        let leaf_capacity = leaf_capacity.max(1);
        let max_depth = max_depth.max(1);
        let mut tree = Octree {
            nodes: Vec::new(),
            ordered: Vec::with_capacity(positions.len()),
            root: 0,
            leaf_capacity,
            max_depth,
        };
        // A degenerate (empty) point set yields a single empty leaf so callers can
        // still traverse a valid root.
        let half = if half_width > 0.0 { half_width } else { 1.0 };
        let indices: Vec<u32> = (0..positions.len() as u32).collect();
        tree.root = tree.build_node(positions, center, half, indices, 0);
        tree
    }

    /// Recursively build a node from the atom `indices` assigned to it; returns
    /// the new node's id. Children are pushed before the parent, so the parent's
    /// atom slice is the contiguous concatenation of its children's slices.
    fn build_node(
        &mut self,
        positions: &[[f64; 3]],
        center: [f64; 3],
        half: f64,
        indices: Vec<u32>,
        depth: usize,
    ) -> u32 {
        let start = self.ordered.len() as u32;

        // Leaf: at/under capacity, at the depth cap, or numerically unsplittable.
        if indices.len() <= self.leaf_capacity
            || depth >= self.max_depth
            || half <= f64::MIN_POSITIVE
        {
            let count = indices.len() as u32;
            self.ordered.extend_from_slice(&indices);
            let id = self.nodes.len() as u32;
            self.nodes.push(OctreeNode {
                center,
                half_width: half,
                radius: half * SQRT_3,
                start,
                count,
                children: [-1; 8],
                is_leaf: true,
            });
            return id;
        }

        // Internal: bucket atoms into the 8 octants of this cube.
        let mut buckets: [Vec<u32>; 8] = Default::default();
        for &idx in &indices {
            let p = positions[idx as usize];
            let octant = (usize::from(p[0] > center[0]))
                | (usize::from(p[1] > center[1]) << 1)
                | (usize::from(p[2] > center[2]) << 2);
            buckets[octant].push(idx);
        }

        let child_half = half * 0.5;
        let mut children = [-1i32; 8];
        for (octant, bucket) in buckets.into_iter().enumerate() {
            if bucket.is_empty() {
                continue;
            }
            let cc = [
                center[0]
                    + if octant & 1 != 0 {
                        child_half
                    } else {
                        -child_half
                    },
                center[1]
                    + if octant & 2 != 0 {
                        child_half
                    } else {
                        -child_half
                    },
                center[2]
                    + if octant & 4 != 0 {
                        child_half
                    } else {
                        -child_half
                    },
            ];
            children[octant] = self.build_node(positions, cc, child_half, bucket, depth + 1) as i32;
        }

        // `count` spans every descendant: the ordered slice grew from `start` to
        // its current length as the children were appended, contiguously.
        let count = self.ordered.len() as u32 - start;
        let id = self.nodes.len() as u32;
        self.nodes.push(OctreeNode {
            center,
            half_width: half,
            radius: half * SQRT_3,
            start,
            count,
            children,
            is_leaf: false,
        });
        id
    }

    /// The root node's id.
    #[inline]
    pub fn root(&self) -> usize {
        self.root as usize
    }

    /// All nodes, root last (children precede their parents).
    #[inline]
    pub fn nodes(&self) -> &[OctreeNode] {
        &self.nodes
    }

    /// A single node by id.
    #[inline]
    pub fn node(&self, id: usize) -> &OctreeNode {
        &self.nodes[id]
    }

    /// Atom indices grouped so every node's atoms form a contiguous slice.
    #[inline]
    pub fn ordered_atoms(&self) -> &[u32] {
        &self.ordered
    }

    /// The atom indices belonging to node `id` (works for internal nodes too).
    #[inline]
    pub fn node_atoms(&self, id: usize) -> &[u32] {
        let n = &self.nodes[id];
        &self.ordered[n.start as usize..(n.start + n.count) as usize]
    }

    /// All unordered pairs `(i, j)` (`i < j`) within `cutoff` via dual-tree traversal.
    pub fn near_pairs(&self, positions: &[[f64; 3]], cutoff: f64) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let cutoff_sq = cutoff * cutoff;
        if !self.nodes.is_empty() {
            self.pairs_within(self.root as usize, positions, cutoff_sq, &mut out);
        }
        out
    }

    /// Emit within-cutoff pairs inside one node (its atoms among themselves, then
    /// across every distinct pair of its children).
    fn pairs_within(
        &self,
        id: usize,
        positions: &[[f64; 3]],
        cutoff_sq: f64,
        out: &mut Vec<(usize, usize)>,
    ) {
        let node = &self.nodes[id];
        if node.is_leaf {
            let atoms = self.node_atoms(id);
            for a in 0..atoms.len() {
                let i = atoms[a] as usize;
                for &jb in &atoms[a + 1..] {
                    let j = jb as usize;
                    if dist_sq(positions[i], positions[j]) <= cutoff_sq {
                        out.push(order(i, j));
                    }
                }
            }
            return;
        }
        let kids: Vec<usize> = node
            .children
            .iter()
            .filter(|&&c| c >= 0)
            .map(|&c| c as usize)
            .collect();
        for (x, &cx) in kids.iter().enumerate() {
            self.pairs_within(cx, positions, cutoff_sq, out);
            for &cy in &kids[x + 1..] {
                self.pairs_across(cx, cy, positions, cutoff_sq, out);
            }
        }
    }

    /// Emit within-cutoff pairs with one endpoint under node `a` and the other
    /// under the disjoint node `b`, pruning when the cubes are too far apart.
    fn pairs_across(
        &self,
        a: usize,
        b: usize,
        positions: &[[f64; 3]],
        cutoff_sq: f64,
        out: &mut Vec<(usize, usize)>,
    ) {
        let na = &self.nodes[a];
        let nb = &self.nodes[b];
        if na.box_min_dist_sq(nb) > cutoff_sq {
            return;
        }
        match (na.is_leaf, nb.is_leaf) {
            (true, true) => {
                for &ia in self.node_atoms(a) {
                    let i = ia as usize;
                    for &jb in self.node_atoms(b) {
                        let j = jb as usize;
                        if dist_sq(positions[i], positions[j]) <= cutoff_sq {
                            out.push(order(i, j));
                        }
                    }
                }
            }
            // Descend the internal side (the larger cube when both are internal),
            // shrinking cubes fastest so the distance prune bites sooner.
            (false, true) => {
                self.for_children(a, |c| self.pairs_across(c, b, positions, cutoff_sq, out))
            }
            (true, false) => {
                self.for_children(b, |c| self.pairs_across(a, c, positions, cutoff_sq, out))
            }
            (false, false) => {
                if na.half_width >= nb.half_width {
                    self.for_children(a, |c| self.pairs_across(c, b, positions, cutoff_sq, out));
                } else {
                    self.for_children(b, |c| self.pairs_across(a, c, positions, cutoff_sq, out));
                }
            }
        }
    }

    /// Run `f` on each existing child id of node `id`.
    #[inline]
    fn for_children(&self, id: usize, mut f: impl FnMut(usize)) {
        for &c in &self.nodes[id].children {
            if c >= 0 {
                f(c as usize);
            }
        }
    }

    /// Partition sources relative to `target` into `near` atom indices and `far` node ids
    /// using the Barnes–Hut criterion `2 * half_width < theta * distance`.
    pub fn far_field_partition(
        &self,
        target: [f64; 3],
        theta: f64,
        near: &mut Vec<u32>,
        far: &mut Vec<u32>,
    ) {
        near.clear();
        far.clear();
        if self.nodes.is_empty() {
            return;
        }
        let theta_sq = theta * theta;
        let mut stack = vec![self.root as usize];
        while let Some(id) = stack.pop() {
            let node = &self.nodes[id];
            if node.count == 0 {
                continue;
            }
            let dx = target[0] - node.center[0];
            let dy = target[1] - node.center[1];
            let dz = target[2] - node.center[2];
            let dist_sq = dx * dx + dy * dy + dz * dz;
            let size = 2.0 * node.half_width;
            // Accept as far when size < theta * distance, i.e. size² < theta² · d².
            if size * size < theta_sq * dist_sq {
                far.push(id as u32);
            } else if node.is_leaf {
                near.extend_from_slice(self.node_atoms(id));
            } else {
                for &c in &node.children {
                    if c >= 0 {
                        stack.push(c as usize);
                    }
                }
            }
        }
    }

    /// Compute each node's [`Monopole`] (indexed by node id) from per-atom `weights`.
    pub fn monopoles(&self, positions: &[[f64; 3]], weights: &[f64]) -> Vec<Monopole> {
        // Accumulate Σw and Σw·x per node; leaves sum their atoms, internals sum
        // their children. Node ids increase from leaves to root, so one forward
        // pass suffices.
        let mut sum_w = vec![0.0f64; self.nodes.len()];
        let mut sum_wx = vec![[0.0f64; 3]; self.nodes.len()];
        for (id, node) in self.nodes.iter().enumerate() {
            if node.is_leaf {
                for &a in self.node_atoms(id) {
                    let w = weights[a as usize];
                    let p = positions[a as usize];
                    sum_w[id] += w;
                    sum_wx[id][0] += w * p[0];
                    sum_wx[id][1] += w * p[1];
                    sum_wx[id][2] += w * p[2];
                }
            } else {
                for &c in &node.children {
                    if c >= 0 {
                        let c = c as usize;
                        sum_w[id] += sum_w[c];
                        sum_wx[id][0] += sum_wx[c][0];
                        sum_wx[id][1] += sum_wx[c][1];
                        sum_wx[id][2] += sum_wx[c][2];
                    }
                }
            }
        }
        self.nodes
            .iter()
            .enumerate()
            .map(|(id, node)| {
                let w = sum_w[id];
                let center = if w.abs() > f64::MIN_POSITIVE {
                    [sum_wx[id][0] / w, sum_wx[id][1] / w, sum_wx[id][2] / w]
                } else {
                    node.center
                };
                Monopole {
                    total_weight: w,
                    center,
                }
            })
            .collect()
    }
}

const SQRT_3: f64 = 1.732_050_807_568_877_2;

/// The cube (centre, half-side) that tightly encloses `positions`. A little
/// padding keeps points that sit exactly on a face strictly inside the root.
fn enclosing_cube(positions: &[[f64; 3]]) -> ([f64; 3], f64) {
    if positions.is_empty() {
        return ([0.0; 3], 1.0);
    }
    let mut lo = positions[0];
    let mut hi = positions[0];
    for p in positions {
        for d in 0..3 {
            if p[d] < lo[d] {
                lo[d] = p[d];
            }
            if p[d] > hi[d] {
                hi[d] = p[d];
            }
        }
    }
    let center = [
        (lo[0] + hi[0]) * 0.5,
        (lo[1] + hi[1]) * 0.5,
        (lo[2] + hi[2]) * 0.5,
    ];
    let mut half = 0.0f64;
    for d in 0..3 {
        half = half.max((hi[d] - lo[d]) * 0.5);
    }
    // Pad so boundary points fall strictly inside (and avoid a zero-size cube).
    half = half * (1.0 + 1e-9) + 1e-12;
    (center, half)
}

#[inline]
fn dist_sq(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

#[inline]
fn order(i: usize, j: usize) -> (usize, usize) {
    if i < j {
        (i, j)
    } else {
        (j, i)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, Rng, SeedableRng};

    fn random_points(n: usize, seed: u64) -> Vec<[f64; 3]> {
        let mut rng = StdRng::seed_from_u64(seed);
        (0..n)
            .map(|_| {
                [
                    rng.random::<f64>(),
                    rng.random::<f64>(),
                    rng.random::<f64>(),
                ]
            })
            .collect()
    }

    /// Brute-force reference for the within-cutoff pair set.
    fn brute_pairs(positions: &[[f64; 3]], cutoff: f64) -> Vec<(usize, usize)> {
        let c2 = cutoff * cutoff;
        let mut out = Vec::new();
        for i in 0..positions.len() {
            for j in i + 1..positions.len() {
                if dist_sq(positions[i], positions[j]) <= c2 {
                    out.push((i, j));
                }
            }
        }
        out
    }

    fn sorted(mut v: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
        v.sort_unstable();
        v
    }

    #[test]
    fn every_atom_lands_in_exactly_one_leaf() {
        let (n, leaf_max) = if cfg!(miri) { (40, 4) } else { (500, 20) };
        let pts = random_points(n, 1);
        let tree = Octree::build(&pts, 8, leaf_max);
        // ordered_atoms is a permutation of 0..n
        let mut seen = vec![false; pts.len()];
        for &a in tree.ordered_atoms() {
            assert!(!seen[a as usize], "atom {a} appears twice");
            seen[a as usize] = true;
        }
        assert!(seen.iter().all(|&s| s), "some atom missing from the tree");
        // Root spans all atoms.
        assert_eq!(tree.node(tree.root()).count as usize, pts.len());
    }

    #[test]
    fn near_pairs_matches_brute_force_partial_cutoff() {
        let (n, leaf_max) = if cfg!(miri) { (36, 4) } else { (400, 20) };
        let pts = random_points(n, 2);
        let tree = Octree::build(&pts, 6, leaf_max);
        for &cutoff in &[0.05, 0.1, 0.2, 0.37] {
            let got = sorted(tree.near_pairs(&pts, cutoff));
            let want = sorted(brute_pairs(&pts, cutoff));
            assert_eq!(got, want, "near_pairs != brute force at cutoff {cutoff}");
        }
    }

    #[test]
    fn near_pairs_reproduces_full_all_pairs_set() {
        let (n, leaf_max) = if cfg!(miri) { (30, 4) } else { (300, 20) };
        let pts = random_points(n, 3);
        let tree = Octree::build(&pts, 5, leaf_max);
        // Cutoff beyond the diameter → every pair is "near".
        let got = tree.near_pairs(&pts, 100.0);
        assert_eq!(got.len(), pts.len() * (pts.len() - 1) / 2);
        assert_eq!(sorted(got), sorted(brute_pairs(&pts, 100.0)));
    }

    #[test]
    fn far_field_partition_covers_every_source_once() {
        let (n, leaf_max) = if cfg!(miri) { (40, 4) } else { (600, 20) };
        let pts = random_points(n, 4);
        let tree = Octree::build(&pts, 8, leaf_max);
        let (mut near, mut far) = (Vec::new(), Vec::new());
        for &theta in &[0.2, 0.5, 0.8] {
            for i in 0..pts.len() {
                tree.far_field_partition(pts[i], theta, &mut near, &mut far);
                let far_atoms: usize = far
                    .iter()
                    .map(|&n| tree.node(n as usize).count as usize)
                    .sum();
                assert_eq!(
                    near.len() + far_atoms,
                    pts.len(),
                    "partition dropped/duplicated sources (theta {theta}, target {i})"
                );
                // Accepted far nodes must be genuinely separated from the target.
                for &n in &far {
                    let node = tree.node(n as usize);
                    let d = dist_sq(pts[i], node.center).sqrt();
                    assert!(
                        2.0 * node.half_width < theta * d + 1e-12,
                        "far node violates MAC"
                    );
                }
            }
        }
    }

    #[test]
    fn monopoles_conserve_weight_and_centroid_at_root() {
        let (n, leaf_max) = if cfg!(miri) { (40, 4) } else { (500, 20) };
        let pts = random_points(n, 5);
        let mut rng = StdRng::seed_from_u64(99);
        let weights: Vec<f64> = (0..pts.len()).map(|_| rng.random::<f64>() + 0.1).collect();
        let tree = Octree::build(&pts, 8, leaf_max);
        let mono = tree.monopoles(&pts, &weights);
        let root = &mono[tree.root()];
        let total_w: f64 = weights.iter().sum();
        let mut cx = [0.0; 3];
        for (p, &w) in pts.iter().zip(&weights) {
            for d in 0..3 {
                cx[d] += w * p[d];
            }
        }
        assert!((root.total_weight - total_w).abs() < 1e-9 * total_w);
        for (&rc, &c) in root.center.iter().zip(&cx) {
            assert!((rc - c / total_w).abs() < 1e-9);
        }
    }
}
