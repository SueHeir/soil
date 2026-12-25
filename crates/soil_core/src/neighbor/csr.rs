//! CSR neighbor-pair iteration.

use std::slice;

use super::Neighbor;

/// Iterator over `(i, j)` neighbor pairs from the CSR neighbor list.
pub struct PairIter<'a> {
    offsets: &'a [u32],
    indices: &'a [u32],
    i: usize,
    row: slice::Iter<'a, u32>,
}

impl<'a> Iterator for PairIter<'a> {
    type Item = (usize, usize);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(&j) = self.row.next() {
                return Some((self.i, j as usize));
            }
            self.i += 1;
            if self.i + 1 >= self.offsets.len() {
                return None;
            }
            let start = self.offsets[self.i] as usize;
            let end = self.offsets[self.i + 1] as usize;
            self.row = self.indices[start..end].iter();
        }
    }
}

impl Neighbor {
    /// Iterates over all `(i, j)` pairs for the first `nlocal` local atoms.
    ///
    /// # Panics
    ///
    /// Panics if `nlocal > 0` and `neighbor_offsets.len() <= nlocal`, or if any
    /// CSR row range `neighbor_offsets[i]..neighbor_offsets[i + 1]` is inverted
    /// or out of bounds for `neighbor_indices`. Also panics if
    /// [`SkipPairListPlugin`](super::SkipPairListPlugin) turned the pair list off.
    pub fn pairs(&self, nlocal: usize) -> PairIter<'_> {
        self.assert_pair_list();
        if nlocal == 0 {
            return PairIter {
                offsets: &[],
                indices: &[],
                i: 0,
                row: [].iter(),
            };
        }
        let offsets = &self.neighbor_offsets[..=nlocal];
        let start = offsets[0] as usize;
        let end = offsets[1] as usize;
        PairIter {
            offsets,
            indices: &self.neighbor_indices,
            i: 0,
            row: self.neighbor_indices[start..end].iter(),
        }
    }
}
