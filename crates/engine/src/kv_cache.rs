//! GQA-aware KV cache.
//!
//! P1 stores f32 rows and grows on demand; P2 adds block preallocation and
//! f16/Q8 storage behind the same accessors.

/// Per-layer key/value rows for one sequence.
pub struct KvCache {
    n_layer: usize,
    n_kv_heads: usize,
    head_dim: usize,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    len: usize,
}

impl KvCache {
    pub fn new(n_layer: usize, n_kv_heads: usize, head_dim: usize) -> Self {
        Self {
            n_layer,
            n_kv_heads,
            head_dim,
            k: (0..n_layer).map(|_| Vec::new()).collect(),
            v: (0..n_layer).map(|_| Vec::new()).collect(),
            len: 0,
        }
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    /// Cached positions.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn n_layer(&self) -> usize {
        self.n_layer
    }

    pub fn n_kv_heads(&self) -> usize {
        self.n_kv_heads
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Append one token's K and V for `layer`.
    pub fn append(&mut self, layer: usize, k: &[f32], v: &[f32]) {
        debug_assert_eq!(k.len(), self.kv_dim());
        debug_assert_eq!(v.len(), self.kv_dim());
        self.k[layer].extend_from_slice(k);
        self.v[layer].extend_from_slice(v);
        if layer == self.n_layer - 1 {
            self.len += 1;
        }
    }

    /// Key row at `pos` for `layer`.
    pub fn key(&self, layer: usize, pos: usize) -> &[f32] {
        let dim = self.kv_dim();
        let start = pos * dim;
        &self.k[layer][start..start + dim]
    }

    /// Value row at `pos` for `layer`.
    pub fn value(&self, layer: usize, pos: usize) -> &[f32] {
        let dim = self.kv_dim();
        let start = pos * dim;
        &self.v[layer][start..start + dim]
    }

    /// Reserve capacity for `positions` on every layer.
    pub fn reserve(&mut self, positions: usize) {
        let target = positions.saturating_mul(self.kv_dim());
        for layer in 0..self.n_layer {
            let have = self.k[layer].len();
            if self.k[layer].capacity() < target {
                self.k[layer].reserve(target - have);
                self.v[layer].reserve(target - have);
            }
        }
    }

    /// Drop every cached position at or after `len`.
    ///
    /// Used to roll a session back after a mid-forward error: appends happen
    /// layer by layer before the later projections run, so a failed forward can
    /// leave rows behind without advancing the caller's position.
    pub fn truncate(&mut self, len: usize) {
        let target = len * self.kv_dim();
        for layer in 0..self.n_layer {
            self.k[layer].truncate(target);
            self.v[layer].truncate(target);
        }
        self.len = self.len.min(len);
    }

    /// Drop all cached positions.
    pub fn reset(&mut self) {
        for layer in 0..self.n_layer {
            self.k[layer].clear();
            self.v[layer].clear();
        }
        self.len = 0;
    }

    /// Approximate resident bytes.
    pub fn bytes(&self) -> usize {
        let rows: usize = self.k.iter().map(|v| v.len()).sum();
        2 * rows * std::mem::size_of::<f32>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn appends_and_reads_rows() {
        let mut cache = KvCache::new(2, 2, 4);
        cache.reserve(8);
        let k = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let v = [9.0f32; 8];
        cache.append(0, &k, &v);
        cache.append(1, &k, &v);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.key(0, 0), &k);
        assert_eq!(cache.value(1, 0), &v);
        cache.append(0, &k, &v);
        cache.append(1, &k, &v);
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.key(0, 1), &k);
    }

    #[test]
    fn truncate_drops_trailing_positions() {
        let mut cache = KvCache::new(2, 1, 2);
        for i in 0..3 {
            let k = [i as f32, i as f32 + 0.5];
            cache.append(0, &k, &k);
            cache.append(1, &k, &k);
        }
        assert_eq!(cache.len(), 3);
        cache.truncate(1);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.key(0, 0), &[0.0, 0.5]);
        assert_eq!(cache.key(1, 0), &[0.0, 0.5]);
        // A no-op truncate and an over-long truncate are safe.
        cache.truncate(1);
        assert_eq!(cache.len(), 1);
        cache.truncate(99);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.key(0, 0), &[0.0, 0.5]);
    }

    #[test]
    fn reset_clears_everything() {
        let mut cache = KvCache::new(1, 1, 2);
        cache.append(0, &[1.0, 2.0], &[3.0, 4.0]);
        cache.reset();
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.bytes(), 0);
    }
}
