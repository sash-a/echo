//! Consumer-owned `f64` sum tree supporting `O(log R)` updates and prefix sampling.

/// Binary segment tree over `ring_capacity` non-negative `f64` leaf weights.
pub struct SumTree {
    ring_capacity: usize,
    tree_cap: usize,
    nodes: Box<[f64]>,
    mutations: usize,
    rebuild_every: usize,
}

impl SumTree {
    /// Allocate a zero-initialized sum tree with `ring_capacity` active leaves.
    pub fn new(ring_capacity: usize) -> Self {
        assert!(ring_capacity > 0, "ring_capacity must be > 0");
        let tree_cap = ring_capacity.next_power_of_two().max(1);
        Self {
            ring_capacity,
            tree_cap,
            nodes: vec![0.0; 2 * tree_cap].into_boxed_slice(),
            mutations: 0,
            rebuild_every: ring_capacity.max(1024),
        }
    }

    /// Set the weight of `slot` and recompute ancestor sums bottom-up.
    #[inline]
    pub fn set(&mut self, slot: usize, weight: f64) {
        debug_assert!(slot < self.ring_capacity);
        debug_assert!(weight.is_finite() && weight >= 0.0);

        let mut idx = self.tree_cap + slot;
        self.nodes[idx] = weight;
        // Recompute parent sums directly to avoid subtraction cancellation drift.
        while idx > 1 {
            idx >>= 1;
            let left = idx << 1;
            self.nodes[idx] = self.nodes[left] + self.nodes[left | 1];
        }

        self.mutations += 1;
        if self.mutations >= self.rebuild_every {
            self.rebuild();
        }
    }

    /// Total weight across all live leaves.
    #[inline]
    pub fn total(&self) -> f64 {
        self.nodes[1]
    }

    /// Rebuild all internal nodes bottom-up from the leaves to clear drift.
    pub fn rebuild(&mut self) {
        for idx in (1..self.tree_cap).rev() {
            let left = idx << 1;
            self.nodes[idx] = self.nodes[left] + self.nodes[left | 1];
        }
        self.mutations = 0;
    }

    /// Find the leaf whose cumulative weight interval contains `target`.
    /// Returns `None` if the walk hits a zero-weight or padding leaf.
    #[inline]
    pub fn sample_prefix(&self, target: f64) -> Option<usize> {
        let mut idx = 1;
        let mut rem = target;
        while idx < self.tree_cap {
            let left = idx << 1;
            let left_sum = self.nodes[left];
            if rem < left_sum {
                idx = left;
            } else {
                rem -= left_sum;
                idx = left | 1;
            }
        }
        let slot = idx - self.tree_cap;
        if slot >= self.ring_capacity || self.nodes[idx] <= 0.0 {
            return None;
        }
        Some(slot)
    }
}
