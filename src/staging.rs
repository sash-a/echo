//! Two upfront contiguous staging banks for scattered replay samplers.

use std::cell::{Cell, UnsafeCell};

use crate::host_pinning::{self, CudaApi, PinError, Region};
use crate::ring_buf::RingBuffer;

/// Consumer-only ping-pong staging buffers holding `2 * batch_size * bytes_per_sample`
/// bytes across `2 * num_arrays` fixed allocations.
pub struct PingPongStaging {
    buffers: [Vec<UnsafeCell<Vec<u8>>>; 2],
    slot_bytes: Vec<usize>,
    batch_size: usize,
    active: Cell<usize>,
    pinned_with: Option<CudaApi>,
}

impl PingPongStaging {
    pub fn new(slot_bytes: Vec<usize>, batch_size: usize) -> Self {
        assert!(batch_size > 0, "batch_size must be > 0");
        assert!(!slot_bytes.is_empty(), "slot_bytes must not be empty");

        let make_bank = || -> Vec<UnsafeCell<Vec<u8>>> {
            slot_bytes
                .iter()
                .map(|&bytes| UnsafeCell::new(vec![0u8; bytes * batch_size]))
                .collect()
        };

        Self {
            buffers: [make_bank(), make_bank()],
            slot_bytes,
            batch_size,
            active: Cell::new(1),
            pinned_with: None,
        }
    }

    /// Flip to the inactive bank and gather `slots` array-major into it.
    pub fn gather(&self, ring: &RingBuffer, slots: &[usize]) -> Vec<(usize, usize)> {
        debug_assert_eq!(slots.len(), self.batch_size);
        debug_assert_eq!(ring.slot_bytes(), self.slot_bytes.as_slice());

        // Starting `active` at 1 ensures the first gather writes into bank 0.
        let next = 1 - self.active.get();
        self.active.set(next);
        let bank = &self.buffers[next];

        let mut arrays = Vec::with_capacity(self.slot_bytes.len());
        for (a, &bytes) in self.slot_bytes.iter().enumerate() {
            // SAFETY: only the single consumer thread calls `gather`, so `bank[a]` is uniquely borrowed.
            let dst_vec = unsafe { &mut *bank[a].get() };
            let dst_ptr = dst_vec.as_mut_ptr();
            for (i, &slot) in slots.iter().enumerate() {
                // SAFETY: committed `slots` are disjoint from writers and `dst_vec` has `batch_size * bytes` capacity.
                unsafe {
                    let src_ptr = ring.slot_ref(slot, a).as_ptr();
                    std::ptr::copy_nonoverlapping(src_ptr, dst_ptr.add(i * bytes), bytes);
                }
            }
            arrays.push((dst_ptr as usize, slots.len() * bytes));
        }
        arrays
    }

    /// Page-lock all `2 * num_arrays` staging buffers with all-or-nothing rollback.
    pub fn pin_with(&mut self, api: CudaApi) -> Result<(), PinError> {
        // SAFETY: regions are owned, never reallocated, and unregistered by `Drop`.
        unsafe { host_pinning::pin_all(&api, &self.regions())? };
        self.pinned_with = Some(api);
        Ok(())
    }

    fn regions(&self) -> Vec<Region> {
        self.buffers
            .iter()
            .flat_map(|bank| bank.iter())
            .map(|cell| {
                // SAFETY: called only from `&mut self` (`pin_with`/`Drop`), so no concurrent mutation exists.
                let buf = unsafe { &*cell.get() };
                Region {
                    ptr: buf.as_ptr() as *mut u8,
                    len: buf.len(),
                }
            })
            .collect()
    }
}

// Safety: only the single consumer thread accesses `buffers` and `active`.
unsafe impl Sync for PingPongStaging {}
// Safety: all buffers are heap-allocated and owned; moving between threads is safe.
unsafe impl Send for PingPongStaging {}

impl Drop for PingPongStaging {
    fn drop(&mut self) {
        let Some(api) = self.pinned_with else {
            return;
        };
        // Safety: `pinned_with` is `Some` only after `pin_with` registered these regions.
        unsafe { host_pinning::unpin_all(&api, &self.regions()) };
    }
}
