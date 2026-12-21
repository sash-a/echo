//! Raw ring buffer backing store for pytree samples.
//!
//! NOT thread-safe on its own. `RingBuffer` uses `UnsafeCell` for interior
//! mutability and exposes unsynchronized slot/range accessors; callers must
//! ensure disjoint concurrent access (e.g. via `Store`).

use std::cell::UnsafeCell;
use std::path::PathBuf;

use crate::host_pinning::{self, CudaApi, PinError, Region};

pub struct RingBuffer {
    /// One contiguous buffer per array in the flattened pytree.
    buffers: Vec<UnsafeCell<Vec<u8>>>,
    /// Bytes per slot for each array.
    slot_bytes: Vec<usize>,
    /// Total number of slots.
    capacity: usize,
    /// Runtime these buffers are registered with; `Some` cues `Drop` to unpin.
    pinned_with: Option<CudaApi>,
}

impl RingBuffer {
    /// Create a new ring buffer with `capacity` slots.
    /// Panics if `capacity == 0` or `slot_bytes` is empty.
    pub fn new(slot_bytes: Vec<usize>, capacity: usize) -> Self {
        assert!(capacity > 0, "capacity must be > 0");
        assert!(!slot_bytes.is_empty(), "slot_bytes must not be empty");

        let buffers: Vec<UnsafeCell<Vec<u8>>> = slot_bytes
            .iter()
            .map(|&bytes| UnsafeCell::new(vec![0u8; bytes * capacity]))
            .collect();

        Self {
            buffers,
            slot_bytes,
            capacity,
            pinned_with: None,
        }
    }

    /// Page-lock every buffer for DMA transfers. All or nothing: a partial
    /// failure rolls back before returning the error.
    pub fn pin_host_memory(&mut self, cuda_vendor_roots: &[PathBuf]) -> Result<(), PinError> {
        self.pin_with(*host_pinning::api(cuda_vendor_roots)?)
    }

    /// Like [`Self::pin_host_memory`] against a caller-supplied CUDA API.
    pub fn pin_with(&mut self, api: CudaApi) -> Result<(), PinError> {
        // SAFETY: buffers are never reallocated and `Drop` unregisters them.
        unsafe { host_pinning::pin_all(&api, &self.regions())? };
        self.pinned_with = Some(api);
        Ok(())
    }

    fn regions(&self) -> Vec<Region> {
        self.buffers
            .iter()
            .map(|cell| {
                let buf = unsafe { &*cell.get() };
                Region {
                    ptr: buf.as_ptr() as *mut u8,
                    len: buf.len(),
                }
            })
            .collect()
    }

    pub fn slot_bytes(&self) -> &[usize] {
        &self.slot_bytes
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn num_arrays(&self) -> usize {
        self.slot_bytes.len()
    }

    /// Mutable pointer to a slot's array data.
    ///
    /// # Safety
    /// Caller must ensure `slot < capacity`, `array_idx < num_arrays`, and
    /// exclusive access to `(array_idx, slot)`.
    pub unsafe fn slot_mut(&self, slot: usize, array_idx: usize) -> *mut u8 {
        debug_assert!(
            slot < self.capacity,
            "slot {slot} out of bounds (capacity {})",
            self.capacity
        );
        debug_assert!(
            array_idx < self.slot_bytes.len(),
            "array_idx {array_idx} out of bounds"
        );
        let offset = slot * self.slot_bytes[array_idx];
        (*self.buffers[array_idx].get()).as_mut_ptr().add(offset)
    }

    /// Immutable view into a slot's array data.
    pub fn slot_ref(&self, slot: usize, array_idx: usize) -> &[u8] {
        debug_assert!(
            slot < self.capacity,
            "slot {slot} out of bounds (capacity {})",
            self.capacity
        );
        debug_assert!(
            array_idx < self.slot_bytes.len(),
            "array_idx {array_idx} out of bounds"
        );
        let bytes = self.slot_bytes[array_idx];
        let offset = slot * bytes;
        let buf = unsafe { &*self.buffers[array_idx].get() };
        &buf[offset..offset + bytes]
    }

    /// Raw pointer and byte length for a contiguous range of slots in one array.
    pub fn range_ptr(&self, array_idx: usize, start: usize, count: usize) -> (usize, usize) {
        debug_assert!(
            start + count <= self.capacity,
            "range must not wrap: start={start} count={count} capacity={}",
            self.capacity
        );
        let bytes = self.slot_bytes[array_idx];
        let offset = start * bytes;
        let buf = unsafe { &*self.buffers[array_idx].get() };
        let ptr = buf.as_ptr().wrapping_add(offset);
        (ptr as usize, count * bytes)
    }
}

// SAFETY: callers guarantee disjoint slot access and commit-before-read ordering.
unsafe impl Sync for RingBuffer {}

// SAFETY: all allocations are owned; transferring between threads is safe.
unsafe impl Send for RingBuffer {}

impl Drop for RingBuffer {
    fn drop(&mut self) {
        let Some(api) = self.pinned_with else {
            return;
        };
        // SAFETY: `pinned_with` is `Some` only after `pin_with` registered these regions.
        unsafe { host_pinning::unpin_all(&api, &self.regions()) };
    }
}
