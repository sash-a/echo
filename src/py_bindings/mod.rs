mod config;

pub use config::{
    PyFifo, PyHistSnapshot, PyMinSize, PyPrioritised, PySampleInfo, PySampleToInsertRatio,
    PyTcpTransport, PyUniform,
};

use std::future::Future;
use std::path::PathBuf;
use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};

use numpy::npyffi::{
    flags::{NPY_ARRAY_ALIGNED, NPY_ARRAY_C_CONTIGUOUS},
    types::{npy_intp, NPY_TYPES},
    NpyTypes, PY_ARRAY_API,
};
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyFloat;

use crate::array_spec::ArraySpec;
use crate::ingress::DrainerPool;
use crate::metrics::Metrics;
use crate::rate_limiter::{RateLimiter, RatioLimiter, Unconstrained};
use crate::sampler::{Fifo, Prioritised, Sampler, Uniform};
use crate::store::{ConsumerView, Store};
use crate::transport::{self, TcpTransport};

use config::{build_rate_limiter, resolve_headroom};

/// Type-erasure seam because PyO3 `#[pyclass]` cannot be generic over `<S, L>`.
trait StoreOps: Send + Sync {
    fn size(&self) -> usize;
    fn has_priorities(&self) -> bool;
    fn slot_bytes(&self) -> &[usize];
    fn sample(&self) -> Option<ConsumerView>;
    fn submit(&self, sample: &[u8], priority: Option<f64>);
    fn update_priorities(&self, keys: Vec<u64>, priorities: Vec<f64>) -> Result<(), &'static str>;
    fn shutdown(&self);
}

impl<S: Sampler, L: RateLimiter> StoreOps for Store<S, L> {
    fn size(&self) -> usize {
        Store::size(self)
    }

    fn has_priorities(&self) -> bool {
        S::HAS_PRIORITIES
    }

    fn slot_bytes(&self) -> &[usize] {
        Store::slot_bytes(self)
    }

    fn sample(&self) -> Option<ConsumerView> {
        Store::sample(self)
    }

    fn submit(&self, sample: &[u8], priority: Option<f64>) {
        let prios = S::HAS_PRIORITIES.then_some([priority]);
        block_on(Store::insert(
            self,
            &[sample],
            prios.as_ref().map(|p| p.as_slice()),
            None,
        ));
    }

    fn update_priorities(&self, keys: Vec<u64>, priorities: Vec<f64>) -> Result<(), &'static str> {
        Store::update_priorities(self, keys, priorities)
    }

    fn shutdown(&self) {
        Store::shutdown(self);
    }
}

struct ServerOpts<'a, 'py> {
    specs: Vec<ArraySpec>,
    transport_specs: Vec<ArraySpec>,
    batch_size: usize,
    capacity: usize,
    transport: Option<&'a Bound<'py, PyAny>>,
    num_drainers: usize,
    producer_queue_size: usize,
    pin_host_memory: bool,
    metrics: Arc<Metrics>,
}

fn build_for_limiter<S: Sampler + 'static>(
    py: Python<'_>,
    opts: ServerOpts<'_, '_>,
    sampler: S,
    limiter: Option<RatioLimiter>,
) -> PyResult<PyServer> {
    match limiter {
        None => finish_server(py, opts, sampler, Unconstrained),
        Some(rl) => finish_server(py, opts, sampler, rl),
    }
}

fn finish_server<S: Sampler + 'static, L: RateLimiter + 'static>(
    py: Python<'_>,
    opts: ServerOpts<'_, '_>,
    sampler: S,
    limiter: L,
) -> PyResult<PyServer> {
    let mut store = Store::new(
        opts.specs,
        opts.batch_size,
        opts.capacity,
        sampler,
        limiter,
        Some(opts.metrics.clone()),
    );

    // The guarantee: if this constructor returns, every DMA source buffer is
    // registered. Anything short of that raises, so a workload can never be
    // measured against a pinning path that silently did nothing.
    if opts.pin_host_memory {
        // Holding the GIL across a CUDA call would also let echo deadlock
        // against a thread that holds a CUDA lock and wants the GIL.
        let roots = cuda_vendor_roots(py);
        py.detach(|| store.pin_host_memory(&roots))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    }
    let store = Arc::new(store);

    // Drainer pool + transport are only needed when there's a network
    // transport; in-process submit() skips both and writes directly.
    let (drainer_pool, boxed_transport) = match opts.transport {
        Some(t) => {
            let pool = Arc::new(DrainerPool::new(
                store.clone(),
                opts.num_drainers,
                opts.producer_queue_size,
                opts.metrics.clone(),
            ));
            let boxed: Box<dyn transport::Transport> = if let Ok(tcp) = t.cast::<PyTcpTransport>() {
                let tcp = tcp.borrow();
                Box::new(TcpTransport::new(
                    tcp.num_threads,
                    pool.clone(),
                    opts.transport_specs,
                    tcp.port,
                    S::HAS_PRIORITIES,
                ))
            } else {
                return Err(PyValueError::new_err("transport must be TcpTransport"));
            };
            (Some(pool), Some(boxed))
        }
        None => (None, None),
    };

    Ok(PyServer {
        store,
        drainer_pool,
        transport: boxed_transport,
        metrics: opts.metrics,
    })
}

/// Return type of `_Server.sample()`: per-array uint8 views + a SampleInfo.
type SampleOut<'py> = (Vec<Bound<'py, PyArray1<u8>>>, Py<PySampleInfo>);

#[pyclass(name = "_Server")]
pub struct PyServer {
    store: Arc<dyn StoreOps>,
    drainer_pool: Option<Arc<DrainerPool>>,
    transport: Option<Box<dyn transport::Transport>>,
    metrics: Arc<Metrics>,
}

#[pymethods]
impl PyServer {
    #[new]
    #[pyo3(signature = (
        shapes,
        dtype_sizes,
        batch_size,
        transport = None,
        capacity = None,
        chunk_size = None,
        write_headroom = None,
        sampler = None,
        rate_limiter = None,
        num_drainers = 8,
        producer_queue_size = 8,
        pin_host_memory = false,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        shapes: Vec<Vec<usize>>,
        dtype_sizes: Vec<usize>,
        batch_size: i64,
        transport: Option<&Bound<'_, PyAny>>,
        capacity: Option<i64>,
        chunk_size: Option<i64>,
        write_headroom: Option<i64>,
        sampler: Option<&Bound<'_, PyAny>>,
        rate_limiter: Option<&Bound<'_, PyAny>>,
        num_drainers: usize,
        producer_queue_size: usize,
        pin_host_memory: bool,
    ) -> PyResult<Self> {
        if shapes.len() != dtype_sizes.len() {
            return Err(PyValueError::new_err(
                "shapes and dtype_sizes must have same length",
            ));
        }
        if batch_size <= 0 {
            return Err(PyValueError::new_err("batch_size must be > 0"));
        }
        let batch_size = batch_size as usize;

        let is_replay = match sampler {
            None => false,
            Some(s) if s.cast::<PyFifo>().is_ok() => false,
            Some(s) if s.cast::<PyUniform>().is_ok() || s.cast::<PyPrioritised>().is_ok() => true,
            Some(_) => {
                return Err(PyValueError::new_err(
                    "sampler must be Fifo, Uniform, or Prioritised",
                ));
            }
        };

        let capacity = match capacity {
            Some(c) if c <= 0 => return Err(PyValueError::new_err("capacity must be > 0")),
            Some(c) => c as usize,
            None => batch_size
                .checked_mul(3)
                .ok_or_else(|| PyValueError::new_err("capacity overflow"))?,
        };
        let chunk_size = match chunk_size {
            Some(cs) if cs <= 0 => return Err(PyValueError::new_err("chunk_size must be > 0")),
            Some(cs) => cs as usize,
            None if is_replay => 64.min(batch_size),
            None => batch_size,
        };

        if capacity < batch_size {
            return Err(PyValueError::new_err(format!(
                "capacity ({capacity}) must be >= batch_size ({batch_size})"
            )));
        }
        if capacity < 2 * chunk_size {
            return Err(PyValueError::new_err(format!(
                "capacity ({capacity}) must be >= 2 * chunk_size ({})",
                2 * chunk_size
            )));
        }
        if !capacity.is_multiple_of(chunk_size) {
            return Err(PyValueError::new_err(format!(
                "capacity ({capacity}) must be a multiple of chunk_size ({chunk_size})"
            )));
        }

        let (limiter, ratio_spi) =
            build_rate_limiter(rate_limiter, is_replay, batch_size, chunk_size, capacity)?;

        let specs: Vec<ArraySpec> = shapes
            .into_iter()
            .zip(dtype_sizes)
            .map(|(shape, dtype_size)| ArraySpec::new(shape, dtype_size))
            .collect();
        let slot_bytes: Vec<usize> = specs.iter().map(ArraySpec::num_bytes).collect();
        let transport_specs = specs.clone();

        let opts = ServerOpts {
            specs,
            transport_specs,
            batch_size,
            capacity,
            transport,
            num_drainers,
            producer_queue_size,
            pin_host_memory,
            metrics: Metrics::new(num_drainers),
        };

        match sampler {
            Some(s) if s.cast::<PyUniform>().is_ok() => {
                let u = s.cast::<PyUniform>()?.borrow();
                let headroom =
                    resolve_headroom(capacity, write_headroom, chunk_size, batch_size, ratio_spi)?;
                let uniform = Uniform::new(
                    slot_bytes,
                    batch_size,
                    capacity,
                    chunk_size,
                    headroom,
                    u.sort_indices,
                    u.seed,
                );
                build_for_limiter(py, opts, uniform, limiter)
            }
            Some(s) if s.cast::<PyPrioritised>().is_ok() => {
                let p = s.cast::<PyPrioritised>()?.borrow();
                let headroom =
                    resolve_headroom(capacity, write_headroom, chunk_size, batch_size, ratio_spi)?;
                let prioritised = Prioritised::new(
                    slot_bytes,
                    batch_size,
                    capacity,
                    chunk_size,
                    headroom,
                    p.priority_exponent,
                    p.sort_indices,
                    p.seed,
                );
                build_for_limiter(py, opts, prioritised, limiter)
            }
            _ => {
                if chunk_size != batch_size {
                    return Err(PyValueError::new_err(format!(
                        "chunk_size ({chunk_size}) must equal batch_size ({batch_size}) for Fifo"
                    )));
                }
                if write_headroom.is_some() {
                    return Err(PyValueError::new_err(
                        "write_headroom is not supported for Fifo",
                    ));
                }
                build_for_limiter(py, opts, Fifo::new(batch_size), limiter)
            }
        }
    }

    /// Start the transport (bind port, begin accepting connections).
    fn start(&self) -> PyResult<()> {
        let t = self.transport.as_ref().ok_or_else(|| {
            PyRuntimeError::new_err("no transport configured; pass TcpTransport to __init__")
        })?;
        t.start()
            .map_err(|e| PyRuntimeError::new_err(format!("failed to start transport: {e}")))
    }

    /// The port the transport is listening on, once started.
    #[getter]
    fn port(&self) -> PyResult<u16> {
        let t = self.transport.as_ref().ok_or_else(|| {
            PyRuntimeError::new_err("no transport configured; pass TcpTransport to __init__")
        })?;
        t.port()
            .ok_or_else(|| PyRuntimeError::new_err("transport not started; call start() first"))
    }

    /// Block until a batch is ready.
    ///
    /// Returns `(arrays, info)` where `arrays` is a list of uint8 numpy views
    /// into Rust-owned memory (invalidated on the next `sample` call), and
    /// `info` is a `SampleInfo` snapshot of backpressure metrics. Returns None
    /// on shutdown.
    fn sample<'py>(&self, py: Python<'py>) -> PyResult<Option<SampleOut<'py>>> {
        let store = self.store.clone();
        let view = py.detach(move || store.sample());

        let cv = match view {
            Some(cv) => cv,
            None => return Ok(None),
        };

        let arrays: Vec<Bound<'py, PyArray1<u8>>> = cv
            .arrays
            .iter()
            .map(|&(addr, len)| unsafe { array_view_u8(py, addr, len) })
            .collect::<PyResult<_>>()?;

        let info = PySampleInfo {
            store_size: self.store.size(),
            active_connections: self.metrics.active_connections(),
            queue_depth_sum: self.metrics.queue_depth_sum(),
            queue_depth_max: self.metrics.queue_depth_max(),
            push_blocked_count: self.metrics.push_blocked_count(),
            samples_inserted_total: self.metrics.samples_inserted_total(),
            notify_count: self.metrics.notify_count(),
            cas_success_total: self.metrics.cas_success_total(),
            cas_failure_total: self.metrics.cas_failure_total(),
            reservation_retries_total: self.metrics.reservation_retries_total(),
            drain_round: self.metrics.drain_round_aggregate().into(),
            memcpy: self.metrics.memcpy_aggregate().into(),
            queue_dwell: self.metrics.queue_dwell_aggregate().into(),
            keys: cv.keys.map(|v| PyArray1::from_vec(py, v).unbind()),
            probabilities: cv
                .probabilities
                .map(|v| PyArray1::from_vec(py, v).unbind()),
            priorities: cv.priorities.map(|v| PyArray1::from_vec(py, v).unbind()),
        };
        let info = Py::new(py, info)?;

        Ok(Some((arrays, info)))
    }

    /// Submit raw bytes for a sample (for in-process use / testing / benchmarking).
    /// Releases the GIL so multiple Python threads can submit concurrently.
    #[pyo3(signature = (data, priority = None))]
    fn submit(
        &self,
        py: Python<'_>,
        data: Vec<Vec<u8>>,
        priority: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let priority = match priority {
            None => None,
            Some(p) => {
                if !self.store.has_priorities() {
                    return Err(PyValueError::new_err(
                        "priority is only supported for Prioritised sampler",
                    ));
                }
                let val = p
                    .cast::<PyFloat>()
                    .map_err(|_| PyValueError::new_err("priority must be a float"))?
                    .value();
                if !val.is_finite() || val < 0.0 {
                    return Err(PyValueError::new_err("priority must be finite and >= 0"));
                }
                Some(val)
            }
        };
        let slot_bytes = self.store.slot_bytes();
        if data.len() != slot_bytes.len() {
            return Err(PyValueError::new_err(format!(
                "expected {} arrays, got {}",
                slot_bytes.len(),
                data.len()
            )));
        }
        let mut total_bytes = 0usize;
        for (i, (leaf, &expected)) in data.iter().zip(slot_bytes).enumerate() {
            if leaf.len() != expected {
                return Err(PyValueError::new_err(format!(
                    "array {i} has wrong byte length: got {}, expected {expected}",
                    leaf.len()
                )));
            }
            total_bytes += expected;
        }
        let store = self.store.clone();
        py.detach(move || {
            let payload: Vec<u8> = if data.len() == 1 {
                data.into_iter().next().unwrap()
            } else {
                let mut buf = Vec::with_capacity(total_bytes);
                for leaf in data {
                    buf.extend_from_slice(&leaf);
                }
                buf
            };
            store.submit(&payload, priority);
        });
        Ok(())
    }

    /// Queue priority updates for existing keys (Prioritised sampler only).
    fn update_priorities(
        &self,
        keys: PyReadonlyArray1<'_, u64>,
        priorities: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<()> {
        if !self.store.has_priorities() {
            return Err(PyRuntimeError::new_err(
                "update_priorities is only supported for Prioritised sampler",
            ));
        }
        self.store
            .update_priorities(keys.to_vec()?, priorities.to_vec()?)
            .map_err(PyValueError::new_err)
    }

    /// Reset the per-drainer timing histograms (memcpy, drain_round,
    /// queue_dwell). Counters and gauges are unchanged. Call at the boundary
    /// of a metrics window so the next `SampleInfo` reflects only events
    /// recorded after this call.
    fn reset_histograms(&self) {
        self.metrics.reset_histograms();
    }

    /// Signal shutdown: stops transport, drainer pool, then unblocks sample.
    fn shutdown(&self) {
        if let Some(t) = self.transport.as_ref() {
            t.shutdown();
        }
        if let Some(pool) = self.drainer_pool.as_ref() {
            pool.shutdown();
        }
        self.store.shutdown();
    }
}

struct ThreadWaker(std::thread::Thread);

impl Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}

thread_local! {
    static THREAD_WAKER: Waker = Waker::from(Arc::new(ThreadWaker(std::thread::current())));
}

fn block_on<F: Future>(fut: F) -> F::Output {
    let mut fut = pin!(fut);
    THREAD_WAKER.with(|waker| {
        let mut cx = Context::from_waker(waker);
        loop {
            match fut.as_mut().poll(&mut cx) {
                Poll::Ready(out) => return out,
                Poll::Pending => std::thread::park(),
            }
        }
    })
}

/// CUDA vendor package directories, for rung 2 of the resolution ladder. This
/// is how pinning finds a pip-installed runtime with no loader-path variable set.
///
/// `nvidia` is a namespace package, so `__path__` is an iterable of every
/// site-packages directory contributing to it. An absent or unusable package
/// just means that rung finds nothing.
fn cuda_vendor_roots(py: Python<'_>) -> Vec<PathBuf> {
    let Ok(vendor) = py.import("nvidia") else {
        return Vec::new();
    };
    let Ok(path) = vendor.getattr("__path__") else {
        return Vec::new();
    };
    let Ok(entries) = path.try_iter() else {
        return Vec::new();
    };
    entries
        .filter_map(|entry| entry.ok()?.extract::<PathBuf>().ok())
        .collect()
}

/// Create a 1-D uint8 numpy array that is a view into existing memory.
/// The array does NOT own the data (NPY_ARRAY_OWNDATA is not set).
/// The caller must ensure the memory remains valid for the array's lifetime.
unsafe fn array_view_u8<'py>(
    py: Python<'py>,
    addr: usize,
    len: usize,
) -> PyResult<Bound<'py, PyArray1<u8>>> {
    let subtype = PY_ARRAY_API.get_type_object(py, NpyTypes::PyArray_Type);
    let mut dims = [len as npy_intp];
    let flags = NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED;
    let arr_ptr = PY_ARRAY_API.PyArray_New(
        py,
        subtype,
        1,
        dims.as_mut_ptr(),
        NPY_TYPES::NPY_UBYTE as _,
        std::ptr::null_mut(), // strides -- null = C-contiguous
        addr as *mut std::ffi::c_void,
        1, // itemsize (bytes per element for uint8)
        flags,
        std::ptr::null_mut(), // obj
    );
    if arr_ptr.is_null() {
        return Err(PyRuntimeError::new_err("failed to create numpy view"));
    }
    Ok(Bound::from_owned_ptr(py, arr_ptr).cast_into_unchecked())
}
