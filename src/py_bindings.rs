use std::path::PathBuf;
use std::sync::Arc;

use numpy::npyffi::{
    flags::{NPY_ARRAY_ALIGNED, NPY_ARRAY_C_CONTIGUOUS},
    types::{npy_intp, NPY_TYPES},
    NpyTypes, PY_ARRAY_API,
};
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBool;

use crate::array_spec::ArraySpec;
use crate::ingress::DrainerPool;
use crate::metrics::Metrics;
use crate::rate_limiter::{RateLimiter, RatioLimiter, Unconstrained};
use crate::sampler::{
    default_headroom_for_ratio, default_uniform_headroom, Fifo, Prioritised, Sampler, Uniform,
};
use crate::store::{Store, StoreOps};
use crate::transport::{self, TcpTransport};

#[pyclass(name = "TcpTransport", frozen)]
pub struct PyTcpTransport {
    port: u16,
    num_threads: usize,
}

#[pymethods]
impl PyTcpTransport {
    #[new]
    #[pyo3(signature = (port, num_threads = 8))]
    fn new(port: u16, num_threads: usize) -> Self {
        Self { port, num_threads }
    }
}

/// Configuration for the zero-copy blocking FIFO queue sampler.
#[pyclass(name = "Fifo", frozen)]
pub struct PyFifo;

#[pymethods]
impl PyFifo {
    #[new]
    fn new() -> Self {
        Self
    }
}

/// Configuration for the without-replacement uniform replay sampler.
#[pyclass(name = "Uniform", frozen, get_all)]
pub struct PyUniform {
    pub sort_indices: bool,
    pub seed: Option<u64>,
}

#[pymethods]
impl PyUniform {
    #[new]
    #[pyo3(signature = (sort_indices = false, seed = None))]
    fn new(sort_indices: bool, seed: Option<u64>) -> Self {
        Self { sort_indices, seed }
    }
}

/// Configuration for the without-replacement prioritised replay sampler.
#[pyclass(name = "Prioritised", frozen, get_all)]
pub struct PyPrioritised {
    pub priority_exponent: f64,
    pub sort_indices: bool,
    pub seed: Option<u64>,
}

#[pymethods]
impl PyPrioritised {
    #[new]
    #[pyo3(signature = (priority_exponent = 1.0, sort_indices = false, seed = None))]
    fn new(priority_exponent: f64, sort_indices: bool, seed: Option<u64>) -> PyResult<Self> {
        if !priority_exponent.is_finite() || priority_exponent < 0.0 {
            return Err(PyValueError::new_err(
                "priority_exponent must be finite and >= 0",
            ));
        }
        Ok(Self {
            priority_exponent,
            sort_indices,
            seed,
        })
    }
}

enum SamplerConfig {
    Fifo,
    Uniform {
        sort_indices: bool,
        seed: Option<u64>,
    },
    Prioritised {
        priority_exponent: f64,
        sort_indices: bool,
        seed: Option<u64>,
    },
}

/// Configuration for a warm-up gate blocking sampling until `min_size_to_sample`
/// live committed transitions exist.
#[pyclass(name = "MinSize", frozen, get_all)]
pub struct PyMinSize {
    pub min_size_to_sample: i64,
}

#[pymethods]
impl PyMinSize {
    #[new]
    fn new(min_size_to_sample: i64) -> Self {
        Self { min_size_to_sample }
    }
}

/// Configuration for item-level sample-to-insert ratio pacing.
#[pyclass(name = "SampleToInsertRatio", frozen, get_all)]
pub struct PySampleToInsertRatio {
    pub samples_per_insert: f64,
    pub min_size_to_sample: i64,
    pub error_buffer: f64,
}

#[pymethods]
impl PySampleToInsertRatio {
    #[new]
    fn new(samples_per_insert: f64, min_size_to_sample: i64, error_buffer: f64) -> Self {
        Self {
            samples_per_insert,
            min_size_to_sample,
            error_buffer,
        }
    }
}

enum RateLimiterConfig {
    Unconstrained,
    MinSize {
        min_size_to_sample: i64,
    },
    SampleToInsertRatio {
        samples_per_insert: f64,
        min_size_to_sample: i64,
        error_buffer: f64,
    },
}

/// Histogram percentiles (ns) exposed to Python. Mirrors
/// `metrics::HistSnapshot`.
#[pyclass(name = "HistSnapshot", frozen, get_all, skip_from_py_object)]
#[derive(Clone, Copy, Default)]
pub struct PyHistSnapshot {
    pub count: u64,
    pub min_ns: u64,
    pub max_ns: u64,
    pub mean_ns: f64,
    pub p50_ns: u64,
    pub p90_ns: u64,
    pub p99_ns: u64,
}

impl From<crate::metrics::HistSnapshot> for PyHistSnapshot {
    fn from(h: crate::metrics::HistSnapshot) -> Self {
        Self {
            count: h.count,
            min_ns: h.min_ns,
            max_ns: h.max_ns,
            mean_ns: h.mean_ns,
            p50_ns: h.p50_ns,
            p90_ns: h.p90_ns,
            p99_ns: h.p99_ns,
        }
    }
}

/// Snapshot of backpressure + throughput metrics returned with every sample.
///
/// The histogram fields and CAS counters are populated only when the
/// `detailed-metrics` build feature is enabled; otherwise they come back as
/// zero-valued `HistSnapshot`s / zero counters.
#[pyclass(name = "SampleInfo", frozen)]
pub struct PySampleInfo {
    // --- always on (health) ---
    #[pyo3(get)]
    pub store_size: usize,
    #[pyo3(get)]
    pub active_connections: usize,
    #[pyo3(get)]
    pub queue_depth_sum: usize,
    #[pyo3(get)]
    pub queue_depth_max: usize,
    #[pyo3(get)]
    pub push_blocked_count: u64,
    #[pyo3(get)]
    pub samples_inserted_total: u64,
    #[pyo3(get)]
    pub notify_count: u64,

    // --- detailed (zero unless feature enabled) ---
    #[pyo3(get)]
    pub cas_success_total: u64,
    #[pyo3(get)]
    pub cas_failure_total: u64,
    #[pyo3(get)]
    pub reservation_retries_total: u64,
    #[pyo3(get)]
    pub drain_round: PyHistSnapshot,
    #[pyo3(get)]
    pub memcpy: PyHistSnapshot,
    #[pyo3(get)]
    pub queue_dwell: PyHistSnapshot,

    // --- replay metadata (None on Fifo) ---
    keys: Option<Py<PyArray1<u64>>>,
    probabilities: Option<Py<PyArray1<f64>>>,
    priorities: Option<Py<PyArray1<f64>>>,
}

#[pymethods]
impl PySampleInfo {
    #[getter]
    fn keys(&self, py: Python<'_>) -> Option<Py<PyArray1<u64>>> {
        self.keys.as_ref().map(|a| a.clone_ref(py))
    }

    #[getter]
    fn probabilities(&self, py: Python<'_>) -> Option<Py<PyArray1<f64>>> {
        self.probabilities.as_ref().map(|a| a.clone_ref(py))
    }

    #[getter]
    fn priorities(&self, py: Python<'_>) -> Option<Py<PyArray1<f64>>> {
        self.priorities.as_ref().map(|a| a.clone_ref(py))
    }
}

/// Return type of `_Server.sample()`: per-array uint8 views + a SampleInfo.
type SampleOut<'py> = (Vec<Bound<'py, PyArray1<u8>>>, Py<PySampleInfo>);

#[pyclass(name = "_Server")]
pub struct PyServer {
    store: Arc<dyn StoreOps>,
    slot_bytes: Vec<usize>,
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
        num_buffers = None,
        num_drainers = 8,
        producer_queue_size = 8,
        pin_host_memory = false,
        capacity = None,
        chunk_size = None,
        write_headroom = None,
        sampler = None,
        rate_limiter = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        shapes: Vec<Vec<usize>>,
        dtype_sizes: Vec<usize>,
        batch_size: i64,
        transport: Option<&Bound<'_, PyAny>>,
        num_buffers: Option<i64>,
        num_drainers: usize,
        producer_queue_size: usize,
        pin_host_memory: bool,
        capacity: Option<i64>,
        chunk_size: Option<i64>,
        write_headroom: Option<i64>,
        sampler: Option<&Bound<'_, PyAny>>,
        rate_limiter: Option<&Bound<'_, PyAny>>,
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

        let sampler_cfg = match sampler {
            None => SamplerConfig::Fifo,
            Some(s) if s.cast::<PyFifo>().is_ok() => SamplerConfig::Fifo,
            Some(s) if s.cast::<PyUniform>().is_ok() => {
                let u = s.cast::<PyUniform>()?.borrow();
                SamplerConfig::Uniform {
                    sort_indices: u.sort_indices,
                    seed: u.seed,
                }
            }
            Some(s) => {
                let p = s.cast::<PyPrioritised>().map_err(|_| {
                    PyValueError::new_err("sampler must be Fifo, Uniform, or Prioritised")
                })?;
                let p = p.borrow();
                SamplerConfig::Prioritised {
                    priority_exponent: p.priority_exponent,
                    sort_indices: p.sort_indices,
                    seed: p.seed,
                }
            }
        };

        let limiter_cfg = match rate_limiter {
            None => RateLimiterConfig::Unconstrained,
            Some(rl) if rl.cast::<PyMinSize>().is_ok() => {
                let m = rl.cast::<PyMinSize>()?.borrow();
                RateLimiterConfig::MinSize {
                    min_size_to_sample: m.min_size_to_sample,
                }
            }
            Some(rl) => {
                let r = rl.cast::<PySampleToInsertRatio>().map_err(|_| {
                    PyValueError::new_err(
                        "rate_limiter must be MinSize or SampleToInsertRatio",
                    )
                })?;
                let r = r.borrow();
                RateLimiterConfig::SampleToInsertRatio {
                    samples_per_insert: r.samples_per_insert,
                    min_size_to_sample: r.min_size_to_sample,
                    error_buffer: r.error_buffer,
                }
            }
        };

        let capacity = match (capacity, num_buffers) {
            (Some(_), Some(_)) => {
                return Err(PyValueError::new_err(
                    "cannot specify both capacity and num_buffers",
                ));
            }
            (Some(c), None) => {
                if c <= 0 {
                    return Err(PyValueError::new_err("capacity must be > 0"));
                }
                c as usize
            }
            (None, nb) => {
                let nb = nb.unwrap_or(3);
                if nb < 2 {
                    return Err(PyValueError::new_err("num_buffers must be >= 2"));
                }
                batch_size
                    .checked_mul(nb as usize)
                    .ok_or_else(|| PyValueError::new_err("capacity overflow"))?
            }
        };

        let default_chunk = match sampler_cfg {
            SamplerConfig::Fifo => batch_size,
            SamplerConfig::Uniform { .. } | SamplerConfig::Prioritised { .. } => 64.min(batch_size),
        };
        let chunk_size = match chunk_size {
            Some(cs) if cs <= 0 => return Err(PyValueError::new_err("chunk_size must be > 0")),
            Some(cs) => cs as usize,
            None => default_chunk,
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

        let (limiter, ratio_spi) = validate_rate_limiter(
            &limiter_cfg,
            &sampler_cfg,
            batch_size,
            chunk_size,
            capacity,
        )?;

        let specs: Vec<ArraySpec> = shapes
            .into_iter()
            .zip(dtype_sizes)
            .map(|(shape, dtype_size)| ArraySpec::new(shape, dtype_size))
            .collect();
        let slot_bytes: Vec<usize> = specs.iter().map(ArraySpec::num_bytes).collect();
        let transport_specs = specs.clone();
        let metrics = Metrics::new(num_drainers);

        match sampler_cfg {
            SamplerConfig::Fifo => {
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
                build_for_limiter(
                    py,
                    specs,
                    batch_size,
                    capacity,
                    Fifo::new(batch_size),
                    limiter,
                    transport,
                    transport_specs,
                    num_drainers,
                    producer_queue_size,
                    pin_host_memory,
                    metrics,
                )
            }
            SamplerConfig::Uniform { sort_indices, seed } => {
                let headroom =
                    resolve_headroom(capacity, write_headroom, chunk_size, batch_size, ratio_spi)?;
                let sampler = Uniform::new(
                    slot_bytes,
                    batch_size,
                    capacity,
                    chunk_size,
                    headroom,
                    sort_indices,
                    seed,
                );
                build_for_limiter(
                    py,
                    specs,
                    batch_size,
                    capacity,
                    sampler,
                    limiter,
                    transport,
                    transport_specs,
                    num_drainers,
                    producer_queue_size,
                    pin_host_memory,
                    metrics,
                )
            }
            SamplerConfig::Prioritised {
                priority_exponent,
                sort_indices,
                seed,
            } => {
                let headroom =
                    resolve_headroom(capacity, write_headroom, chunk_size, batch_size, ratio_spi)?;
                let sampler = Prioritised::new(
                    slot_bytes,
                    batch_size,
                    capacity,
                    chunk_size,
                    headroom,
                    priority_exponent,
                    sort_indices,
                    seed,
                );
                build_for_limiter(
                    py,
                    specs,
                    batch_size,
                    capacity,
                    sampler,
                    limiter,
                    transport,
                    transport_specs,
                    num_drainers,
                    producer_queue_size,
                    pin_host_memory,
                    metrics,
                )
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

    /// Whether the server's sampler supports per-sample priorities.
    fn has_priorities(&self) -> bool {
        self.store.has_priorities()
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
                if p.is_instance_of::<PyBool>() {
                    return Err(PyValueError::new_err("priority must not be a bool"));
                }
                let val: f64 = p.extract()?;
                if !val.is_finite() || val < 0.0 {
                    return Err(PyValueError::new_err("priority must be finite and >= 0"));
                }
                Some(val)
            }
        };
        if data.len() != self.slot_bytes.len() {
            return Err(PyValueError::new_err(format!(
                "expected {} arrays, got {}",
                self.slot_bytes.len(),
                data.len()
            )));
        }
        let mut total_bytes = 0usize;
        for (i, (leaf, &expected)) in data.iter().zip(&self.slot_bytes).enumerate() {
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
        let keys_vec = keys.to_vec()?;
        let prios_vec = priorities.to_vec()?;
        self.store
            .update_priorities(keys_vec, prios_vec)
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

fn resolve_headroom(
    capacity: usize,
    write_headroom: Option<i64>,
    chunk_size: usize,
    batch_size: usize,
    ratio_spi: Option<f64>,
) -> PyResult<usize> {
    let headroom = match write_headroom {
        Some(wh) if wh <= 0 => return Err(PyValueError::new_err("write_headroom must be > 0")),
        Some(wh) => {
            let wh = wh as usize;
            if !wh.is_multiple_of(chunk_size) {
                return Err(PyValueError::new_err(format!(
                    "write_headroom ({wh}) must be a multiple of chunk_size ({chunk_size})"
                )));
            }
            wh
        }
        None => match ratio_spi {
            Some(spi) => default_headroom_for_ratio(chunk_size, batch_size, spi)
                .ok_or_else(|| PyValueError::new_err("computed write_headroom overflow"))?,
            None => default_uniform_headroom(chunk_size, batch_size),
        },
    };
    if capacity.checked_add(headroom).is_none() {
        return Err(PyValueError::new_err("capacity + write_headroom overflow"));
    }
    Ok(headroom)
}

fn validate_min_size(
    min_size: i64,
    sampler_cfg: &SamplerConfig,
    batch_size: usize,
    chunk_size: usize,
    capacity: usize,
) -> PyResult<usize> {
    if min_size < 0 || (min_size as usize) < chunk_size {
        return Err(PyValueError::new_err(format!(
            "min_size_to_sample ({min_size}) must be >= chunk_size ({chunk_size})"
        )));
    }
    let min_size = min_size as usize;
    if matches!(
        sampler_cfg,
        SamplerConfig::Uniform { .. } | SamplerConfig::Prioritised { .. }
    ) && min_size < batch_size
    {
        return Err(PyValueError::new_err(format!(
            "min_size_to_sample ({min_size}) must be >= batch_size ({batch_size})"
        )));
    }
    if min_size > capacity {
        return Err(PyValueError::new_err(format!(
            "min_size_to_sample ({min_size}) must be <= capacity ({capacity})"
        )));
    }
    Ok(min_size)
}

fn validate_rate_limiter(
    limiter_cfg: &RateLimiterConfig,
    sampler_cfg: &SamplerConfig,
    batch_size: usize,
    chunk_size: usize,
    capacity: usize,
) -> PyResult<(Option<RatioLimiter>, Option<f64>)> {
    match *limiter_cfg {
        RateLimiterConfig::Unconstrained => Ok((None, None)),
        RateLimiterConfig::MinSize { min_size_to_sample } => {
            let min_size =
                validate_min_size(min_size_to_sample, sampler_cfg, batch_size, chunk_size, capacity)?;
            Ok((Some(RatioLimiter::min_size(min_size)), None))
        }
        RateLimiterConfig::SampleToInsertRatio {
            samples_per_insert,
            min_size_to_sample,
            error_buffer,
        } => {
            let min_size =
                validate_min_size(min_size_to_sample, sampler_cfg, batch_size, chunk_size, capacity)?;
            if !samples_per_insert.is_finite() || samples_per_insert <= 0.0 {
                return Err(PyValueError::new_err(
                    "samples_per_insert must be finite and > 0",
                ));
            }
            let min_error_buffer =
                (batch_size as f64).max((chunk_size as f64) * samples_per_insert);
            if !error_buffer.is_finite() || error_buffer < min_error_buffer {
                return Err(PyValueError::new_err(format!(
                    "error_buffer ({error_buffer}) must be finite and >= max(batch_size, chunk_size * samples_per_insert) ({min_error_buffer})"
                )));
            }
            let center = (min_size as f64) * samples_per_insert;
            let min_diff = center - error_buffer;
            let max_diff = center + error_buffer;
            if !center.is_finite() || !min_diff.is_finite() || !max_diff.is_finite() {
                return Err(PyValueError::new_err(
                    "samples_per_insert and error_buffer overflow rate limiter bounds",
                ));
            }
            Ok((
                Some(RatioLimiter::sample_to_insert_ratio(
                    samples_per_insert,
                    min_size,
                    error_buffer,
                )),
                Some(samples_per_insert),
            ))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_for_limiter<S: Sampler + 'static>(
    py: Python<'_>,
    specs: Vec<ArraySpec>,
    batch_size: usize,
    capacity: usize,
    sampler: S,
    rate_limiter: Option<RatioLimiter>,
    transport: Option<&Bound<'_, PyAny>>,
    transport_specs: Vec<ArraySpec>,
    num_drainers: usize,
    producer_queue_size: usize,
    pin_host_memory: bool,
    metrics: Arc<Metrics>,
) -> PyResult<PyServer> {
    match rate_limiter {
        None => build_py_server(
            py,
            Store::new(
                specs,
                batch_size,
                capacity,
                sampler,
                Unconstrained,
                Some(metrics.clone()),
            ),
            transport,
            transport_specs,
            num_drainers,
            producer_queue_size,
            pin_host_memory,
            metrics,
        ),
        Some(rl) => build_py_server(
            py,
            Store::new(
                specs,
                batch_size,
                capacity,
                sampler,
                rl,
                Some(metrics.clone()),
            ),
            transport,
            transport_specs,
            num_drainers,
            producer_queue_size,
            pin_host_memory,
            metrics,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_py_server<S: Sampler + 'static, L: RateLimiter + 'static>(
    py: Python<'_>,
    mut store: Store<S, L>,
    transport: Option<&Bound<'_, PyAny>>,
    transport_specs: Vec<ArraySpec>,
    num_drainers: usize,
    producer_queue_size: usize,
    pin_host_memory: bool,
    metrics: Arc<Metrics>,
) -> PyResult<PyServer> {
    // The guarantee: if this constructor returns, every DMA source buffer is
    // registered. Anything short of that raises, so a workload can never be
    // measured against a pinning path that silently did nothing.
    if pin_host_memory {
        // Holding the GIL across a CUDA call would also let echo deadlock
        // against a thread that holds a CUDA lock and wants the GIL.
        let roots = cuda_vendor_roots(py);
        py.detach(|| store.pin_host_memory(&roots))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    }
    let slot_bytes: Vec<usize> = store.specs().iter().map(ArraySpec::num_bytes).collect();
    let store = Arc::new(store);

    // Drainer pool + transport are only needed when there's a network
    // transport; in-process submit() skips both and writes directly.
    let (drainer_pool, boxed_transport) = match transport {
        Some(t) => {
            let pool = Arc::new(DrainerPool::new(
                store.clone(),
                num_drainers,
                producer_queue_size,
                metrics.clone(),
            ));
            let boxed: Box<dyn transport::Transport> = if let Ok(tcp) = t.cast::<PyTcpTransport>() {
                let tcp = tcp.borrow();
                Box::new(TcpTransport::new(
                    tcp.num_threads,
                    pool.clone(),
                    transport_specs,
                    tcp.port,
                    store.has_priorities(),
                ))
            } else {
                return Err(PyValueError::new_err("transport must be TcpTransport"));
            };
            (Some(pool), Some(boxed))
        }
        None => (None, None),
    };
    let store: Arc<dyn StoreOps> = store;

    Ok(PyServer {
        store,
        slot_bytes,
        drainer_pool,
        transport: boxed_transport,
        metrics,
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
