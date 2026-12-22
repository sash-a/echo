use numpy::PyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::rate_limiter::RatioLimiter;
use crate::sampler::default_headroom;

#[pyclass(name = "TcpTransport", frozen)]
pub struct PyTcpTransport {
    pub(crate) port: u16,
    pub(crate) num_threads: usize,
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
    pub(crate) keys: Option<Py<PyArray1<u64>>>,
    pub(crate) probabilities: Option<Py<PyArray1<f64>>>,
    pub(crate) priorities: Option<Py<PyArray1<f64>>>,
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

pub(crate) fn resolve_headroom(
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
        None => default_headroom(chunk_size, batch_size, ratio_spi)
            .ok_or_else(|| PyValueError::new_err("computed write_headroom overflow"))?,
    };
    if capacity.checked_add(headroom).is_none() {
        return Err(PyValueError::new_err("capacity + write_headroom overflow"));
    }
    Ok(headroom)
}

fn validate_min_size(
    min_size: i64,
    is_replay: bool,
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
    if is_replay && min_size < batch_size {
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

pub(crate) fn build_rate_limiter(
    rate_limiter: Option<&Bound<'_, PyAny>>,
    is_replay: bool,
    batch_size: usize,
    chunk_size: usize,
    capacity: usize,
) -> PyResult<(Option<RatioLimiter>, Option<f64>)> {
    let Some(rl) = rate_limiter else {
        return Ok((None, None));
    };
    if let Ok(m) = rl.cast::<PyMinSize>() {
        let min_size = validate_min_size(
            m.borrow().min_size_to_sample,
            is_replay,
            batch_size,
            chunk_size,
            capacity,
        )?;
        return Ok((Some(RatioLimiter::min_size(min_size)), None));
    }
    let r = rl.cast::<PySampleToInsertRatio>().map_err(|_| {
        PyValueError::new_err("rate_limiter must be MinSize or SampleToInsertRatio")
    })?;
    let r = r.borrow();
    let min_size = validate_min_size(
        r.min_size_to_sample,
        is_replay,
        batch_size,
        chunk_size,
        capacity,
    )?;
    if !r.samples_per_insert.is_finite() || r.samples_per_insert <= 0.0 {
        return Err(PyValueError::new_err(
            "samples_per_insert must be finite and > 0",
        ));
    }
    let min_error_buffer = (batch_size as f64).max((chunk_size as f64) * r.samples_per_insert);
    if !r.error_buffer.is_finite() || r.error_buffer < min_error_buffer {
        return Err(PyValueError::new_err(format!(
            "error_buffer ({}) must be finite and >= max(batch_size, chunk_size * samples_per_insert) ({min_error_buffer})",
            r.error_buffer
        )));
    }
    let center = (min_size as f64) * r.samples_per_insert;
    if !center.is_finite() || !(center - r.error_buffer).is_finite() || !(center + r.error_buffer).is_finite() {
        return Err(PyValueError::new_err(
            "samples_per_insert and error_buffer overflow rate limiter bounds",
        ));
    }
    Ok((
        Some(RatioLimiter::sample_to_insert_ratio(
            r.samples_per_insert,
            min_size,
            r.error_buffer,
        )),
        Some(r.samples_per_insert),
    ))
}
