use pyo3::prelude::*;

pub mod array_spec;
pub mod host_pinning;
pub mod ingress;
pub mod insert;
pub mod metrics;
mod py_bindings;
pub mod rate_limiter;
pub mod ring_buf;
pub mod sampler;
pub mod staging;
pub mod store;
pub mod sum_tree;
pub mod transport;

use py_bindings::{
    PyFifo, PyHistSnapshot, PyMinSize, PyPrioritised, PySampleInfo, PySampleToInsertRatio,
    PyServer, PyTcpTransport, PyUniform,
};

#[pymodule]
fn echo(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyServer>()?;
    m.add_class::<PyTcpTransport>()?;
    m.add_class::<PyFifo>()?;
    m.add_class::<PyUniform>()?;
    m.add_class::<PyPrioritised>()?;
    m.add_class::<PyMinSize>()?;
    m.add_class::<PySampleToInsertRatio>()?;
    m.add_class::<PySampleInfo>()?;
    m.add_class::<PyHistSnapshot>()?;
    Ok(())
}
