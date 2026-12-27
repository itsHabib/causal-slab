//! Direct conversion between Python objects and the same Rust engine as the CLI.
#![forbid(unsafe_code)]
use context_mmu_core::{ContextMMU, EngineConfig, Solver, Turn};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pythonize::{PythonizeError, depythonize, pythonize};
use std::collections::BTreeMap;

fn invalid(error: PythonizeError) -> PyErr {
    PyValueError::new_err(error.to_string())
}

#[pyclass(module = "context_mmu._native")]
struct NativeEngine {
    inner: ContextMMU,
}

#[pymethods]
impl NativeEngine {
    #[new]
    fn new(py: Python<'_>, config: &Bound<'_, PyAny>) -> PyResult<Self> {
        let config: EngineConfig = depythonize(config).map_err(invalid)?;
        let inner = py
            .detach(move || ContextMMU::new(config))
            .map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        turn: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let turn: Turn = depythonize(turn).map_err(invalid)?;
        let row = py
            .detach(|| self.inner.step(turn))
            .map_err(PyValueError::new_err)?;
        Ok(pythonize(py, &row)?)
    }
    fn pack<'py>(
        &self,
        py: Python<'py>,
        budget: usize,
        scores: BTreeMap<String, f64>,
        satisfied: BTreeMap<String, usize>,
        solver: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let solver: Solver = depythonize(solver).map_err(invalid)?;
        let plan = py
            .detach(|| {
                self.inner
                    .mipmap()
                    .pack(budget, &scores, &satisfied, solver)
            })
            .map_err(PyValueError::new_err)?;
        Ok(pythonize(py, &plan)?)
    }
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NativeEngine>()?;
    Ok(())
}
