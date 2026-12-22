//! Native Python extension module (`trammel._native`) backed by `trammel-vm`,
//! `pyo3 = "0.30.1"`, `pyo3-arrow = "0.21.0"`, and `arrow = "60.2"`.

use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes};
use pyo3_arrow::PyRecordBatch;
use trammel_bpe::VocabTrie;
use trammel_env::{ColumnSchema, PatchBoundaryMode, TableSchema, ToolParamSpec, ToolSpec};
use trammel_ir::{DataType, NO_ID, decode};
use trammel_vm::{TrammelVm, compute_pruned_prob_mass};

/// Precompiled byte-level BPE radix trie shareable across matchers.
#[pyclass(name = "VocabTrie")]
#[derive(Clone)]
pub struct PyVocabTrie {
    inner: Arc<VocabTrie>,
}

#[pymethods]
impl PyVocabTrie {
    /// Builds a `VocabTrie` from a list of raw token `bytes` objects.
    #[new]
    fn new(tokens: Vec<Vec<u8>>) -> Self {
        Self {
            inner: Arc::new(VocabTrie::from_tokens(&tokens)),
        }
    }

    /// Returns the total vocabulary size.
    #[getter]
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    /// Returns the packed `int32` word count (`ceil(vocab_size / 32)`).
    #[getter]
    fn bitmask_i32_len(&self) -> usize {
        self.inner.vocab_size().div_ceil(32)
    }

    /// Returns the raw byte slice for `token_id`.
    fn token_bytes<'py>(&self, py: Python<'py>, token_id: u32) -> Bound<'py, PyBytes> {
        PyBytes::new(py, self.inner.token_bytes(token_id))
    }
}

/// Verified `TrammelIR v1` module wrapper exposed to Python.
#[pyclass(name = "CompiledIr")]
#[derive(Clone)]
pub struct PyCompiledIr {
    raw_bytes: Vec<u8>,
    state_count: usize,
    table_count: usize,
    tool_count: usize,
}

#[pymethods]
impl PyCompiledIr {
    /// Decodes and CRC32C-verifies a `TrammelIR v1` binary payload.
    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        let module = decode(data).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self {
            raw_bytes: data.to_vec(),
            state_count: module.states.len(),
            table_count: module.tables.len(),
            tool_count: module.tools.len(),
        })
    }

    /// Returns the number of automaton states.
    #[getter]
    fn state_count(&self) -> usize {
        self.state_count
    }

    /// Returns the number of SQL tables in the catalog.
    #[getter]
    fn table_count(&self) -> usize {
        self.table_count
    }

    /// Returns the number of MCP/SDK tools in the catalog.
    #[getter]
    fn tool_count(&self) -> usize {
        self.tool_count
    }
}

type SqlColArg = (String, String, bool);
type SqlTableArg = (String, Vec<SqlColArg>);
type ToolParamArg = (String, String, bool);
type ToolSpecArg = (String, Option<u32>, Option<u32>, Vec<ToolParamArg>);

/// Stateful binding-aware constrained-decoding matcher with XGrammar/vLLM/SGLang parity.
#[pyclass(name = "TrammelMatcher")]
pub struct PyTrammelMatcher {
    vm: TrammelVm,
    mask_scratch: Vec<i32>,
}

#[pymethods]
impl PyTrammelMatcher {
    /// Constructs a matcher from a CRC32C-verified `CompiledIr` and `VocabTrie`.
    #[staticmethod]
    fn from_ir(vocab: &PyVocabTrie, ir: &PyCompiledIr) -> PyResult<Self> {
        let vm = TrammelVm::from_ir_bytes(Arc::clone(&vocab.inner), &ir.raw_bytes)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mask_scratch = vec![0i32; vm.bitmask_i32_len()];
        Ok(Self { vm, mask_scratch })
    }

    /// Constructs a `PatchEnv` matcher over `(path, content)` workspace files.
    #[staticmethod]
    #[pyo3(signature = (vocab, files, file_idx = 0, mode = "whole_line"))]
    fn patch(
        vocab: &PyVocabTrie,
        files: Vec<(String, String)>,
        file_idx: usize,
        mode: &str,
    ) -> PyResult<Self> {
        let boundary = match mode {
            "whole_line" => PatchBoundaryMode::WholeLineSearch,
            "exact_end" => PatchBoundaryMode::ExactAnchoredToEnd,
            "any_substring" => PatchBoundaryMode::AnySubstring,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown patch mode: {other}"
                )));
            }
        };
        let vm = TrammelVm::patch(Arc::clone(&vocab.inner), &files, file_idx, boundary);
        let mask_scratch = vec![0i32; vm.bitmask_i32_len()];
        Ok(Self { vm, mask_scratch })
    }

    /// Constructs a `RelationalSchemaEnv` SQL matcher from `(table_name, [(col, type_name, nullable)])`.
    #[staticmethod]
    fn sql(vocab: &PyVocabTrie, tables: Vec<SqlTableArg>) -> PyResult<Self> {
        let mut schemas = Vec::with_capacity(tables.len());
        for (name, cols) in tables {
            let mut columns = Vec::with_capacity(cols.len());
            for (cname, ctype, nullable) in cols {
                let dt = parse_dtype(&ctype)?;
                columns.push(ColumnSchema {
                    name: cname,
                    data_type: dt,
                    nullable,
                });
            }
            schemas.push(TableSchema { name, columns });
        }
        let vm = TrammelVm::sql(Arc::clone(&vocab.inner), schemas);
        let mask_scratch = vec![0i32; vm.bitmask_i32_len()];
        Ok(Self { vm, mask_scratch })
    }

    /// Constructs a `TypedToolCatalogEnv` matcher from `(tool_name, required_handle_or_none, return_handle_or_none, [(param, dtype, required)])`.
    #[staticmethod]
    fn tools(vocab: &PyVocabTrie, specs: Vec<ToolSpecArg>, num_types: usize) -> PyResult<Self> {
        let mut resolved = Vec::with_capacity(specs.len());
        for (idx, (name, req_h, ret_h, params)) in specs.into_iter().enumerate() {
            let mut pspecs = Vec::with_capacity(params.len());
            for (pname, ptype, required) in params {
                pspecs.push(ToolParamSpec {
                    name: pname,
                    data_type: parse_dtype(&ptype)?,
                    required,
                    ref_type_id: NO_ID,
                    enum_values: Vec::new(),
                });
            }
            resolved.push(ToolSpec {
                tool_id: idx as u32,
                name,
                return_type_id: ret_h.unwrap_or(NO_ID),
                required_handle_type_id: req_h.unwrap_or(NO_ID),
                params: pspecs,
            });
        }
        let vm = TrammelVm::tools(Arc::clone(&vocab.inner), resolved, num_types);
        let mask_scratch = vec![0i32; vm.bitmask_i32_len()];
        Ok(Self { vm, mask_scratch })
    }

    /// Returns the vocabulary size.
    #[getter]
    fn vocab_size(&self) -> usize {
        self.vm.vocab_size()
    }

    /// Returns the number of packed `int32` words required for a bitmask row.
    #[getter]
    fn bitmask_i32_len(&self) -> usize {
        self.vm.bitmask_i32_len()
    }

    /// Returns active `endpos` cardinality in `PatchEnv` mode (`0` outside `SEARCH`).
    #[getter]
    fn endpos_count(&self) -> u32 {
        self.vm.endpos_count()
    }

    /// Returns unique 0-based byte end offset in `PatchEnv` mode when `endpos_count == 1`.
    #[getter]
    fn unique_endpos_offset(&self) -> Option<usize> {
        self.vm.unique_endpos_offset()
    }

    /// Fills a preallocated little-endian `bytearray` of `4 * ceil(vocab_size / 32)` bytes
    /// and returns `(allowed_vocab_count, latency_ns)`.
    fn fill_next_token_bitmask_into(
        &mut self,
        buf: &Bound<'_, PyByteArray>,
    ) -> PyResult<(u32, u64)> {
        let stats = self
            .vm
            .fill_next_token_bitmask(&mut self.mask_scratch)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let needed_bytes = self.mask_scratch.len() * 4;
        if buf.len() < needed_bytes {
            return Err(PyValueError::new_err(format!(
                "bitmask bytearray too small: need {needed_bytes} bytes, got {}",
                buf.len()
            )));
        }
        // SAFETY: `PyByteArray` is exclusively accessed under the Python GIL while writing bytes.
        let dst = unsafe { buf.as_bytes_mut() };
        for (i, &w) in self.mask_scratch.iter().enumerate() {
            dst[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        Ok((stats.allowed_vocab_count, stats.latency_ns))
    }

    /// Returns packed little-endian `int32` bitmask as a Python `list[int]`.
    fn fill_next_token_bitmask_list(&mut self) -> PyResult<Vec<i32>> {
        self.vm
            .fill_next_token_bitmask(&mut self.mask_scratch)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(self.mask_scratch.clone())
    }

    /// Accepts a vocabulary token ID and advances the attribute automaton.
    fn accept_token(&mut self, token_id: u32) -> PyResult<bool> {
        Ok(self.vm.accept_token(token_id).is_ok())
    }

    /// Accepts a token ID and records exact pruned probability mass in `step_trace.v1`.
    fn accept_token_with_logits(&mut self, token_id: u32, logits: Vec<f32>) -> PyResult<f32> {
        let rec = self
            .vm
            .accept_token_with_logits(token_id, &logits)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(rec.pruned_prob_mass)
    }

    /// Accepts a raw UTF-8 string.
    fn accept_string(&mut self, text: &str) -> bool {
        self.vm.accept_string(text).is_ok()
    }

    /// Returns deterministic multi-token jump-forward continuation if uniquely forced.
    fn find_jump_forward_string(&self) -> Option<String> {
        self.vm.find_jump_forward_string()
    }

    /// Returns true once the constrained stream has legally terminated.
    fn is_terminated(&self) -> bool {
        self.vm.is_terminated()
    }

    /// Rolls back `num_tokens` committed steps via the undo trail.
    fn rollback(&mut self, num_tokens: usize) -> usize {
        self.vm.rollback(num_tokens)
    }

    /// Forks the matcher into an independent clone sharing the compiled `VocabTrie`.
    fn fork(&self) -> Self {
        Self {
            vm: self.vm.clone(),
            mask_scratch: vec![0i32; self.vm.bitmask_i32_len()],
        }
    }

    /// Resets the matcher back to step 0.
    fn reset(&mut self) {
        self.vm.reset();
    }

    /// Exports the recorded `trammel.step_trace.v1` log as a zero-copy Arrow `RecordBatch`
    /// supporting the Arrow PyCapsule Interface via `pyo3-arrow`.
    fn export_step_trace_arrow(&self) -> PyResult<PyRecordBatch> {
        let batch = self
            .vm
            .trace()
            .to_record_batch()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PyRecordBatch::new(batch))
    }

    /// Serializes the recorded `trammel.step_trace.v1` log as an Apache Arrow IPC stream.
    fn export_step_trace_ipc<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let ipc = self
            .vm
            .trace()
            .to_arrow_ipc()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PyBytes::new(py, &ipc))
    }
}

/// Computes exact `(z_valid, pruned_prob_mass)` from raw logits and packed `int32` bitmask.
#[pyfunction]
fn pruned_prob_mass(logits: Vec<f32>, packed_mask: Vec<i32>) -> (f64, f64) {
    compute_pruned_prob_mass(&logits, &packed_mask)
}

fn parse_dtype(name: &str) -> PyResult<DataType> {
    match name.to_ascii_lowercase().as_str() {
        "int" | "int64" | "i64" => Ok(DataType::Int64),
        "float" | "float64" | "f64" => Ok(DataType::Float64),
        "text" | "str" | "string" | "utf8" => Ok(DataType::Text),
        "bool" | "boolean" => Ok(DataType::Bool),
        "timestamp" | "timestamp_ns" => Ok(DataType::TimestampNs),
        "binary" | "bytes" => Ok(DataType::Binary),
        "json" => Ok(DataType::Json),
        "any" => Ok(DataType::Any),
        other => Err(PyValueError::new_err(format!("unsupported dtype: {other}"))),
    }
}

/// Native extension entry point imported as `trammel._native`.
#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyVocabTrie>()?;
    m.add_class::<PyCompiledIr>()?;
    m.add_class::<PyTrammelMatcher>()?;
    m.add_function(wrap_pyfunction!(pruned_prob_mass, m)?)?;
    Ok(())
}
