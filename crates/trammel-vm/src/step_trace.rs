//! Quotient probability distortion tracking and `trammel.step_trace.v1` Arrow IPC export.

#[cfg(feature = "arrow")]
use std::sync::Arc;

#[cfg(feature = "arrow")]
use arrow_array::RecordBatch;
#[cfg(feature = "arrow")]
use arrow_array::builder::{BinaryBuilder, Float32Builder, UInt32Builder, UInt64Builder};
#[cfg(feature = "arrow")]
use arrow_ipc::writer::StreamWriter;
#[cfg(feature = "arrow")]
use arrow_schema::{DataType, Field, Schema};

use trammel_bpe::bitset::packed_i32_get;

/// Canonical cross-repo schema name for `panegrid` consumption.
pub const STEP_TRACE_SCHEMA_NAME: &str = "trammel.step_trace.v1";

/// Single decode-step audit entry conforming to `trammel.step_trace.v1`.
#[derive(Debug, Clone, PartialEq)]
pub struct StepTraceRecord {
    /// Zero-based decode step index.
    pub step_idx: u32,
    /// Accepted token ID.
    pub token_id: u32,
    /// Raw byte representation of the accepted token.
    pub token_bytes: Vec<u8>,
    /// Cardinality of the legal token set prior to sampling this step.
    pub allowed_vocab_count: u32,
    /// Exact pruned probability mass `1 - sum_{t in Valid} P(t | prefix)` in `[0.0, 1.0]`.
    pub pruned_prob_mass: f32,
    /// Bytes skipped deterministically by `find_jump_forward_string()` at this step.
    pub jump_forward_bytes: u32,
    /// Elapsed nanoseconds inside `fill_next_token_bitmask`.
    pub mask_latency_ns: u64,
}

/// Computes exact `(z_valid, pruned_prob_mass)` from raw logits and a packed `i32` bitmask.
///
/// Uses max-shift log-sum-exp in `f64` so extreme logits remain numerically stable.
#[must_use]
pub fn compute_pruned_prob_mass(logits: &[f32], packed_mask: &[i32]) -> (f64, f64) {
    if logits.is_empty() {
        return (0.0, 1.0);
    }
    let mut max_logit = f64::NEG_INFINITY;
    for &l in logits {
        let lf = f64::from(l);
        if lf.is_finite() && lf > max_logit {
            max_logit = lf;
        }
    }
    if !max_logit.is_finite() {
        return (0.0, 1.0);
    }

    let mut total_exp = 0.0f64;
    let mut valid_exp = 0.0f64;
    for (tid, &l) in logits.iter().enumerate() {
        let lf = f64::from(l);
        if !lf.is_finite() {
            continue;
        }
        let e = (lf - max_logit).exp();
        total_exp += e;
        if packed_i32_get(packed_mask, tid as u32) {
            valid_exp += e;
        }
    }

    if total_exp <= 0.0 {
        return (0.0, 1.0);
    }
    let z_valid = (valid_exp / total_exp).clamp(0.0, 1.0);
    let pruned = (1.0 - z_valid).clamp(0.0, 1.0);
    (z_valid, pruned)
}

/// Append-only decode trace buffer convertible to Arrow `trammel.step_trace.v1`.
#[derive(Debug, Clone, Default)]
pub struct StepTraceLog {
    records: Vec<StepTraceRecord>,
}

impl StepTraceLog {
    /// Creates an empty trace log.
    #[must_use]
    pub fn new() -> Self {
        Self {
            records: Vec::new(),
        }
    }

    /// Appends a single step audit entry.
    pub fn push(&mut self, rec: StepTraceRecord) {
        self.records.push(rec);
    }

    /// Returns all recorded entries.
    #[must_use]
    pub fn records(&self) -> &[StepTraceRecord] {
        &self.records
    }

    /// Clears recorded entries.
    pub fn clear(&mut self) {
        self.records.clear();
    }

    /// Computes mean pruned probability mass across recorded steps.
    #[must_use]
    pub fn mean_pruned_mass(&self) -> f64 {
        if self.records.is_empty() {
            return 0.0;
        }
        let sum: f64 = self
            .records
            .iter()
            .map(|r| f64::from(r.pruned_prob_mass))
            .sum();
        sum / (self.records.len() as f64)
    }

    /// Computes total jump-forward bytes emitted across the episode.
    #[must_use]
    pub fn total_jump_forward_bytes(&self) -> u64 {
        self.records
            .iter()
            .map(|r| u64::from(r.jump_forward_bytes))
            .sum()
    }

    /// Returns the canonical Apache Arrow schema matching `CROSS_REPO_CONTRACTS.md` verbatim.
    #[cfg(feature = "arrow")]
    #[must_use]
    pub fn arrow_schema() -> Schema {
        Schema::new(vec![
            Field::new("step_idx", DataType::UInt32, false),
            Field::new("token_id", DataType::UInt32, false),
            Field::new("token_bytes", DataType::Binary, false),
            Field::new("allowed_vocab_count", DataType::UInt32, false),
            Field::new("pruned_prob_mass", DataType::Float32, false),
            Field::new("jump_forward_bytes", DataType::UInt32, false),
            Field::new("mask_latency_ns", DataType::UInt64, false),
        ])
    }

    /// Materializes recorded entries into an Apache Arrow `RecordBatch`.
    #[cfg(feature = "arrow")]
    pub fn to_record_batch(&self) -> Result<RecordBatch, arrow_schema::ArrowError> {
        let n = self.records.len();
        let mut step_idx = UInt32Builder::with_capacity(n);
        let mut token_id = UInt32Builder::with_capacity(n);
        let mut token_bytes = BinaryBuilder::with_capacity(n, n * 8);
        let mut allowed_vocab_count = UInt32Builder::with_capacity(n);
        let mut pruned_prob_mass = Float32Builder::with_capacity(n);
        let mut jump_forward_bytes = UInt32Builder::with_capacity(n);
        let mut mask_latency_ns = UInt64Builder::with_capacity(n);

        for r in &self.records {
            step_idx.append_value(r.step_idx);
            token_id.append_value(r.token_id);
            token_bytes.append_value(&r.token_bytes);
            allowed_vocab_count.append_value(r.allowed_vocab_count);
            pruned_prob_mass.append_value(r.pruned_prob_mass);
            jump_forward_bytes.append_value(r.jump_forward_bytes);
            mask_latency_ns.append_value(r.mask_latency_ns);
        }

        RecordBatch::try_new(
            Arc::new(Self::arrow_schema()),
            vec![
                Arc::new(step_idx.finish()),
                Arc::new(token_id.finish()),
                Arc::new(token_bytes.finish()),
                Arc::new(allowed_vocab_count.finish()),
                Arc::new(pruned_prob_mass.finish()),
                Arc::new(jump_forward_bytes.finish()),
                Arc::new(mask_latency_ns.finish()),
            ],
        )
    }

    /// Serializes recorded entries into an Apache Arrow IPC stream buffer.
    #[cfg(feature = "arrow")]
    pub fn to_arrow_ipc(&self) -> Result<Vec<u8>, arrow_schema::ArrowError> {
        let batch = self.to_record_batch()?;
        let mut buf = Vec::new();
        {
            let mut writer = StreamWriter::try_new(&mut buf, batch.schema().as_ref())?;
            writer.write(&batch)?;
            writer.finish()?;
        }
        Ok(buf)
    }
}
