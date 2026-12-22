//! Safe Rust attribute-automaton logit VM for `trammel`.

#![forbid(unsafe_code)]

pub mod engine;
pub mod ir_runner;
pub mod patch_vm;
pub mod sql_vm;
pub mod step_trace;
pub mod symbol_vm;
pub mod tool_vm;

pub use engine::{MaskStats, TrammelMode, TrammelVm, VmError};
pub use ir_runner::IrVm;
pub use patch_vm::PatchVm;
pub use sql_vm::SqlVm;
pub use step_trace::{
    STEP_TRACE_SCHEMA_NAME, StepTraceLog, StepTraceRecord, compute_pruned_prob_mass,
};
pub use symbol_vm::SymbolVm;
pub use tool_vm::ToolVm;
