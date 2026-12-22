//! Undo-trail-backed live environments for `trammel`.

#![forbid(unsafe_code)]

pub mod relational_env;
pub mod suffix_patch;
pub mod symbol_env;
pub mod tool_env;
pub mod trail;

pub use relational_env::{ColumnSchema, RelationalSchemaEnv, TableSchema};
pub use suffix_patch::{PatchBoundaryMode, PatchPhase, SuffixAutomaton, SuffixAutomatonFileEnv};
pub use symbol_env::{MemberSpec, SymbolScopeEnv, TypeSpec};
pub use tool_env::{ToolParamSpec, ToolSpec, TypedToolCatalogEnv};
pub use trail::{BranchId, TrailArena};
