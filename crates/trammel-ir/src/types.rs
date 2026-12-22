//! Core data structures representing a compiled TrammelIR v1 module.

/// Sentinel representing an absent optional ID (`u32::MAX`).
pub const NO_ID: u32 = u32::MAX;

/// Module header flag: SQL schema catalog is populated.
pub const IR_FLAG_HAS_SQL_SCHEMA: u16 = 1 << 0;
/// Module header flag: MCP/SDK tool catalog is populated.
pub const IR_FLAG_HAS_TOOL_CATALOG: u16 = 1 << 1;
/// Module header flag: polyglot receiver/module symbol scope is populated.
pub const IR_FLAG_HAS_SYMBOL_SCOPE: u16 = 1 << 2;
/// Module header flag: embedded patch file buffers are populated.
pub const IR_FLAG_HAS_PATCH_ENV: u16 = 1 << 3;

/// State flag: outgoing bitmask depends solely on `(state_id, return_state)` and is cacheable.
pub const FLAG_CONTEXT_INDEPENDENT: u8 = 1 << 0;
/// State flag: compiler identified a deterministic jump-forward hint at this state.
pub const FLAG_DETERMINISTIC_JUMP: u8 = 1 << 1;

/// Complete compiled TrammelIR v1 module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IrModule {
    /// Module-level feature flags.
    pub flags: u16,
    /// Entry automaton state ID.
    pub start_state: u32,
    /// Interned UTF-8 string table referenced by ID throughout the module.
    pub strings: Vec<String>,
    /// Polyglot type definitions (structs, modules, handles, primitives).
    pub types: Vec<TypeDef>,
    /// SQL DDL / Arrow JSON schema table definitions.
    pub tables: Vec<TableDef>,
    /// Typed MCP/SDK tool catalog definitions.
    pub tools: Vec<ToolDef>,
    /// Embedded workspace file buffers for PatchEnv compilation.
    pub patch_files: Vec<PatchFileDef>,
    /// Attribute-automaton / pushdown states and transitions.
    pub states: Vec<StateDef>,
    /// Optional metadata JSON string table index (`NO_ID` if absent).
    pub metadata_json_str: u32,
}

impl IrModule {
    /// Looks up a string in the intern table by ID.
    #[must_use]
    pub fn string(&self, id: u32) -> Option<&str> {
        self.strings.get(id as usize).map(String::as_str)
    }

    /// Interns a string and returns its table ID, reusing existing entries.
    pub fn intern(&mut self, value: impl Into<String>) -> u32 {
        let s = value.into();
        if let Some(pos) = self.strings.iter().position(|existing| existing == &s) {
            return pos as u32;
        }
        let id = self.strings.len() as u32;
        self.strings.push(s);
        id
    }
}

/// Kind tag for a polyglot type definition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TypeKind {
    /// Scalar primitive type.
    Primitive = 0,
    /// Struct or record type with fields and methods.
    Struct = 1,
    /// Module namespace exposing functions and constants.
    Module = 2,
    /// Opaque capability/session handle passed between dependent tools.
    Handle = 3,
    /// Homogeneous array or slice type.
    Array = 4,
    /// Nullable wrapper type.
    Nullable = 5,
    /// Wildcard top type.
    Any = 6,
}

impl TypeKind {
    pub(crate) fn from_u8(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::Primitive),
            1 => Some(Self::Struct),
            2 => Some(Self::Module),
            3 => Some(Self::Handle),
            4 => Some(Self::Array),
            5 => Some(Self::Nullable),
            6 => Some(Self::Any),
            _ => None,
        }
    }
}

/// Kind of member attached to a `TypeDef`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MemberKind {
    /// Data field or attribute.
    Field = 0,
    /// Callable method or module function.
    Method = 1,
}

impl MemberKind {
    pub(crate) fn from_u8(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::Field),
            1 => Some(Self::Method),
            _ => None,
        }
    }
}

/// A field or method belonging to a `TypeDef`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemberDef {
    /// String table ID of the member identifier.
    pub name_str: u32,
    /// Type ID of the field value or method return type.
    pub type_id: u32,
    /// Field vs. method tag.
    pub kind: MemberKind,
    /// Parameter type IDs for methods (empty for fields).
    pub param_type_ids: Vec<u32>,
}

/// A polyglot type or module definition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypeDef {
    /// Dense type identifier.
    pub type_id: u32,
    /// String table ID of the type name.
    pub name_str: u32,
    /// Structural kind of the type.
    pub kind: TypeKind,
    /// Fields and methods visible on receivers of this type.
    pub members: Vec<MemberDef>,
}

/// Column and parameter scalar/logical data type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum DataType {
    /// 64-bit signed integer.
    Int64 = 0,
    /// 64-bit IEEE-754 floating point.
    Float64 = 1,
    /// UTF-8 string.
    Text = 2,
    /// Boolean flag.
    Bool = 3,
    /// Nanosecond epoch timestamp.
    TimestampNs = 4,
    /// Raw byte buffer.
    Binary = 5,
    /// Nested JSON object or value.
    Json = 6,
    /// Untyped/polymorphic value.
    Any = 7,
}

impl DataType {
    pub(crate) fn from_u8(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::Int64),
            1 => Some(Self::Float64),
            2 => Some(Self::Text),
            3 => Some(Self::Bool),
            4 => Some(Self::TimestampNs),
            5 => Some(Self::Binary),
            6 => Some(Self::Json),
            7 => Some(Self::Any),
            _ => None,
        }
    }

    /// Returns whether `other` can be compared or assigned with `self` under SQL typing rules.
    #[must_use]
    pub fn is_compatible_with(self, other: Self) -> bool {
        if self == Self::Any || other == Self::Any || self == other {
            return true;
        }
        matches!(
            (self, other),
            (Self::Int64, Self::Float64) | (Self::Float64, Self::Int64)
        )
    }
}

/// Column definition inside a SQL / Arrow table schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColumnDef {
    /// String table ID of the column name.
    pub name_str: u32,
    /// Logical column data type.
    pub data_type: DataType,
    /// Whether NULL values are permitted.
    pub nullable: bool,
    /// Whether the column participates in the primary key.
    pub is_primary_key: bool,
}

/// SQL table or Arrow record-batch schema entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TableDef {
    /// Dense table identifier.
    pub table_id: u32,
    /// String table ID of the table name.
    pub name_str: u32,
    /// Ordered column definitions.
    pub columns: Vec<ColumnDef>,
}

/// Typed parameter for an MCP/SDK tool definition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParamDef {
    /// String table ID of the parameter key.
    pub name_str: u32,
    /// Parameter logical data type.
    pub data_type: DataType,
    /// Whether this argument must be emitted before closing the call object.
    pub required: bool,
    /// Optional dependent handle/type ID (`NO_ID` if unconstrained).
    pub ref_type_id: u32,
    /// Optional closed enum domain of string table IDs.
    pub enum_values: Vec<u32>,
}

/// Typed MCP/SDK tool catalog entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolDef {
    /// Dense tool identifier.
    pub tool_id: u32,
    /// String table ID of the tool name.
    pub name_str: u32,
    /// Type ID returned by invoking this tool (may be a `Handle` type).
    pub return_type_id: u32,
    /// Optional handle type ID that must already be bound in scope (`NO_ID` if none).
    pub required_handle_type_id: u32,
    /// Ordered parameter schema.
    pub params: Vec<ParamDef>,
}

/// Workspace file buffer embedded for PatchEnv compilation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PatchFileDef {
    /// String table ID of the workspace-relative file path.
    pub path_str: u32,
    /// String table ID of the full file content.
    pub content_str: u32,
}

/// Semantic role of an automaton state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum StateKind {
    /// Standard grammar control state.
    Normal = 0,
    /// Accepting end-of-stream state.
    Accept = 1,
    /// Inside a PatchEnv SEARCH block backed by SuffixAutomatonFileEnv.
    PatchSearch = 2,
    /// Inside a PatchEnv REPLACE block.
    PatchReplace = 3,
    /// Expecting a table or CTE identifier after FROM/JOIN.
    SqlFromTable = 4,
    /// Expecting a column or alias.column expression in SELECT.
    SqlSelectCol = 5,
    /// Expecting a column or alias.column expression in WHERE/ON.
    SqlWhereCol = 6,
    /// Expecting a tool name from TypedToolCatalogEnv.
    ToolName = 7,
    /// Expecting an argument key for the active tool.
    ToolArgKey = 8,
    /// Expecting an argument value for the active tool parameter.
    ToolArgVal = 9,
    /// Expecting an in-scope symbol identifier.
    SymbolIdent = 10,
    /// Expecting a field/method identifier after receiver dot.
    MemberAccess = 11,
    /// Self-looping byte-class wildcard state.
    WildcardLoop = 12,
}

impl StateKind {
    pub(crate) fn from_u8(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::Normal),
            1 => Some(Self::Accept),
            2 => Some(Self::PatchSearch),
            3 => Some(Self::PatchReplace),
            4 => Some(Self::SqlFromTable),
            5 => Some(Self::SqlSelectCol),
            6 => Some(Self::SqlWhereCol),
            7 => Some(Self::ToolName),
            8 => Some(Self::ToolArgKey),
            9 => Some(Self::ToolArgVal),
            10 => Some(Self::SymbolIdent),
            11 => Some(Self::MemberAccess),
            12 => Some(Self::WildcardLoop),
            _ => None,
        }
    }
}

/// Attribute-grammar effect executed on an undo-trail-backed environment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum EffectOp {
    /// Push a nested lexical/query scope.
    PushScope = 0,
    /// Pop the innermost lexical/query scope.
    PopScope = 1,
    /// Bind a symbol (`arg0`: name string ID, `arg1`: type ID).
    BindSymbol = 2,
    /// Require a symbol compatible with expected type (`arg0`: type ID, `arg1`: flags).
    RequireSymbol = 3,
    /// Require a member on receiver slot (`arg0`: receiver type/slot, `arg1`: expected type ID).
    RequireMember = 4,
    /// Bind a SQL alias (`arg0`: table ID, `arg1`: alias string ID).
    BindSqlAlias = 5,
    /// Require a SQL column (`arg0`: alias string ID or `NO_ID`, `arg1`: expected type ID).
    RequireSqlColumn = 6,
    /// Select active tool (`arg0`: tool ID, `arg1`: unused).
    BindToolName = 7,
    /// Mark active tool parameter emitted (`arg0`: tool ID, `arg1`: param index).
    RequireToolArg = 8,
    /// Enter PatchEnv SEARCH mode (`arg0`: file index, `arg1`: boundary mode).
    EnterPatchSearch = 9,
    /// Exit PatchEnv SEARCH mode.
    ExitPatchSearch = 10,
    /// Enter PatchEnv REPLACE mode (`arg0`: file index, `arg1`: unused).
    EnterPatchReplace = 11,
    /// Exit PatchEnv REPLACE mode.
    ExitPatchReplace = 12,
    /// Emit a compiler-derived deterministic jump-forward hint (`arg0`: string ID).
    EmitJumpHint = 13,
}

impl EffectOp {
    pub(crate) fn from_u8(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::PushScope),
            1 => Some(Self::PopScope),
            2 => Some(Self::BindSymbol),
            3 => Some(Self::RequireSymbol),
            4 => Some(Self::RequireMember),
            5 => Some(Self::BindSqlAlias),
            6 => Some(Self::RequireSqlColumn),
            7 => Some(Self::BindToolName),
            8 => Some(Self::RequireToolArg),
            9 => Some(Self::EnterPatchSearch),
            10 => Some(Self::ExitPatchSearch),
            11 => Some(Self::EnterPatchReplace),
            12 => Some(Self::ExitPatchReplace),
            13 => Some(Self::EmitJumpHint),
            _ => None,
        }
    }
}

/// Environment family queried by an `EnvGuard` transition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum EnvGuardKind {
    /// Suffix-automaton patch hunk guard.
    PatchSearch = 0,
    /// SQL table or CTE identifier guard.
    SqlTable = 1,
    /// SQL column or alias.column guard.
    SqlColumn = 2,
    /// Dependent MCP/SDK tool name guard.
    ToolName = 3,
    /// Tool argument key guard.
    ToolArgKey = 4,
    /// Receiver member access guard.
    SymbolMember = 5,
    /// In-scope symbol identifier guard.
    SymbolBinding = 6,
}

impl EnvGuardKind {
    pub(crate) fn from_u8(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::PatchSearch),
            1 => Some(Self::SqlTable),
            2 => Some(Self::SqlColumn),
            3 => Some(Self::ToolName),
            4 => Some(Self::ToolArgKey),
            5 => Some(Self::SymbolMember),
            6 => Some(Self::SymbolBinding),
            _ => None,
        }
    }
}

/// Transition edge inside a `StateDef`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Transition {
    /// Consume a single byte in the inclusive range `[lo, hi]`.
    ByteRange {
        /// Inclusive lower byte bound.
        lo: u8,
        /// Inclusive upper byte bound.
        hi: u8,
        /// Target state ID.
        target: u32,
    },
    /// Consume the literal UTF-8 string identified by `str_id`.
    Literal {
        /// String table ID of the literal bytes.
        str_id: u32,
        /// Target state ID.
        target: u32,
    },
    /// Push `return_state` onto the PDA stack and transfer control to `callee`.
    Call {
        /// Callee entry state ID.
        callee: u32,
        /// Caller continuation state ID.
        return_state: u32,
    },
    /// Pop and transfer control to the top return state on the PDA stack.
    Return,
    /// Epsilon transition without consuming input bytes.
    Epsilon {
        /// Target state ID.
        target: u32,
    },
    /// Execute a reversible attribute-grammar effect before transitioning.
    Effect {
        /// Effect opcode.
        op: EffectOp,
        /// First operand (opcode-dependent).
        arg0: u32,
        /// Second operand (opcode-dependent).
        arg1: u32,
        /// Target state ID.
        target: u32,
    },
    /// Delegate byte validity to a dynamic live environment.
    EnvGuard {
        /// Target environment kind.
        env_kind: EnvGuardKind,
        /// Environment-specific parameter (for example expected type or file index).
        param: u32,
        /// Target state ID after the environment accepts a unit.
        target: u32,
    },
}

/// A single state in the compiled TrammelIR v1 attribute automaton.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateDef {
    /// Dense state identifier matching its index in `IrModule::states`.
    pub state_id: u32,
    /// Semantic role tag.
    pub kind: StateKind,
    /// Bitmask of `FLAG_*` state properties.
    pub flags: u8,
    /// Outgoing transitions from this state.
    pub transitions: Vec<Transition>,
}
