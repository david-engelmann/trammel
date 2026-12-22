//! TrammelIR v1 bytecode representation, big-endian CRC32C codec, and validator.

#![forbid(unsafe_code)]

pub mod codec;
pub mod crc32c;
pub mod types;
pub mod validate;

pub use codec::{MAGIC, VERSION, decode, encode};
pub use crc32c::crc32c;
pub use types::{
    ColumnDef, DataType, EffectOp, EnvGuardKind, FLAG_CONTEXT_INDEPENDENT, FLAG_DETERMINISTIC_JUMP,
    IR_FLAG_HAS_PATCH_ENV, IR_FLAG_HAS_SQL_SCHEMA, IR_FLAG_HAS_SYMBOL_SCOPE,
    IR_FLAG_HAS_TOOL_CATALOG, IrModule, MemberDef, MemberKind, NO_ID, ParamDef, PatchFileDef,
    StateDef, StateKind, TableDef, ToolDef, Transition, TypeDef, TypeKind,
};
pub use validate::validate;

use std::fmt;

/// Errors produced when encoding, decoding, or validating a TrammelIR v1 module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IrError {
    /// Input buffer is shorter than the header and trailer require.
    Truncated {
        /// Minimum or required bytes at the failing offset.
        expected: usize,
        /// Actual remaining bytes.
        actual: usize,
    },
    /// Magic header bytes did not match `b"TRML"`.
    BadMagic([u8; 4]),
    /// Bytecode version is not supported by this decoder.
    UnsupportedVersion(u16),
    /// Header payload length does not match actual buffer length.
    LengthMismatch {
        /// Payload length declared in the header.
        declared: usize,
        /// Actual payload byte length between header and trailer.
        actual: usize,
    },
    /// CRC32C trailer checksum verification failed.
    ChecksumMismatch {
        /// Checksum read from the trailer.
        expected: u32,
        /// Checksum computed over header and payload.
        actual: u32,
    },
    /// Encountered an unknown discriminant tag while decoding.
    InvalidTag {
        /// Name of the field whose tag was invalid.
        field: &'static str,
        /// Raw tag value.
        tag: u8,
    },
    /// String table entry was not valid UTF-8.
    InvalidUtf8 {
        /// Index in the string table.
        str_id: u32,
    },
    /// Structural validation failed on an index, state reference, or duplicate ID.
    Validation(String),
    /// Module exceeded an encoding bound (for example `u32::MAX` length).
    EncodeOverflow(&'static str),
}

impl fmt::Display for IrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated { expected, actual } => {
                write!(
                    f,
                    "truncated TrammelIR buffer: need {expected} bytes, have {actual}"
                )
            }
            Self::BadMagic(magic) => write!(f, "invalid TrammelIR magic: {magic:?}"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported TrammelIR version: {v}"),
            Self::LengthMismatch { declared, actual } => {
                write!(
                    f,
                    "payload length mismatch: declared {declared}, actual {actual}"
                )
            }
            Self::ChecksumMismatch { expected, actual } => {
                write!(
                    f,
                    "CRC32C mismatch: expected 0x{expected:08x}, actual 0x{actual:08x}"
                )
            }
            Self::InvalidTag { field, tag } => {
                write!(f, "invalid tag {tag} for field {field}")
            }
            Self::InvalidUtf8 { str_id } => {
                write!(f, "invalid UTF-8 at string table index {str_id}")
            }
            Self::Validation(msg) => write!(f, "TrammelIR validation error: {msg}"),
            Self::EncodeOverflow(field) => write!(f, "TrammelIR encode overflow in {field}"),
        }
    }
}

impl std::error::Error for IrError {}
