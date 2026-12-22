//! Big-endian CRC32C-verified binary codec for TrammelIR v1.

use crate::IrError;
use crate::crc32c::crc32c;
use crate::types::{
    ColumnDef, DataType, EffectOp, EnvGuardKind, IrModule, MemberDef, MemberKind, ParamDef,
    PatchFileDef, StateDef, StateKind, TableDef, ToolDef, Transition, TypeDef, TypeKind,
};
use crate::validate::validate;

/// Four-byte big-endian magic prefix for TrammelIR v1 modules.
pub const MAGIC: [u8; 4] = *b"TRML";
/// Binary wire format version.
pub const VERSION: u16 = 1;
/// Header size in bytes (`magic[4] + version[2] + flags[2] + payload_len[4] + start_state[4]`).
const HEADER_LEN: usize = 16;
/// Trailer CRC32C checksum size in bytes.
const TRAILER_LEN: usize = 4;

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_be_bytes());
}

fn push_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_be_bytes());
}

fn push_len(out: &mut Vec<u8>, len: usize, field: &'static str) -> Result<(), IrError> {
    let val = u32::try_from(len).map_err(|_| IrError::EncodeOverflow(field))?;
    push_u32(out, val);
    Ok(())
}

/// Validates and encodes an `IrModule` into big-endian CRC32C-verified TrammelIR v1 bytes.
pub fn encode(module: &IrModule) -> Result<Vec<u8>, IrError> {
    validate(module)?;

    let mut payload = Vec::with_capacity(256);

    push_len(&mut payload, module.strings.len(), "strings")?;
    for s in &module.strings {
        push_len(&mut payload, s.len(), "string_bytes")?;
        payload.extend_from_slice(s.as_bytes());
    }

    push_len(&mut payload, module.types.len(), "types")?;
    for ty in &module.types {
        push_u32(&mut payload, ty.type_id);
        push_u32(&mut payload, ty.name_str);
        payload.push(ty.kind as u8);
        push_len(&mut payload, ty.members.len(), "type_members")?;
        for m in &ty.members {
            push_u32(&mut payload, m.name_str);
            push_u32(&mut payload, m.type_id);
            payload.push(m.kind as u8);
            push_len(&mut payload, m.param_type_ids.len(), "member_params")?;
            for &pid in &m.param_type_ids {
                push_u32(&mut payload, pid);
            }
        }
    }

    push_len(&mut payload, module.tables.len(), "tables")?;
    for tbl in &module.tables {
        push_u32(&mut payload, tbl.table_id);
        push_u32(&mut payload, tbl.name_str);
        push_len(&mut payload, tbl.columns.len(), "table_columns")?;
        for col in &tbl.columns {
            push_u32(&mut payload, col.name_str);
            payload.push(col.data_type as u8);
            payload.push(u8::from(col.nullable));
            payload.push(u8::from(col.is_primary_key));
        }
    }

    push_len(&mut payload, module.tools.len(), "tools")?;
    for tool in &module.tools {
        push_u32(&mut payload, tool.tool_id);
        push_u32(&mut payload, tool.name_str);
        push_u32(&mut payload, tool.return_type_id);
        push_u32(&mut payload, tool.required_handle_type_id);
        push_len(&mut payload, tool.params.len(), "tool_params")?;
        for p in &tool.params {
            push_u32(&mut payload, p.name_str);
            payload.push(p.data_type as u8);
            payload.push(u8::from(p.required));
            push_u32(&mut payload, p.ref_type_id);
            push_len(&mut payload, p.enum_values.len(), "param_enum_values")?;
            for &ev in &p.enum_values {
                push_u32(&mut payload, ev);
            }
        }
    }

    push_len(&mut payload, module.patch_files.len(), "patch_files")?;
    for pf in &module.patch_files {
        push_u32(&mut payload, pf.path_str);
        push_u32(&mut payload, pf.content_str);
    }

    push_len(&mut payload, module.states.len(), "states")?;
    for st in &module.states {
        push_u32(&mut payload, st.state_id);
        payload.push(st.kind as u8);
        payload.push(st.flags);
        push_len(&mut payload, st.transitions.len(), "transitions")?;
        for tr in &st.transitions {
            match *tr {
                Transition::ByteRange { lo, hi, target } => {
                    payload.push(0);
                    payload.push(lo);
                    payload.push(hi);
                    push_u32(&mut payload, target);
                }
                Transition::Literal { str_id, target } => {
                    payload.push(1);
                    push_u32(&mut payload, str_id);
                    push_u32(&mut payload, target);
                }
                Transition::Call {
                    callee,
                    return_state,
                } => {
                    payload.push(2);
                    push_u32(&mut payload, callee);
                    push_u32(&mut payload, return_state);
                }
                Transition::Return => {
                    payload.push(3);
                }
                Transition::Epsilon { target } => {
                    payload.push(4);
                    push_u32(&mut payload, target);
                }
                Transition::Effect {
                    op,
                    arg0,
                    arg1,
                    target,
                } => {
                    payload.push(5);
                    payload.push(op as u8);
                    push_u32(&mut payload, arg0);
                    push_u32(&mut payload, arg1);
                    push_u32(&mut payload, target);
                }
                Transition::EnvGuard {
                    env_kind,
                    param,
                    target,
                } => {
                    payload.push(6);
                    payload.push(env_kind as u8);
                    push_u32(&mut payload, param);
                    push_u32(&mut payload, target);
                }
            }
        }
    }

    push_u32(&mut payload, module.metadata_json_str);

    let payload_len =
        u32::try_from(payload.len()).map_err(|_| IrError::EncodeOverflow("payload"))?;
    let mut out = Vec::with_capacity(HEADER_LEN + payload.len() + TRAILER_LEN);
    out.extend_from_slice(&MAGIC);
    push_u16(&mut out, VERSION);
    push_u16(&mut out, module.flags);
    push_u32(&mut out, payload_len);
    push_u32(&mut out, module.start_state);
    out.extend_from_slice(&payload);

    let checksum = crc32c(&out);
    push_u32(&mut out, checksum);
    Ok(out)
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], IrError> {
        let rem = self.buf.len().saturating_sub(self.pos);
        if rem < n {
            return Err(IrError::Truncated {
                expected: n,
                actual: rem,
            });
        }
        let slice = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, IrError> {
        Ok(self.take(1)?[0])
    }

    fn read_bool(&mut self, field: &'static str) -> Result<bool, IrError> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            tag => Err(IrError::InvalidTag { field, tag }),
        }
    }

    fn read_u16(&mut self) -> Result<u16, IrError> {
        let b = self.take(2)?;
        Ok(u16::from_be_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, IrError> {
        let b = self.take(4)?;
        Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }
}

/// Decodes, CRC32C-verifies, and structurally validates a TrammelIR v1 binary buffer.
pub fn decode(bytes: &[u8]) -> Result<IrModule, IrError> {
    if bytes.len() < HEADER_LEN + TRAILER_LEN {
        return Err(IrError::Truncated {
            expected: HEADER_LEN + TRAILER_LEN,
            actual: bytes.len(),
        });
    }

    let body_end = bytes.len() - TRAILER_LEN;
    let body = &bytes[..body_end];
    let expected_crc = u32::from_be_bytes([
        bytes[body_end],
        bytes[body_end + 1],
        bytes[body_end + 2],
        bytes[body_end + 3],
    ]);
    let actual_crc = crc32c(body);
    if expected_crc != actual_crc {
        return Err(IrError::ChecksumMismatch {
            expected: expected_crc,
            actual: actual_crc,
        });
    }

    let mut hdr = Cursor::new(body);
    let magic_slice = hdr.take(4)?;
    let magic = [
        magic_slice[0],
        magic_slice[1],
        magic_slice[2],
        magic_slice[3],
    ];
    if magic != MAGIC {
        return Err(IrError::BadMagic(magic));
    }

    let version = hdr.read_u16()?;
    if version != VERSION {
        return Err(IrError::UnsupportedVersion(version));
    }

    let flags = hdr.read_u16()?;
    let payload_len = hdr.read_u32()? as usize;
    let start_state = hdr.read_u32()?;
    let actual_payload = body_end - HEADER_LEN;
    if payload_len != actual_payload {
        return Err(IrError::LengthMismatch {
            declared: payload_len,
            actual: actual_payload,
        });
    }

    let mut c = Cursor::new(&body[HEADER_LEN..body_end]);

    let str_count = c.read_u32()? as usize;
    let mut strings = Vec::with_capacity(str_count.min(1024));
    for idx in 0..str_count {
        let len = c.read_u32()? as usize;
        let raw = c.take(len)?;
        let s = std::str::from_utf8(raw)
            .map_err(|_| IrError::InvalidUtf8 { str_id: idx as u32 })?
            .to_owned();
        strings.push(s);
    }

    let type_count = c.read_u32()? as usize;
    let mut types = Vec::with_capacity(type_count.min(256));
    for _ in 0..type_count {
        let type_id = c.read_u32()?;
        let name_str = c.read_u32()?;
        let kind_tag = c.read_u8()?;
        let kind = TypeKind::from_u8(kind_tag).ok_or(IrError::InvalidTag {
            field: "TypeKind",
            tag: kind_tag,
        })?;
        let member_count = c.read_u32()? as usize;
        let mut members = Vec::with_capacity(member_count.min(64));
        for _ in 0..member_count {
            let m_name = c.read_u32()?;
            let m_type = c.read_u32()?;
            let m_kind_tag = c.read_u8()?;
            let m_kind = MemberKind::from_u8(m_kind_tag).ok_or(IrError::InvalidTag {
                field: "MemberKind",
                tag: m_kind_tag,
            })?;
            let param_count = c.read_u32()? as usize;
            let mut param_type_ids = Vec::with_capacity(param_count.min(16));
            for _ in 0..param_count {
                param_type_ids.push(c.read_u32()?);
            }
            members.push(MemberDef {
                name_str: m_name,
                type_id: m_type,
                kind: m_kind,
                param_type_ids,
            });
        }
        types.push(TypeDef {
            type_id,
            name_str,
            kind,
            members,
        });
    }

    let table_count = c.read_u32()? as usize;
    let mut tables = Vec::with_capacity(table_count.min(256));
    for _ in 0..table_count {
        let table_id = c.read_u32()?;
        let name_str = c.read_u32()?;
        let col_count = c.read_u32()? as usize;
        let mut columns = Vec::with_capacity(col_count.min(64));
        for _ in 0..col_count {
            let col_name = c.read_u32()?;
            let dt_tag = c.read_u8()?;
            let data_type = DataType::from_u8(dt_tag).ok_or(IrError::InvalidTag {
                field: "DataType",
                tag: dt_tag,
            })?;
            let nullable = c.read_bool("ColumnDef.nullable")?;
            let is_primary_key = c.read_bool("ColumnDef.is_primary_key")?;
            columns.push(ColumnDef {
                name_str: col_name,
                data_type,
                nullable,
                is_primary_key,
            });
        }
        tables.push(TableDef {
            table_id,
            name_str,
            columns,
        });
    }

    let tool_count = c.read_u32()? as usize;
    let mut tools = Vec::with_capacity(tool_count.min(2048));
    for _ in 0..tool_count {
        let tool_id = c.read_u32()?;
        let name_str = c.read_u32()?;
        let return_type_id = c.read_u32()?;
        let required_handle_type_id = c.read_u32()?;
        let param_count = c.read_u32()? as usize;
        let mut params = Vec::with_capacity(param_count.min(32));
        for _ in 0..param_count {
            let p_name = c.read_u32()?;
            let dt_tag = c.read_u8()?;
            let data_type = DataType::from_u8(dt_tag).ok_or(IrError::InvalidTag {
                field: "ParamDef.data_type",
                tag: dt_tag,
            })?;
            let required = c.read_bool("ParamDef.required")?;
            let ref_type_id = c.read_u32()?;
            let enum_count = c.read_u32()? as usize;
            let mut enum_values = Vec::with_capacity(enum_count.min(32));
            for _ in 0..enum_count {
                enum_values.push(c.read_u32()?);
            }
            params.push(ParamDef {
                name_str: p_name,
                data_type,
                required,
                ref_type_id,
                enum_values,
            });
        }
        tools.push(ToolDef {
            tool_id,
            name_str,
            return_type_id,
            required_handle_type_id,
            params,
        });
    }

    let pf_count = c.read_u32()? as usize;
    let mut patch_files = Vec::with_capacity(pf_count.min(128));
    for _ in 0..pf_count {
        let path_str = c.read_u32()?;
        let content_str = c.read_u32()?;
        patch_files.push(PatchFileDef {
            path_str,
            content_str,
        });
    }

    let state_count = c.read_u32()? as usize;
    let mut states = Vec::with_capacity(state_count.min(1024));
    for _ in 0..state_count {
        let state_id = c.read_u32()?;
        let kind_tag = c.read_u8()?;
        let kind = StateKind::from_u8(kind_tag).ok_or(IrError::InvalidTag {
            field: "StateKind",
            tag: kind_tag,
        })?;
        let state_flags = c.read_u8()?;
        let tr_count = c.read_u32()? as usize;
        let mut transitions = Vec::with_capacity(tr_count.min(32));
        for _ in 0..tr_count {
            let tr_tag = c.read_u8()?;
            let tr = match tr_tag {
                0 => {
                    let lo = c.read_u8()?;
                    let hi = c.read_u8()?;
                    let target = c.read_u32()?;
                    Transition::ByteRange { lo, hi, target }
                }
                1 => {
                    let str_id = c.read_u32()?;
                    let target = c.read_u32()?;
                    Transition::Literal { str_id, target }
                }
                2 => {
                    let callee = c.read_u32()?;
                    let return_state = c.read_u32()?;
                    Transition::Call {
                        callee,
                        return_state,
                    }
                }
                3 => Transition::Return,
                4 => {
                    let target = c.read_u32()?;
                    Transition::Epsilon { target }
                }
                5 => {
                    let op_tag = c.read_u8()?;
                    let op = EffectOp::from_u8(op_tag).ok_or(IrError::InvalidTag {
                        field: "EffectOp",
                        tag: op_tag,
                    })?;
                    let arg0 = c.read_u32()?;
                    let arg1 = c.read_u32()?;
                    let target = c.read_u32()?;
                    Transition::Effect {
                        op,
                        arg0,
                        arg1,
                        target,
                    }
                }
                6 => {
                    let ek_tag = c.read_u8()?;
                    let env_kind = EnvGuardKind::from_u8(ek_tag).ok_or(IrError::InvalidTag {
                        field: "EnvGuardKind",
                        tag: ek_tag,
                    })?;
                    let param = c.read_u32()?;
                    let target = c.read_u32()?;
                    Transition::EnvGuard {
                        env_kind,
                        param,
                        target,
                    }
                }
                tag => {
                    return Err(IrError::InvalidTag {
                        field: "Transition",
                        tag,
                    });
                }
            };
            transitions.push(tr);
        }
        states.push(StateDef {
            state_id,
            kind,
            flags: state_flags,
            transitions,
        });
    }

    let metadata_json_str = c.read_u32()?;
    if c.remaining() != 0 {
        return Err(IrError::Validation(format!(
            "unexpected {} trailing bytes in TrammelIR payload",
            c.remaining()
        )));
    }

    let module = IrModule {
        flags,
        start_state,
        strings,
        types,
        tables,
        tools,
        patch_files,
        states,
        metadata_json_str,
    };
    validate(&module)?;
    Ok(module)
}
