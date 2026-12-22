//! Structural integrity validator for TrammelIR v1 modules.

use crate::IrError;
use crate::types::{EffectOp, IrModule, NO_ID, Transition};

fn check_str(module: &IrModule, id: u32, ctx: &str) -> Result<(), IrError> {
    if (id as usize) >= module.strings.len() {
        return Err(IrError::Validation(format!(
            "{ctx}: string ID {id} out of bounds ({})",
            module.strings.len()
        )));
    }
    Ok(())
}

fn check_state(module: &IrModule, id: u32, ctx: &str) -> Result<(), IrError> {
    if (id as usize) >= module.states.len() {
        return Err(IrError::Validation(format!(
            "{ctx}: state ID {id} out of bounds ({})",
            module.states.len()
        )));
    }
    Ok(())
}

fn check_type(module: &IrModule, id: u32, ctx: &str) -> Result<(), IrError> {
    if id == NO_ID {
        return Ok(());
    }
    if (id as usize) >= module.types.len() {
        return Err(IrError::Validation(format!(
            "{ctx}: type ID {id} out of bounds ({})",
            module.types.len()
        )));
    }
    Ok(())
}

/// Validates dense indexing, string/type/state references, and byte-range ordering.
pub fn validate(module: &IrModule) -> Result<(), IrError> {
    if module.states.is_empty() {
        return Err(IrError::Validation("module has no states".to_owned()));
    }
    check_state(module, module.start_state, "start_state")?;

    if module.metadata_json_str != NO_ID {
        check_str(module, module.metadata_json_str, "metadata_json_str")?;
    }

    for (idx, ty) in module.types.iter().enumerate() {
        if ty.type_id as usize != idx {
            return Err(IrError::Validation(format!(
                "non-dense type_id {} at index {idx}",
                ty.type_id
            )));
        }
        check_str(module, ty.name_str, "TypeDef.name_str")?;
        for m in &ty.members {
            check_str(module, m.name_str, "MemberDef.name_str")?;
            check_type(module, m.type_id, "MemberDef.type_id")?;
            for &pid in &m.param_type_ids {
                check_type(module, pid, "MemberDef.param_type_id")?;
            }
        }
    }

    for (idx, tbl) in module.tables.iter().enumerate() {
        if tbl.table_id as usize != idx {
            return Err(IrError::Validation(format!(
                "non-dense table_id {} at index {idx}",
                tbl.table_id
            )));
        }
        check_str(module, tbl.name_str, "TableDef.name_str")?;
        for col in &tbl.columns {
            check_str(module, col.name_str, "ColumnDef.name_str")?;
        }
    }

    for (idx, tool) in module.tools.iter().enumerate() {
        if tool.tool_id as usize != idx {
            return Err(IrError::Validation(format!(
                "non-dense tool_id {} at index {idx}",
                tool.tool_id
            )));
        }
        check_str(module, tool.name_str, "ToolDef.name_str")?;
        check_type(module, tool.return_type_id, "ToolDef.return_type_id")?;
        check_type(
            module,
            tool.required_handle_type_id,
            "ToolDef.required_handle_type_id",
        )?;
        for p in &tool.params {
            check_str(module, p.name_str, "ParamDef.name_str")?;
            check_type(module, p.ref_type_id, "ParamDef.ref_type_id")?;
            for &ev in &p.enum_values {
                check_str(module, ev, "ParamDef.enum_value")?;
            }
        }
    }

    for pf in &module.patch_files {
        check_str(module, pf.path_str, "PatchFileDef.path_str")?;
        check_str(module, pf.content_str, "PatchFileDef.content_str")?;
    }

    for (idx, st) in module.states.iter().enumerate() {
        if st.state_id as usize != idx {
            return Err(IrError::Validation(format!(
                "non-dense state_id {} at index {idx}",
                st.state_id
            )));
        }
        for tr in &st.transitions {
            match *tr {
                Transition::ByteRange { lo, hi, target } => {
                    if lo > hi {
                        return Err(IrError::Validation(format!(
                            "state {idx}: inverted ByteRange [{lo}, {hi}]"
                        )));
                    }
                    check_state(module, target, "ByteRange.target")?;
                }
                Transition::Literal { str_id, target } => {
                    check_str(module, str_id, "Literal.str_id")?;
                    check_state(module, target, "Literal.target")?;
                }
                Transition::Call {
                    callee,
                    return_state,
                } => {
                    check_state(module, callee, "Call.callee")?;
                    check_state(module, return_state, "Call.return_state")?;
                }
                Transition::Return => {}
                Transition::Epsilon { target } => {
                    check_state(module, target, "Epsilon.target")?;
                }
                Transition::Effect {
                    op,
                    arg0,
                    arg1,
                    target,
                } => {
                    check_state(module, target, "Effect.target")?;
                    match op {
                        EffectOp::BindSymbol => {
                            check_str(module, arg0, "Effect::BindSymbol.name")?;
                            check_type(module, arg1, "Effect::BindSymbol.type")?;
                        }
                        EffectOp::BindSqlAlias => {
                            if (arg0 as usize) >= module.tables.len() {
                                return Err(IrError::Validation(format!(
                                    "state {idx}: BindSqlAlias table {arg0} out of bounds"
                                )));
                            }
                            check_str(module, arg1, "Effect::BindSqlAlias.alias")?;
                        }
                        EffectOp::BindToolName => {
                            if (arg0 as usize) >= module.tools.len() {
                                return Err(IrError::Validation(format!(
                                    "state {idx}: BindToolName tool {arg0} out of bounds"
                                )));
                            }
                        }
                        EffectOp::EmitJumpHint => {
                            check_str(module, arg0, "Effect::EmitJumpHint.str")?;
                        }
                        EffectOp::RequireSqlColumn => {
                            if arg0 != NO_ID {
                                check_str(module, arg0, "Effect::RequireSqlColumn.alias")?;
                            }
                            check_type(module, arg1, "Effect::RequireSqlColumn.type")?;
                        }
                        _ => {}
                    }
                }
                Transition::EnvGuard { target, .. } => {
                    check_state(module, target, "EnvGuard.target")?;
                }
            }
        }
    }

    Ok(())
}
