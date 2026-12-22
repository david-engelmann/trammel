//! Integration tests for TrammelIR v1 encoding, decoding, CRC32C tamper detection, and validation.

use trammel_ir::{
    ColumnDef, DataType, EffectOp, EnvGuardKind, FLAG_CONTEXT_INDEPENDENT, IR_FLAG_HAS_PATCH_ENV,
    IR_FLAG_HAS_SQL_SCHEMA, IR_FLAG_HAS_SYMBOL_SCOPE, IR_FLAG_HAS_TOOL_CATALOG, IrError, IrModule,
    MemberDef, MemberKind, NO_ID, ParamDef, PatchFileDef, StateDef, StateKind, TableDef, ToolDef,
    Transition, TypeDef, TypeKind, decode, encode, validate,
};

fn sample_module() -> IrModule {
    let mut m = IrModule {
        flags: IR_FLAG_HAS_SQL_SCHEMA
            | IR_FLAG_HAS_TOOL_CATALOG
            | IR_FLAG_HAS_SYMBOL_SCOPE
            | IR_FLAG_HAS_PATCH_ENV,
        start_state: 0,
        strings: Vec::new(),
        types: Vec::new(),
        tables: Vec::new(),
        tools: Vec::new(),
        patch_files: Vec::new(),
        states: Vec::new(),
        metadata_json_str: NO_ID,
    };

    let s_int = m.intern("i64");
    let s_conn = m.intern("DbClient");
    let s_query = m.intern("query");
    let s_orders = m.intern("orders");
    let s_id = m.intern("id");
    let s_amount = m.intern("amount");
    let s_alias = m.intern("o");
    let s_tool = m.intern("fetch_order");
    let s_param = m.intern("order_id");
    let s_env = m.intern("prod");
    let s_path = m.intern("src/lib.rs");
    let s_content = m.intern("pub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n");
    let s_select = m.intern("SELECT ");
    let s_meta = m.intern("{\"compiler\":\"test\"}");
    let s_handle = m.intern("OrderHandle");

    m.metadata_json_str = s_meta;

    m.types.push(TypeDef {
        type_id: 0,
        name_str: s_int,
        kind: TypeKind::Primitive,
        members: Vec::new(),
    });
    m.types.push(TypeDef {
        type_id: 1,
        name_str: s_handle,
        kind: TypeKind::Handle,
        members: Vec::new(),
    });
    m.types.push(TypeDef {
        type_id: 2,
        name_str: s_conn,
        kind: TypeKind::Struct,
        members: vec![MemberDef {
            name_str: s_query,
            type_id: 1,
            kind: MemberKind::Method,
            param_type_ids: vec![0],
        }],
    });

    m.tables.push(TableDef {
        table_id: 0,
        name_str: s_orders,
        columns: vec![
            ColumnDef {
                name_str: s_id,
                data_type: DataType::Int64,
                nullable: false,
                is_primary_key: true,
            },
            ColumnDef {
                name_str: s_amount,
                data_type: DataType::Float64,
                nullable: true,
                is_primary_key: false,
            },
        ],
    });

    m.tools.push(ToolDef {
        tool_id: 0,
        name_str: s_tool,
        return_type_id: 1,
        required_handle_type_id: NO_ID,
        params: vec![ParamDef {
            name_str: s_param,
            data_type: DataType::Int64,
            required: true,
            ref_type_id: 0,
            enum_values: vec![s_env],
        }],
    });

    m.patch_files.push(PatchFileDef {
        path_str: s_path,
        content_str: s_content,
    });

    m.states.push(StateDef {
        state_id: 0,
        kind: StateKind::Normal,
        flags: FLAG_CONTEXT_INDEPENDENT,
        transitions: vec![
            Transition::Literal {
                str_id: s_select,
                target: 1,
            },
            Transition::Effect {
                op: EffectOp::BindSqlAlias,
                arg0: 0,
                arg1: s_alias,
                target: 1,
            },
            Transition::Call {
                callee: 2,
                return_state: 3,
            },
        ],
    });
    m.states.push(StateDef {
        state_id: 1,
        kind: StateKind::SqlSelectCol,
        flags: 0,
        transitions: vec![
            Transition::EnvGuard {
                env_kind: EnvGuardKind::SqlColumn,
                param: NO_ID,
                target: 3,
            },
            Transition::ByteRange {
                lo: b'a',
                hi: b'z',
                target: 1,
            },
        ],
    });
    m.states.push(StateDef {
        state_id: 2,
        kind: StateKind::Normal,
        flags: 0,
        transitions: vec![Transition::Epsilon { target: 3 }, Transition::Return],
    });
    m.states.push(StateDef {
        state_id: 3,
        kind: StateKind::Accept,
        flags: FLAG_CONTEXT_INDEPENDENT,
        transitions: Vec::new(),
    });

    m
}

#[test]
fn roundtrip_preserves_full_module() {
    let module = sample_module();
    let encoded = encode(&module).expect("encode should succeed");
    assert_eq!(&encoded[0..4], b"TRML");
    assert_eq!(u16::from_be_bytes([encoded[4], encoded[5]]), 1);
    let decoded = decode(&encoded).expect("decode should succeed");
    assert_eq!(decoded, module);
}

#[test]
fn any_single_bit_flip_fails_crc32c() {
    let module = sample_module();
    let encoded = encode(&module).expect("encode should succeed");
    for i in 0..encoded.len() {
        let mut tampered = encoded.clone();
        tampered[i] ^= 0x01;
        match decode(&tampered) {
            Err(IrError::ChecksumMismatch { .. }) => {}
            other => panic!("byte {i} flip should fail CRC32C, got {other:?}"),
        }
    }
}

#[test]
fn rejects_bad_magic_and_version_with_valid_crc() {
    let module = sample_module();
    let mut bad_magic = encode(&module).expect("encode");
    bad_magic[0..4].copy_from_slice(b"NOPE");
    let end = bad_magic.len() - 4;
    let crc = trammel_ir::crc32c(&bad_magic[..end]);
    bad_magic[end..].copy_from_slice(&crc.to_be_bytes());
    assert!(matches!(decode(&bad_magic), Err(IrError::BadMagic(_))));

    let mut bad_ver = encode(&module).expect("encode");
    bad_ver[4..6].copy_from_slice(&99u16.to_be_bytes());
    let crc2 = trammel_ir::crc32c(&bad_ver[..end]);
    bad_ver[end..].copy_from_slice(&crc2.to_be_bytes());
    assert_eq!(decode(&bad_ver), Err(IrError::UnsupportedVersion(99)));
}

#[test]
fn validator_catches_invalid_references_and_ranges() {
    let mut m = sample_module();
    m.start_state = 99;
    assert!(matches!(validate(&m), Err(IrError::Validation(_))));

    let mut m2 = sample_module();
    m2.states[1].transitions.push(Transition::ByteRange {
        lo: b'z',
        hi: b'a',
        target: 3,
    });
    assert!(matches!(validate(&m2), Err(IrError::Validation(_))));
}

#[test]
fn rejects_truncated_buffers() {
    assert!(matches!(decode(&[]), Err(IrError::Truncated { .. })));
    assert!(matches!(decode(b"TRML"), Err(IrError::Truncated { .. })));
}
