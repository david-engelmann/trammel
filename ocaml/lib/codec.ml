open Ir

let magic = "TRML"
let version = 1

let write_u8 buf v = Buffer.add_char buf (Char.chr (v land 0xff))

let write_u16_be buf v =
  write_u8 buf ((v lsr 8) land 0xff);
  write_u8 buf (v land 0xff)

let write_u32_be buf v =
  write_u8 buf ((v lsr 24) land 0xff);
  write_u8 buf ((v lsr 16) land 0xff);
  write_u8 buf ((v lsr 8) land 0xff);
  write_u8 buf (v land 0xff)

let write_int32_be buf v =
  let u32_byte shift = Int32.to_int (Int32.logand (Int32.shift_right_logical v shift) 0xffl) in
  write_u8 buf (u32_byte 24);
  write_u8 buf (u32_byte 16);
  write_u8 buf (u32_byte 8);
  write_u8 buf (u32_byte 0)

let type_kind_tag = function
  | Primitive -> 0
  | Struct -> 1
  | Module -> 2
  | Handle -> 3
  | Array -> 4
  | Nullable -> 5
  | Any_type -> 6

let type_kind_of_tag = function
  | 0 -> Ok Primitive
  | 1 -> Ok Struct
  | 2 -> Ok Module
  | 3 -> Ok Handle
  | 4 -> Ok Array
  | 5 -> Ok Nullable
  | 6 -> Ok Any_type
  | t -> Error (Printf.sprintf "invalid type_kind tag %d" t)

let member_kind_tag = function Field -> 0 | Method -> 1

let member_kind_of_tag = function
  | 0 -> Ok Field
  | 1 -> Ok Method
  | t -> Error (Printf.sprintf "invalid member_kind tag %d" t)

let data_type_tag = function
  | Dt_int64 -> 0
  | Dt_float64 -> 1
  | Dt_text -> 2
  | Dt_bool -> 3
  | Dt_timestamp_ns -> 4
  | Dt_binary -> 5
  | Dt_json -> 6
  | Dt_any -> 7

let data_type_of_tag = function
  | 0 -> Ok Dt_int64
  | 1 -> Ok Dt_float64
  | 2 -> Ok Dt_text
  | 3 -> Ok Dt_bool
  | 4 -> Ok Dt_timestamp_ns
  | 5 -> Ok Dt_binary
  | 6 -> Ok Dt_json
  | 7 -> Ok Dt_any
  | t -> Error (Printf.sprintf "invalid data_type tag %d" t)

let state_kind_tag = function
  | St_normal -> 0
  | St_accept -> 1
  | St_patch_search -> 2
  | St_patch_replace -> 3
  | St_sql_from_table -> 4
  | St_sql_select_col -> 5
  | St_sql_where_col -> 6
  | St_tool_name -> 7
  | St_tool_arg_key -> 8
  | St_tool_arg_val -> 9
  | St_symbol_ident -> 10
  | St_member_access -> 11
  | St_wildcard_loop -> 12

let state_kind_of_tag = function
  | 0 -> Ok St_normal
  | 1 -> Ok St_accept
  | 2 -> Ok St_patch_search
  | 3 -> Ok St_patch_replace
  | 4 -> Ok St_sql_from_table
  | 5 -> Ok St_sql_select_col
  | 6 -> Ok St_sql_where_col
  | 7 -> Ok St_tool_name
  | 8 -> Ok St_tool_arg_key
  | 9 -> Ok St_tool_arg_val
  | 10 -> Ok St_symbol_ident
  | 11 -> Ok St_member_access
  | 12 -> Ok St_wildcard_loop
  | t -> Error (Printf.sprintf "invalid state_kind tag %d" t)

let effect_op_tag = function
  | Eff_push_scope -> 0
  | Eff_pop_scope -> 1
  | Eff_bind_symbol -> 2
  | Eff_require_symbol -> 3
  | Eff_require_member -> 4
  | Eff_bind_sql_alias -> 5
  | Eff_require_sql_column -> 6
  | Eff_bind_tool_name -> 7
  | Eff_require_tool_arg -> 8
  | Eff_enter_patch_search -> 9
  | Eff_exit_patch_search -> 10
  | Eff_enter_patch_replace -> 11
  | Eff_exit_patch_replace -> 12
  | Eff_emit_jump_hint -> 13

let effect_op_of_tag = function
  | 0 -> Ok Eff_push_scope
  | 1 -> Ok Eff_pop_scope
  | 2 -> Ok Eff_bind_symbol
  | 3 -> Ok Eff_require_symbol
  | 4 -> Ok Eff_require_member
  | 5 -> Ok Eff_bind_sql_alias
  | 6 -> Ok Eff_require_sql_column
  | 7 -> Ok Eff_bind_tool_name
  | 8 -> Ok Eff_require_tool_arg
  | 9 -> Ok Eff_enter_patch_search
  | 10 -> Ok Eff_exit_patch_search
  | 11 -> Ok Eff_enter_patch_replace
  | 12 -> Ok Eff_exit_patch_replace
  | 13 -> Ok Eff_emit_jump_hint
  | t -> Error (Printf.sprintf "invalid effect_op tag %d" t)

let env_guard_tag = function
  | Eg_patch_search -> 0
  | Eg_sql_table -> 1
  | Eg_sql_column -> 2
  | Eg_tool_name -> 3
  | Eg_tool_arg_key -> 4
  | Eg_symbol_member -> 5
  | Eg_symbol_binding -> 6

let env_guard_of_tag = function
  | 0 -> Ok Eg_patch_search
  | 1 -> Ok Eg_sql_table
  | 2 -> Ok Eg_sql_column
  | 3 -> Ok Eg_tool_name
  | 4 -> Ok Eg_tool_arg_key
  | 5 -> Ok Eg_symbol_member
  | 6 -> Ok Eg_symbol_binding
  | t -> Error (Printf.sprintf "invalid env_guard tag %d" t)

let encode (m : ir_module) : bytes =
  let payload = Buffer.create 256 in
  write_u32_be payload (List.length m.strings);
  List.iter
    (fun s ->
      write_u32_be payload (String.length s);
      Buffer.add_string payload s)
    m.strings;

  write_u32_be payload (List.length m.types);
  List.iter
    (fun ty ->
      write_u32_be payload ty.t_type_id;
      write_u32_be payload ty.t_name_str;
      write_u8 payload (type_kind_tag ty.t_kind);
      write_u32_be payload (List.length ty.t_members);
      List.iter
        (fun mem ->
          write_u32_be payload mem.m_name_str;
          write_u32_be payload mem.m_type_id;
          write_u8 payload (member_kind_tag mem.m_kind);
          write_u32_be payload (List.length mem.m_param_type_ids);
          List.iter (write_u32_be payload) mem.m_param_type_ids)
        ty.t_members)
    m.types;

  write_u32_be payload (List.length m.tables);
  List.iter
    (fun tbl ->
      write_u32_be payload tbl.tbl_id;
      write_u32_be payload tbl.tbl_name_str;
      write_u32_be payload (List.length tbl.tbl_columns);
      List.iter
        (fun c ->
          write_u32_be payload c.c_name_str;
          write_u8 payload (data_type_tag c.c_data_type);
          write_u8 payload (if c.c_nullable then 1 else 0);
          write_u8 payload (if c.c_is_primary_key then 1 else 0))
        tbl.tbl_columns)
    m.tables;

  write_u32_be payload (List.length m.tools);
  List.iter
    (fun tool ->
      write_u32_be payload tool.tool_id;
      write_u32_be payload tool.tool_name_str;
      write_u32_be payload tool.tool_return_type_id;
      write_u32_be payload tool.tool_required_handle_type_id;
      write_u32_be payload (List.length tool.tool_params);
      List.iter
        (fun p ->
          write_u32_be payload p.p_name_str;
          write_u8 payload (data_type_tag p.p_data_type);
          write_u8 payload (if p.p_required then 1 else 0);
          write_u32_be payload p.p_ref_type_id;
          write_u32_be payload (List.length p.p_enum_values);
          List.iter (write_u32_be payload) p.p_enum_values)
        tool.tool_params)
    m.tools;

  write_u32_be payload (List.length m.patch_files);
  List.iter
    (fun pf ->
      write_u32_be payload pf.pf_path_str;
      write_u32_be payload pf.pf_content_str)
    m.patch_files;

  write_u32_be payload (List.length m.states);
  List.iter
    (fun st ->
      write_u32_be payload st.st_id;
      write_u8 payload (state_kind_tag st.st_kind);
      write_u8 payload st.st_flags;
      write_u32_be payload (List.length st.st_transitions);
      List.iter
        (function
          | Tr_byte_range { lo; hi; target } ->
            write_u8 payload 0;
            write_u8 payload lo;
            write_u8 payload hi;
            write_u32_be payload target
          | Tr_literal { str_id; target } ->
            write_u8 payload 1;
            write_u32_be payload str_id;
            write_u32_be payload target
          | Tr_call { callee; return_state } ->
            write_u8 payload 2;
            write_u32_be payload callee;
            write_u32_be payload return_state
          | Tr_return -> write_u8 payload 3
          | Tr_epsilon { target } ->
            write_u8 payload 4;
            write_u32_be payload target
          | Tr_effect { op; arg0; arg1; target } ->
            write_u8 payload 5;
            write_u8 payload (effect_op_tag op);
            write_u32_be payload arg0;
            write_u32_be payload arg1;
            write_u32_be payload target
          | Tr_env_guard { env_kind; param; target } ->
            write_u8 payload 6;
            write_u8 payload (env_guard_tag env_kind);
            write_u32_be payload param;
            write_u32_be payload target)
        st.st_transitions)
    m.states;

  write_u32_be payload m.metadata_json_str;

  let out = Buffer.create (16 + Buffer.length payload + 4) in
  Buffer.add_string out magic;
  write_u16_be out version;
  write_u16_be out m.flags;
  write_u32_be out (Buffer.length payload);
  write_u32_be out m.start_state;
  Buffer.add_buffer out payload;
  let body = Buffer.to_bytes out in
  let crc = Crc32c.crc32c body in
  write_int32_be out crc;
  Buffer.to_bytes out

type cursor = { buf : bytes; mutable pos : int; limit : int }

let need c n =
  if c.pos + n > c.limit then Error "truncated TrammelIR buffer" else Ok ()

let read_u8 c =
  match need c 1 with
  | Error e -> Error e
  | Ok () ->
    let v = Char.code (Bytes.get c.buf c.pos) in
    c.pos <- c.pos + 1;
    Ok v

let read_bool c =
  match read_u8 c with
  | Ok 0 -> Ok false
  | Ok 1 -> Ok true
  | Ok t -> Error (Printf.sprintf "invalid bool tag %d" t)
  | Error e -> Error e

let read_u16_be c =
  match need c 2 with
  | Error e -> Error e
  | Ok () ->
    let b0 = Char.code (Bytes.get c.buf c.pos) in
    let b1 = Char.code (Bytes.get c.buf (c.pos + 1)) in
    c.pos <- c.pos + 2;
    Ok ((b0 lsl 8) lor b1)

let read_u32_be c =
  match need c 4 with
  | Error e -> Error e
  | Ok () ->
    let b0 = Char.code (Bytes.get c.buf c.pos) in
    let b1 = Char.code (Bytes.get c.buf (c.pos + 1)) in
    let b2 = Char.code (Bytes.get c.buf (c.pos + 2)) in
    let b3 = Char.code (Bytes.get c.buf (c.pos + 3)) in
    c.pos <- c.pos + 4;
    Ok ((b0 lsl 24) lor (b1 lsl 16) lor (b2 lsl 8) lor b3)

let read_int32_be buf off =
  let b i = Int32.of_int (Char.code (Bytes.get buf (off + i))) in
  Int32.logor
    (Int32.logor (Int32.shift_left (b 0) 24) (Int32.shift_left (b 1) 16))
    (Int32.logor (Int32.shift_left (b 2) 8) (b 3))

let read_list count f =
  let rec loop n acc =
    if n = 0 then Ok (List.rev acc)
    else
      match f () with
      | Error e -> Error e
      | Ok x -> loop (n - 1) (x :: acc)
  in
  loop count []

let ( let* ) = Result.bind

let decode (buf : bytes) : (ir_module, string) result =
  let total = Bytes.length buf in
  if total < 20 then Error "truncated TrammelIR buffer"
  else
    let body_end = total - 4 in
    let body = Bytes.sub buf 0 body_end in
    let expected = read_int32_be buf body_end in
    let actual = Crc32c.crc32c body in
    if expected <> actual then
      Error (Printf.sprintf "CRC32C mismatch: expected 0x%08lx actual 0x%08lx" expected actual)
    else
      let c = { buf = body; pos = 0; limit = body_end } in
      let* () = need c 16 in
      let m = Bytes.sub_string body 0 4 in
      c.pos <- 4;
      if m <> magic then Error "bad magic"
      else
        let* ver = read_u16_be c in
        if ver <> version then Error (Printf.sprintf "unsupported version %d" ver)
        else
          let* flags = read_u16_be c in
          let* payload_len = read_u32_be c in
          let* start_state = read_u32_be c in
          if payload_len <> body_end - 16 then Error "payload length mismatch"
          else
            let* str_n = read_u32_be c in
            let* strings =
              read_list str_n (fun () ->
                  let* slen = read_u32_be c in
                  let* () = need c slen in
                  let s = Bytes.sub_string body c.pos slen in
                  c.pos <- c.pos + slen;
                  Ok s)
            in
            let* ty_n = read_u32_be c in
            let* types =
              read_list ty_n (fun () ->
                  let* t_type_id = read_u32_be c in
                  let* t_name_str = read_u32_be c in
                  let* kt = read_u8 c in
                  let* t_kind = type_kind_of_tag kt in
                  let* mem_n = read_u32_be c in
                  let* t_members =
                    read_list mem_n (fun () ->
                        let* m_name_str = read_u32_be c in
                        let* m_type_id = read_u32_be c in
                        let* mk = read_u8 c in
                        let* m_kind = member_kind_of_tag mk in
                        let* pn = read_u32_be c in
                        let* m_param_type_ids = read_list pn (fun () -> read_u32_be c) in
                        Ok { m_name_str; m_type_id; m_kind; m_param_type_ids })
                  in
                  Ok { t_type_id; t_name_str; t_kind; t_members })
            in
            let* tbl_n = read_u32_be c in
            let* tables =
              read_list tbl_n (fun () ->
                  let* tbl_id = read_u32_be c in
                  let* tbl_name_str = read_u32_be c in
                  let* col_n = read_u32_be c in
                  let* tbl_columns =
                    read_list col_n (fun () ->
                        let* c_name_str = read_u32_be c in
                        let* dt = read_u8 c in
                        let* c_data_type = data_type_of_tag dt in
                        let* c_nullable = read_bool c in
                        let* c_is_primary_key = read_bool c in
                        Ok { c_name_str; c_data_type; c_nullable; c_is_primary_key })
                  in
                  Ok { tbl_id; tbl_name_str; tbl_columns })
            in
            let* tool_n = read_u32_be c in
            let* tools =
              read_list tool_n (fun () ->
                  let* tool_id = read_u32_be c in
                  let* tool_name_str = read_u32_be c in
                  let* tool_return_type_id = read_u32_be c in
                  let* tool_required_handle_type_id = read_u32_be c in
                  let* pn = read_u32_be c in
                  let* tool_params =
                    read_list pn (fun () ->
                        let* p_name_str = read_u32_be c in
                        let* dt = read_u8 c in
                        let* p_data_type = data_type_of_tag dt in
                        let* p_required = read_bool c in
                        let* p_ref_type_id = read_u32_be c in
                        let* en = read_u32_be c in
                        let* p_enum_values = read_list en (fun () -> read_u32_be c) in
                        Ok { p_name_str; p_data_type; p_required; p_ref_type_id; p_enum_values })
                  in
                  Ok
                    {
                      tool_id;
                      tool_name_str;
                      tool_return_type_id;
                      tool_required_handle_type_id;
                      tool_params;
                    })
            in
            let* pf_n = read_u32_be c in
            let* patch_files =
              read_list pf_n (fun () ->
                  let* pf_path_str = read_u32_be c in
                  let* pf_content_str = read_u32_be c in
                  Ok { pf_path_str; pf_content_str })
            in
            let* st_n = read_u32_be c in
            let* states =
              read_list st_n (fun () ->
                  let* st_id = read_u32_be c in
                  let* sk = read_u8 c in
                  let* st_kind = state_kind_of_tag sk in
                  let* st_flags = read_u8 c in
                  let* tr_n = read_u32_be c in
                  let* st_transitions =
                    read_list tr_n (fun () ->
                        let* tag = read_u8 c in
                        match tag with
                        | 0 ->
                          let* lo = read_u8 c in
                          let* hi = read_u8 c in
                          let* target = read_u32_be c in
                          Ok (Tr_byte_range { lo; hi; target })
                        | 1 ->
                          let* str_id = read_u32_be c in
                          let* target = read_u32_be c in
                          Ok (Tr_literal { str_id; target })
                        | 2 ->
                          let* callee = read_u32_be c in
                          let* return_state = read_u32_be c in
                          Ok (Tr_call { callee; return_state })
                        | 3 -> Ok Tr_return
                        | 4 ->
                          let* target = read_u32_be c in
                          Ok (Tr_epsilon { target })
                        | 5 ->
                          let* op_t = read_u8 c in
                          let* op = effect_op_of_tag op_t in
                          let* arg0 = read_u32_be c in
                          let* arg1 = read_u32_be c in
                          let* target = read_u32_be c in
                          Ok (Tr_effect { op; arg0; arg1; target })
                        | 6 ->
                          let* ek_t = read_u8 c in
                          let* env_kind = env_guard_of_tag ek_t in
                          let* param = read_u32_be c in
                          let* target = read_u32_be c in
                          Ok (Tr_env_guard { env_kind; param; target })
                        | t -> Error (Printf.sprintf "invalid transition tag %d" t))
                  in
                  Ok { st_id; st_kind; st_flags; st_transitions })
            in
            let* metadata_json_str = read_u32_be c in
            if c.pos <> c.limit then Error "trailing bytes in payload"
            else
              Ok
                {
                  flags;
                  start_state;
                  strings;
                  types;
                  tables;
                  tools;
                  patch_files;
                  states;
                  metadata_json_str;
                }
