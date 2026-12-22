let no_id = 0xffffffff
let flag_has_sql_schema = 1 lsl 0
let flag_has_tool_catalog = 1 lsl 1
let flag_has_symbol_scope = 1 lsl 2
let flag_has_patch_env = 1 lsl 3
let state_flag_context_independent = 1 lsl 0
let state_flag_deterministic_jump = 1 lsl 1

type type_kind =
  | Primitive
  | Struct
  | Module
  | Handle
  | Array
  | Nullable
  | Any_type

type member_kind = Field | Method

type member_def = {
  m_name_str : int;
  m_type_id : int;
  m_kind : member_kind;
  m_param_type_ids : int list;
}

type type_def = {
  t_type_id : int;
  t_name_str : int;
  t_kind : type_kind;
  t_members : member_def list;
}

type data_type =
  | Dt_int64
  | Dt_float64
  | Dt_text
  | Dt_bool
  | Dt_timestamp_ns
  | Dt_binary
  | Dt_json
  | Dt_any

type column_def = {
  c_name_str : int;
  c_data_type : data_type;
  c_nullable : bool;
  c_is_primary_key : bool;
}

type table_def = {
  tbl_id : int;
  tbl_name_str : int;
  tbl_columns : column_def list;
}

type param_def = {
  p_name_str : int;
  p_data_type : data_type;
  p_required : bool;
  p_ref_type_id : int;
  p_enum_values : int list;
}

type tool_def = {
  tool_id : int;
  tool_name_str : int;
  tool_return_type_id : int;
  tool_required_handle_type_id : int;
  tool_params : param_def list;
}

type patch_file_def = {
  pf_path_str : int;
  pf_content_str : int;
}

type state_kind =
  | St_normal
  | St_accept
  | St_patch_search
  | St_patch_replace
  | St_sql_from_table
  | St_sql_select_col
  | St_sql_where_col
  | St_tool_name
  | St_tool_arg_key
  | St_tool_arg_val
  | St_symbol_ident
  | St_member_access
  | St_wildcard_loop

type effect_op =
  | Eff_push_scope
  | Eff_pop_scope
  | Eff_bind_symbol
  | Eff_require_symbol
  | Eff_require_member
  | Eff_bind_sql_alias
  | Eff_require_sql_column
  | Eff_bind_tool_name
  | Eff_require_tool_arg
  | Eff_enter_patch_search
  | Eff_exit_patch_search
  | Eff_enter_patch_replace
  | Eff_exit_patch_replace
  | Eff_emit_jump_hint

type env_guard_kind =
  | Eg_patch_search
  | Eg_sql_table
  | Eg_sql_column
  | Eg_tool_name
  | Eg_tool_arg_key
  | Eg_symbol_member
  | Eg_symbol_binding

type transition =
  | Tr_byte_range of { lo : int; hi : int; target : int }
  | Tr_literal of { str_id : int; target : int }
  | Tr_call of { callee : int; return_state : int }
  | Tr_return
  | Tr_epsilon of { target : int }
  | Tr_effect of { op : effect_op; arg0 : int; arg1 : int; target : int }
  | Tr_env_guard of { env_kind : env_guard_kind; param : int; target : int }

type state_def = {
  st_id : int;
  st_kind : state_kind;
  st_flags : int;
  st_transitions : transition list;
}

type ir_module = {
  flags : int;
  start_state : int;
  strings : string list;
  types : type_def list;
  tables : table_def list;
  tools : tool_def list;
  patch_files : patch_file_def list;
  states : state_def list;
  metadata_json_str : int;
}

type builder = {
  mutable b_flags : int;
  mutable b_start : int;
  mutable b_strings : string list;
  str_tbl : (string, int) Hashtbl.t;
  mutable b_types : type_def list;
  mutable b_tables : table_def list;
  mutable b_tools : tool_def list;
  mutable b_patch_files : patch_file_def list;
  mutable b_states : state_def list;
  mutable b_meta : int;
}

let create_builder () =
  {
    b_flags = 0;
    b_start = 0;
    b_strings = [];
    str_tbl = Hashtbl.create 64;
    b_types = [];
    b_tables = [];
    b_tools = [];
    b_patch_files = [];
    b_states = [];
    b_meta = no_id;
  }

let intern b s =
  match Hashtbl.find_opt b.str_tbl s with
  | Some id -> id
  | None ->
    let id = Hashtbl.length b.str_tbl in
    Hashtbl.add b.str_tbl s id;
    b.b_strings <- s :: b.b_strings;
    id

let add_type b name kind members =
  let id = List.length b.b_types in
  let name_str = intern b name in
  let mdefs =
    List.map
      (fun (mname, mtype, mkind, params) ->
        {
          m_name_str = intern b mname;
          m_type_id = mtype;
          m_kind = mkind;
          m_param_type_ids = params;
        })
      members
  in
  b.b_types <- { t_type_id = id; t_name_str = name_str; t_kind = kind; t_members = mdefs } :: b.b_types;
  id

let add_table b name cols =
  let id = List.length b.b_tables in
  let name_str = intern b name in
  let cdefs =
    List.map
      (fun (cname, dt, nullable, pk) ->
        {
          c_name_str = intern b cname;
          c_data_type = dt;
          c_nullable = nullable;
          c_is_primary_key = pk;
        })
      cols
  in
  b.b_tables <- { tbl_id = id; tbl_name_str = name_str; tbl_columns = cdefs } :: b.b_tables;
  id

let add_tool b name ~return_type_id ~required_handle_type_id params =
  let id = List.length b.b_tools in
  let name_str = intern b name in
  let pdefs =
    List.map
      (fun (pname, dt, req, ref_ty, enums) ->
        {
          p_name_str = intern b pname;
          p_data_type = dt;
          p_required = req;
          p_ref_type_id = ref_ty;
          p_enum_values = List.map (intern b) enums;
        })
      params
  in
  b.b_tools <-
    {
      tool_id = id;
      tool_name_str = name_str;
      tool_return_type_id = return_type_id;
      tool_required_handle_type_id = required_handle_type_id;
      tool_params = pdefs;
    }
    :: b.b_tools;
  id

let add_patch_file b ~path ~content =
  let id = List.length b.b_patch_files in
  b.b_patch_files <-
    { pf_path_str = intern b path; pf_content_str = intern b content } :: b.b_patch_files;
  id

let add_state b kind flags transitions =
  let id = List.length b.b_states in
  b.b_states <- { st_id = id; st_kind = kind; st_flags = flags; st_transitions = transitions } :: b.b_states;
  id

let set_state_transitions b id trs =
  b.b_states <-
    List.map (fun st -> if st.st_id = id then { st with st_transitions = trs } else st) b.b_states

let set_start_state b id = b.b_start <- id
let set_flags b f = b.b_flags <- f
let set_metadata_json b s = b.b_meta <- intern b s

let finalize b =
  {
    flags = b.b_flags;
    start_state = b.b_start;
    strings = List.rev b.b_strings;
    types = List.rev b.b_types;
    tables = List.rev b.b_tables;
    tools = List.rev b.b_tools;
    patch_files = List.rev b.b_patch_files;
    states = List.rev b.b_states;
    metadata_json_str = b.b_meta;
  }
