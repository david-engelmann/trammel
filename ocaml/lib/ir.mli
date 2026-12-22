val no_id : int
val flag_has_sql_schema : int
val flag_has_tool_catalog : int
val flag_has_symbol_scope : int
val flag_has_patch_env : int
val state_flag_context_independent : int
val state_flag_deterministic_jump : int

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

type builder

val create_builder : unit -> builder
val intern : builder -> string -> int
val add_type : builder -> string -> type_kind -> (string * int * member_kind * int list) list -> int
val add_table : builder -> string -> (string * data_type * bool * bool) list -> int
val add_tool :
  builder ->
  string ->
  return_type_id:int ->
  required_handle_type_id:int ->
  (string * data_type * bool * int * string list) list ->
  int
val add_patch_file : builder -> path:string -> content:string -> int
val add_state : builder -> state_kind -> int -> transition list -> int
val set_state_transitions : builder -> int -> transition list -> unit
val set_start_state : builder -> int -> unit
val set_flags : builder -> int -> unit
val set_metadata_json : builder -> string -> unit
val finalize : builder -> ir_module
