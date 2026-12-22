(* Polyglot receiver-type scope and dependent MCP/SDK tool catalog compiler. *)

open Ir

let compile_sample_scope b =
  let ty_i64 = add_type b "i64" Primitive [] in
  let ty_handle = add_type b "SessionHandle" Handle [] in
  let ty_client =
    add_type b "DbClient" Struct
      [
        ("connect", ty_handle, Method, []);
        ("execute", ty_i64, Method, [ ty_i64 ]);
        ("close", ty_i64, Method, []);
      ]
  in
  (ty_handle, ty_client)

let compile_tool_catalog b ~count =
  let ty_handle = add_type b "ToolSession" Handle [] in
  let rec loop i acc =
    if i >= count then List.rev acc
    else
      let name = Printf.sprintf "mcp_tool_%04d" i in
      let return_type_id = if i = 0 then ty_handle else no_id in
      let required_handle_type_id = if i = 1 then ty_handle else no_id in
      let params =
        [
          ("id", Dt_int64, true, no_id, []);
          ("env", Dt_text, false, no_id, [ "dev"; "prod" ]);
        ]
      in
      let tid = add_tool b name ~return_type_id ~required_handle_type_id params in
      loop (i + 1) (tid :: acc)
  in
  loop 0 []
