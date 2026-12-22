open Cmdliner
open Trammel_compiler

let write_file path data =
  let oc = open_out_bin path in
  output_bytes oc data;
  close_out oc

let run_emit_golden out_path tool_count =
  let b = Ir.create_builder () in
  let ddl =
    "CREATE TABLE orders (id BIGINT PRIMARY KEY, user_id BIGINT NOT NULL, amount DOUBLE, status TEXT, settled BOOL);\n\
     CREATE TABLE users (id BIGINT PRIMARY KEY, email TEXT NOT NULL);"
  in
  (match Sql_schema.compile_ddl b ddl with
  | Error e -> failwith e
  | Ok _ -> ());
  let _ = Scope_compiler.compile_sample_scope b in
  let _ = Scope_compiler.compile_tool_catalog b ~count:tool_count in
  let _ =
    Ir.add_patch_file b ~path:"src/orders.rs"
      ~content:"fn process_order(id: u64) -> u64 {\n    id + 1\n}\n"
  in
  let s_accept = Ir.add_state b Ir.St_accept Ir.state_flag_context_independent [] in
  let s_from = Ir.intern b "FROM " in
  let s_start =
    Ir.add_state b Ir.St_normal Ir.state_flag_deterministic_jump
      [ Ir.Tr_literal { str_id = s_from; target = s_accept } ]
  in
  Ir.set_start_state b s_start;
  Ir.set_flags b
    (Ir.flag_has_sql_schema lor Ir.flag_has_tool_catalog
     lor Ir.flag_has_symbol_scope lor Ir.flag_has_patch_env);
  Ir.set_metadata_json b "{\"compiler\":\"trammelc\",\"ir_version\":1}";
  let m = Ir.finalize b in
  let encoded = Codec.encode m in
  write_file out_path encoded;
  Printf.printf "Wrote %d bytes of CRC32C-verified TrammelIR v1 to %s\n"
    (Bytes.length encoded) out_path;
  0

let out_arg =
  Arg.(required & opt (some string) None & info [ "o"; "out" ] ~docv:"FILE" ~doc:"Output .trml.bin path")

let tools_arg =
  Arg.(value & opt int 16 & info [ "tools" ] ~docv:"N" ~doc:"Number of catalog tools to emit")

let emit_cmd =
  let doc = "Emit a golden CRC32C-verified TrammelIR v1 module" in
  Cmd.v (Cmd.info "emit-golden" ~doc) Term.(const run_emit_golden $ out_arg $ tools_arg)

let root_cmd =
  let doc = "trammelc: OCaml attribute-grammar and schema compiler emitting TrammelIR v1" in
  Cmd.group (Cmd.info "trammelc" ~version:"0.1.0" ~doc) [ emit_cmd ]

let () = exit (Cmd.eval' root_cmd)
