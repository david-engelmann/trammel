open Trammel_compiler

let test_crc32c_vector () =
  let got = Crc32c.crc32c_string "123456789" in
  Alcotest.(check int32) "standard CRC32C vector" 0xe3069283l got;
  Alcotest.(check int32) "empty vector" 0x0l (Crc32c.crc32c_string "")

let make_full_module () =
  let b = Ir.create_builder () in
  let ddl =
    "CREATE TABLE orders (id BIGINT PRIMARY KEY, amount DOUBLE NOT NULL, status TEXT, active BOOL);\n\
     CREATE TABLE users (id BIGINT PRIMARY KEY, email TEXT);"
  in
  (match Sql_schema.compile_ddl b ddl with
  | Ok ids -> Alcotest.(check int) "two tables" 2 (List.length ids)
  | Error e -> Alcotest.fail e);
  let _ = Scope_compiler.compile_sample_scope b in
  let tools = Scope_compiler.compile_tool_catalog b ~count:1024 in
  Alcotest.(check int) "1024 tools compiled" 1024 (List.length tools);
  let _ = Ir.add_patch_file b ~path:"src/lib.rs" ~content:"fn f() -> i32 { 1 }\n" in
  let s_accept = Ir.add_state b Ir.St_accept Ir.state_flag_context_independent [] in
  let s_lit = Ir.intern b "FROM " in
  let s_start =
    Ir.add_state b Ir.St_normal Ir.state_flag_deterministic_jump
      [ Ir.Tr_literal { str_id = s_lit; target = s_accept } ]
  in
  Ir.set_start_state b s_start;
  Ir.set_flags b
    (Ir.flag_has_sql_schema lor Ir.flag_has_tool_catalog
     lor Ir.flag_has_symbol_scope lor Ir.flag_has_patch_env);
  Ir.set_metadata_json b "{\"suite\":\"alcotest\"}";
  Ir.finalize b

let test_ir_roundtrip_and_tamper () =
  let m = make_full_module () in
  let encoded = Codec.encode m in
  Alcotest.(check string) "TRML magic" "TRML" (Bytes.sub_string encoded 0 4);
  (match Codec.decode encoded with
  | Ok decoded ->
    Alcotest.(check int) "states match" (List.length m.states) (List.length decoded.states);
    Alcotest.(check int) "tables match" (List.length m.tables) (List.length decoded.tables);
    Alcotest.(check int) "tools match" 1024 (List.length decoded.tools)
  | Error e -> Alcotest.fail e);
  let tampered = Bytes.copy encoded in
  let mid = Bytes.length tampered / 2 in
  let old_b = Char.code (Bytes.get tampered mid) in
  Bytes.set tampered mid (Char.chr (old_b lxor 0x01));
  match Codec.decode tampered with
  | Ok _ -> Alcotest.fail "tampered bytecode must fail CRC32C"
  | Error _ -> ()

let test_attr_grammar_checks () =
  let good : Attr_grammar.grammar_spec =
    {
      start = "stmt";
      attrs = [];
      productions =
        [
          {
            lhs = "stmt";
            rhs =
              [
                Attr_grammar.R_push_scope;
                Attr_grammar.R_lit "FROM ";
                Attr_grammar.R_guard (Ir.Eg_sql_table, 0);
                Attr_grammar.R_pop_scope;
              ];
          };
        ];
    }
  in
  (match Attr_grammar.typecheck good with
  | Ok () -> ()
  | Error e -> Alcotest.fail e);
  let unbalanced : Attr_grammar.grammar_spec =
    {
      start = "stmt";
      attrs = [];
      productions = [ { lhs = "stmt"; rhs = [ Attr_grammar.R_push_scope ] } ];
    }
  in
  (match Attr_grammar.typecheck unbalanced with
  | Ok () -> Alcotest.fail "unbalanced scope must fail"
  | Error _ -> ());
  let undef : Attr_grammar.grammar_spec =
    {
      start = "stmt";
      attrs = [];
      productions = [ { lhs = "stmt"; rhs = [ Attr_grammar.R_call "missing" ] } ];
    }
  in
  match Attr_grammar.typecheck undef with
  | Ok () -> Alcotest.fail "undefined nonterminal must fail"
  | Error _ -> ()

let test_arrow_json_schema () =
  let b = Ir.create_builder () in
  let schema =
    "{\n  \"table\": \"events\",\n\
     { \"name\": \"ts\", \"type\": \"timestamp_ns\" }\n\
     { \"name\": \"payload\", \"type\": \"binary\" }\n}"
  in
  match Sql_schema.compile_arrow_json_schema b schema with
  | Ok _ ->
    let m = Ir.finalize b in
    Alcotest.(check int) "one table" 1 (List.length m.tables);
    Alcotest.(check int) "two cols" 2 (List.length (List.hd m.tables).tbl_columns)
  | Error e -> Alcotest.fail e

let qcheck_roundtrip_prop () =
  let gen = QCheck.Gen.(pair (string_size ~gen:printable (1 -- 24)) (int_range 0 255)) in
  let prop =
    QCheck.Test.make ~count:200 ~name:"trammel_ir_codec_roundtrip"
      (QCheck.make gen)
      (fun (lit, lo) ->
        let b = Ir.create_builder () in
        let sid = Ir.intern b lit in
        let acc = Ir.add_state b Ir.St_accept Ir.state_flag_context_independent [] in
        let st =
          Ir.add_state b Ir.St_normal 0
            [
              Ir.Tr_literal { str_id = sid; target = acc };
              Ir.Tr_byte_range { lo; hi = lo; target = acc };
            ]
        in
        Ir.set_start_state b st;
        let m = Ir.finalize b in
        match Codec.decode (Codec.encode m) with
        | Ok d -> d = m
        | Error _ -> false)
  in
  QCheck.Test.check_exn prop

let () =
  Alcotest.run "trammel-compiler"
    [
      ( "codec",
        [
          Alcotest.test_case "crc32c vector" `Quick test_crc32c_vector;
          Alcotest.test_case "roundtrip and tamper" `Quick test_ir_roundtrip_and_tamper;
          Alcotest.test_case "qcheck roundtrip" `Quick qcheck_roundtrip_prop;
        ] );
      ( "frontend",
        [
          Alcotest.test_case "attr grammar typecheck" `Quick test_attr_grammar_checks;
          Alcotest.test_case "arrow json schema" `Quick test_arrow_json_schema;
        ] );
    ]
