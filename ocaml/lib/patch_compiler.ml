(* Compiles a SEARCH/REPLACE PatchEnv module targeting SuffixAutomatonFileEnv. *)

open Ir

let compile_patch_module ~path ~content =
  let b = create_builder () in
  let pf_idx = add_patch_file b ~path ~content in
  let s_open = intern b "<<<<<<< SEARCH\n" in
  let s_sep = intern b "=======\n" in
  let s_close = intern b ">>>>>>> REPLACE\n" in
  let s_accept = add_state b St_accept state_flag_context_independent [] in
  let s_rep_exit =
    add_state b St_normal 0
      [ Tr_effect { op = Eff_exit_patch_replace; arg0 = 0; arg1 = 0; target = s_accept } ]
  in
  let s_rep =
    add_state b St_patch_replace 0
      [
        Tr_byte_range { lo = 0x20; hi = 0x7e; target = 0 };
        Tr_literal { str_id = s_close; target = s_rep_exit };
      ]
  in
  let s_rep_enter =
    add_state b St_normal 0
      [ Tr_effect { op = Eff_enter_patch_replace; arg0 = pf_idx; arg1 = 0; target = s_rep } ]
  in
  let s_search_exit =
    add_state b St_normal 0
      [ Tr_effect { op = Eff_exit_patch_search; arg0 = 0; arg1 = 0; target = s_rep_enter } ]
  in
  let s_search_sep =
    add_state b St_patch_search 0
      [
        Tr_env_guard { env_kind = Eg_patch_search; param = pf_idx; target = s_search_exit };
        Tr_literal { str_id = s_sep; target = s_search_exit };
      ]
  in
  let s_search_enter =
    add_state b St_normal 0
      [ Tr_effect { op = Eff_enter_patch_search; arg0 = pf_idx; arg1 = 0; target = s_search_sep } ]
  in
  let s_start =
    add_state b St_normal (state_flag_context_independent lor state_flag_deterministic_jump)
      [ Tr_literal { str_id = s_open; target = s_search_enter } ]
  in
  set_start_state b s_start;
  set_flags b flag_has_patch_env;
  set_metadata_json b "{\"compiler\":\"trammelc-ocaml\",\"version\":\"0.1.0\"}";
  finalize b
