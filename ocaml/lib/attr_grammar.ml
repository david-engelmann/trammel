(* Bidirectional attribute-grammar checker and lowering pass into TrammelIR v1. *)

open Ir

type attr_dir = Inherited | Synthesized

type attr_decl = {
  name : string;
  dir : attr_dir;
  ty : data_type;
}

type rule_rhs =
  | R_lit of string
  | R_byte_range of int * int
  | R_call of string
  | R_push_scope
  | R_pop_scope
  | R_guard of env_guard_kind * int
  | R_jump_hint of string

type production = {
  lhs : string;
  rhs : rule_rhs list;
}

type grammar_spec = {
  start : string;
  attrs : (string * attr_decl list) list;
  productions : production list;
}

let typecheck spec =
  let defined = Hashtbl.create 32 in
  List.iter (fun p -> Hashtbl.replace defined p.lhs ()) spec.productions;
  if not (Hashtbl.mem defined spec.start) then
    Error (Printf.sprintf "start nonterminal '%s' has no production" spec.start)
  else
    let rec check_prods = function
      | [] -> Ok ()
      | p :: rest ->
        let scope_depth = ref 0 in
        let rec check_rhs = function
          | [] ->
            if !scope_depth <> 0 then
              Error
                (Printf.sprintf
                   "production '%s' has unbalanced scope depth (%d)"
                   p.lhs !scope_depth)
            else Ok ()
          | R_push_scope :: xs ->
            incr scope_depth;
            check_rhs xs
          | R_pop_scope :: xs ->
            if !scope_depth <= 0 then
              Error (Printf.sprintf "production '%s' pops from empty scope" p.lhs)
            else (
              decr scope_depth;
              check_rhs xs)
          | R_call target :: xs ->
            if not (Hashtbl.mem defined target) then
              Error
                (Printf.sprintf
                   "production '%s' calls undefined nonterminal '%s'"
                   p.lhs target)
            else check_rhs xs
          | R_byte_range (lo, hi) :: xs ->
            if lo < 0 || hi > 255 || lo > hi then
              Error (Printf.sprintf "production '%s' has invalid byte range [%d, %d]" p.lhs lo hi)
            else check_rhs xs
          | _ :: xs -> check_rhs xs
        in
        match check_rhs p.rhs with
        | Error e -> Error e
        | Ok () -> check_prods rest
    in
    check_prods spec.productions

let compile b spec =
  match typecheck spec with
  | Error e -> Error e
  | Ok () ->
    let nt_entry = Hashtbl.create 32 in
    let unique_lhs =
      List.fold_left
        (fun acc p -> if List.mem p.lhs acc then acc else p.lhs :: acc)
        [] spec.productions
    in
    List.iter
      (fun nt ->
        let sid = add_state b St_normal 0 [] in
        Hashtbl.replace nt_entry nt sid)
      unique_lhs;
    let accept_id = add_state b St_accept state_flag_context_independent [] in
    let start_nt_state = Hashtbl.find nt_entry spec.start in
    let entry_id =
      add_state b St_normal 0 [ Tr_call { callee = start_nt_state; return_state = accept_id } ]
    in
    (* Chain each production's RHS into states appended as epsilon branches from nt_entry. *)
    let transitions_by_nt : (string, transition list) Hashtbl.t = Hashtbl.create 32 in
    List.iter
      (fun p ->
        let ret_id = add_state b St_normal 0 [ Tr_return ] in
        let next_st = ref ret_id in
        List.iter
          (fun item ->
            let cur =
              match item with
              | R_lit s ->
                let sid = intern b s in
                add_state b St_normal state_flag_context_independent
                  [ Tr_literal { str_id = sid; target = !next_st } ]
              | R_byte_range (lo, hi) ->
                add_state b St_normal state_flag_context_independent
                  [ Tr_byte_range { lo; hi; target = !next_st } ]
              | R_call callee ->
                let cid = Hashtbl.find nt_entry callee in
                add_state b St_normal 0 [ Tr_call { callee = cid; return_state = !next_st } ]
              | R_push_scope ->
                add_state b St_normal 0
                  [ Tr_effect { op = Eff_push_scope; arg0 = 0; arg1 = 0; target = !next_st } ]
              | R_pop_scope ->
                add_state b St_normal 0
                  [ Tr_effect { op = Eff_pop_scope; arg0 = 0; arg1 = 0; target = !next_st } ]
              | R_guard (ek, param) ->
                add_state b St_sql_where_col 0
                  [ Tr_env_guard { env_kind = ek; param; target = !next_st } ]
              | R_jump_hint s ->
                let sid = intern b s in
                add_state b St_normal state_flag_deterministic_jump
                  [ Tr_effect { op = Eff_emit_jump_hint; arg0 = sid; arg1 = 0; target = !next_st } ]
            in
            next_st := cur)
          (List.rev p.rhs);
        let prev =
          match Hashtbl.find_opt transitions_by_nt p.lhs with
          | Some xs -> xs
          | None -> []
        in
        Hashtbl.replace transitions_by_nt p.lhs (Tr_epsilon { target = !next_st } :: prev))
      spec.productions;
    Hashtbl.iter
      (fun nt sid ->
        match Hashtbl.find_opt transitions_by_nt nt with
        | Some trs -> set_state_transitions b sid (List.rev trs)
        | None -> ())
      nt_entry;
    set_start_state b entry_id;
    Ok entry_id
