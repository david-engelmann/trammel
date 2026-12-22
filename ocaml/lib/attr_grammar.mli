type attr_dir = Inherited | Synthesized

type attr_decl = {
  name : string;
  dir : attr_dir;
  ty : Ir.data_type;
}

type rule_rhs =
  | R_lit of string
  | R_byte_range of int * int
  | R_call of string
  | R_push_scope
  | R_pop_scope
  | R_guard of Ir.env_guard_kind * int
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

val typecheck : grammar_spec -> (unit, string) result
val compile : Ir.builder -> grammar_spec -> (int, string) result
