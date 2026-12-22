type parsed_col = {
  col_name : string;
  col_type : Ir.data_type;
  col_nullable : bool;
  col_pk : bool;
}

type parsed_table = {
  table_name : string;
  columns : parsed_col list;
}

val parse_ddl : string -> (parsed_table list, string) result
val compile_ddl : Ir.builder -> string -> (int list, string) result
val compile_arrow_json_schema : Ir.builder -> string -> (int, string) result
