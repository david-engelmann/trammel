(* SQL DDL (`CREATE TABLE ...`) and lightweight Arrow JSON schema catalog compiler. *)

open Ir

type parsed_col = {
  col_name : string;
  col_type : data_type;
  col_nullable : bool;
  col_pk : bool;
}

type parsed_table = {
  table_name : string;
  columns : parsed_col list;
}

let is_ws c = c = ' ' || c = '\n' || c = '\r' || c = '\t'

let trim s =
  let len = String.length s in
  let i = ref 0 in
  while !i < len && is_ws s.[!i] do incr i done;
  let j = ref (len - 1) in
  while !j >= !i && is_ws s.[!j] do decr j done;
  if !j < !i then "" else String.sub s !i (!j - !i + 1)

let split_char s ch =
  let len = String.length s in
  let rec loop i start acc =
    if i = len then List.rev (trim (String.sub s start (len - start)) :: acc)
    else if s.[i] = ch then loop (i + 1) (i + 1) (trim (String.sub s start (i - start)) :: acc)
    else loop (i + 1) start acc
  in
  List.filter (fun x -> x <> "") (loop 0 0 [])

let tokenize_ws s =
  let len = String.length s in
  let rec skip i = if i < len && is_ws s.[i] then skip (i + 1) else i in
  let rec take i = if i < len && not (is_ws s.[i]) then take (i + 1) else i in
  let rec loop i acc =
    let s0 = skip i in
    if s0 >= len then List.rev acc
    else
      let e0 = take s0 in
      loop e0 (String.sub s s0 (e0 - s0) :: acc)
  in
  loop 0 []

let parse_dtype raw =
  match String.uppercase_ascii raw with
  | "INT" | "INT64" | "BIGINT" | "INTEGER" | "I64" -> Ok Dt_int64
  | "FLOAT" | "FLOAT64" | "DOUBLE" | "REAL" | "NUMERIC" | "F64" -> Ok Dt_float64
  | "TEXT" | "VARCHAR" | "STRING" | "UTF8" -> Ok Dt_text
  | "BOOL" | "BOOLEAN" -> Ok Dt_bool
  | "TIMESTAMP" | "TIMESTAMP_NS" -> Ok Dt_timestamp_ns
  | "BINARY" | "BLOB" | "BYTES" -> Ok Dt_binary
  | "JSON" -> Ok Dt_json
  | "ANY" -> Ok Dt_any
  | other -> Error (Printf.sprintf "unsupported SQL/Arrow column type '%s'" other)

let parse_col_def raw =
  let tokens = tokenize_ws raw in
  match tokens with
  | name :: ty_tok :: rest ->
    let base_ty =
      match String.index_opt ty_tok '(' with
      | Some idx -> String.sub ty_tok 0 idx
      | None -> ty_tok
    in
    (match parse_dtype base_ty with
    | Error e -> Error e
    | Ok col_type ->
      let upper = List.map String.uppercase_ascii rest in
      let col_pk = List.mem "PRIMARY" upper && List.mem "KEY" upper in
      let not_null = List.mem "NOT" upper && List.mem "NULL" upper in
      let col_nullable = not (not_null || col_pk) in
      Ok { col_name = name; col_type; col_nullable; col_pk })
  | _ -> Error (Printf.sprintf "invalid column definition: '%s'" raw)

let parse_create_stmt stmt =
  let s = trim stmt in
  let upper = String.uppercase_ascii s in
  let prefix = "CREATE TABLE " in
  let plen = String.length prefix in
  if String.length s < plen || String.sub upper 0 plen <> prefix then
    Error (Printf.sprintf "expected CREATE TABLE statement, got '%s'" s)
  else
    match String.index_opt s '(' with
    | None -> Error "missing '(' in CREATE TABLE statement"
    | Some lp ->
      (match String.rindex_opt s ')' with
      | None -> Error "missing ')' in CREATE TABLE statement"
      | Some rp when rp <= lp -> Error "malformed parentheses in CREATE TABLE statement"
      | Some rp ->
        let table_name = trim (String.sub s plen (lp - plen)) in
        let inner = String.sub s (lp + 1) (rp - lp - 1) in
        let raw_cols = split_char inner ',' in
        let rec loop acc = function
          | [] -> Ok { table_name; columns = List.rev acc }
          | c :: cs ->
            (match parse_col_def c with
            | Error e -> Error e
            | Ok col -> loop (col :: acc) cs)
        in
        loop [] raw_cols)

let parse_ddl sql =
  let stmts = split_char sql ';' in
  let rec loop acc = function
    | [] -> Ok (List.rev acc)
    | s :: ss ->
      (match parse_create_stmt s with
      | Error e -> Error e
      | Ok tbl -> loop (tbl :: acc) ss)
  in
  loop [] stmts

let compile_ddl b sql =
  match parse_ddl sql with
  | Error e -> Error e
  | Ok tables ->
    let ids =
      List.map
        (fun t ->
          let cols =
            List.map (fun c -> (c.col_name, c.col_type, c.col_nullable, c.col_pk)) t.columns
          in
          add_table b t.table_name cols)
        tables
    in
    Ok ids

let extract_json_string line key =
  let needle = "\"" ^ key ^ "\"" in
  let nlen = String.length needle in
  let len = String.length line in
  let rec find i =
    if i + nlen > len then None
    else if String.sub line i nlen = needle then Some (i + nlen)
    else find (i + 1)
  in
  match find 0 with
  | None -> None
  | Some after_key ->
    (match String.index_from_opt line after_key ':' with
    | None -> None
    | Some colon ->
      (match String.index_from_opt line (colon + 1) '"' with
      | None -> None
      | Some q1 ->
        (match String.index_from_opt line (q1 + 1) '"' with
        | None -> None
        | Some q2 -> Some (String.sub line (q1 + 1) (q2 - q1 - 1)))))

let compile_arrow_json_schema b json =
  let lines = split_char json '\n' in
  let table_name =
    match List.find_map (fun l -> extract_json_string l "table") lines with
    | Some n -> n
    | None -> "arrow_table"
  in
  let cols =
    List.filter_map
      (fun l ->
        match (extract_json_string l "name", extract_json_string l "type") with
        | Some cname, Some tname ->
          (match parse_dtype tname with
          | Ok dt -> Some (cname, dt, true, false)
          | Error _ -> None)
        | _ -> None)
      lines
  in
  if cols = [] then Error "no valid Arrow fields found in JSON schema"
  else Ok (add_table b table_name cols)
