(* Pure OCaml Castagnoli CRC32C checksum (polynomial 0x82f63b78 reflected). *)

let poly = 0x82f63b78l

let table =
  let tbl = Array.make 256 0l in
  for i = 0 to 255 do
    let crc = ref (Int32.of_int i) in
    for _ = 0 to 7 do
      if Int32.logand !crc 1l <> 0l then
        crc := Int32.logxor (Int32.shift_right_logical !crc 1) poly
      else
        crc := Int32.shift_right_logical !crc 1
    done;
    tbl.(i) <- !crc
  done;
  tbl

let crc32c_slice buf off len =
  let crc = ref 0xffffffffl in
  for i = off to off + len - 1 do
    let b = Char.code (Bytes.get buf i) in
    let idx = Int32.to_int (Int32.logand (Int32.logxor !crc (Int32.of_int b)) 0xffl) in
    crc := Int32.logxor table.(idx) (Int32.shift_right_logical !crc 8)
  done;
  Int32.lognot !crc

let crc32c buf = crc32c_slice buf 0 (Bytes.length buf)
let crc32c_string s = crc32c (Bytes.unsafe_of_string s)
