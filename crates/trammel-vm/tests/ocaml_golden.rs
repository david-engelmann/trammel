//! Cross-language golden fixture test verifying OCaml `trammelc` output in Rust `trammel-ir`/`trammel-vm`.

use std::sync::Arc;

use trammel_bpe::VocabTrie;
use trammel_ir::decode;
use trammel_vm::TrammelVm;

#[test]
fn decodes_and_runs_ocaml_golden_trammel_ir() {
    let bytes = include_bytes!("../../../fixtures/golden.trml.bin");
    let module = decode(bytes).expect("OCaml golden TrammelIR v1 must verify CRC32C and validate");
    assert_eq!(module.tables.len(), 2);
    assert_eq!(module.tools.len(), 16);
    assert_eq!(module.patch_files.len(), 1);
    assert_eq!(module.types.len(), 4);

    let tokens: Vec<Vec<u8>> = (0..128u8).map(|b| vec![b]).collect();
    let trie = Arc::new(VocabTrie::from_tokens(&tokens));
    let mut vm = TrammelVm::from_ir(trie, module);
    assert!(!vm.is_terminated());
    vm.accept_string("FROM ")
        .expect("golden IR accepts literal 'FROM '");
    assert!(vm.is_terminated());
}
