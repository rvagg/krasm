//! Loading a module takes host stack and time in proportion to its size,
//! however its blocks nest.
//!
//! The modules are built as bytes, because their nesting is far beyond what
//! the text parser accepts. A host stack overflow aborts the test process.

use krasm::parser::{self, reader::Reader};
use krasm::{Store, ValidatedModule, encoder};
use std::collections::HashMap;
use std::thread;
use std::time::{Duration, Instant};

const HOST_STACK: usize = 256 << 10;

const BLOCK: &[u8] = &[0x02, 0x40];
const LOOP: &[u8] = &[0x03, 0x40];
const IF: &[u8] = &[0x41, 0x01, 0x04, 0x40]; // i32.const 1, if
const ELSE: &[u8] = &[0x05];
const END: &[u8] = &[0x0b];
const BR_0: &[u8] = &[0x0c, 0x00];
const DROP: &[u8] = &[0x1a];
const I32_CONST: &[u8] = &[0x41, 0x00];

fn write_uleb128(mut value: usize, out: &mut Vec<u8>) {
    while value >= 0x80 {
        out.push(value as u8 | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

/// A module whose only function, exported as `run`, has type `[] -> []`, no
/// locals and `code` before its closing `end`.
fn module(code: &[u8]) -> Vec<u8> {
    let mut file = b"\0asm\x01\0\0\0".to_vec();
    file.extend([0x01, 0x04, 0x01, 0x60, 0x00, 0x00]); // type
    file.extend([0x03, 0x02, 0x01, 0x00]); // function
    file.extend([0x07, 0x07, 0x01, 0x03, b'r', b'u', b'n', 0x00, 0x00]); // export
    let mut contents = vec![0x01];
    write_uleb128(code.len() + 2, &mut contents);
    contents.push(0x00);
    contents.extend(code);
    contents.extend(END);
    file.push(0x0a);
    write_uleb128(contents.len(), &mut file);
    file.extend(contents);
    file
}

fn parse(file: Vec<u8>) -> ValidatedModule {
    parser::parse(&HashMap::new(), "test", &mut Reader::new(file)).unwrap()
}

#[test]
fn deep_nesting_loads_in_bounded_host_stack() {
    const DEPTH: usize = 100_000;
    let cases = [
        ("block", [BLOCK.repeat(DEPTH), END.repeat(DEPTH)].concat()),
        ("loop", [LOOP.repeat(DEPTH), END.repeat(DEPTH)].concat()),
        ("if", [IF.repeat(DEPTH), END.repeat(DEPTH)].concat()),
        ("else", [[IF, ELSE].concat().repeat(DEPTH), END.repeat(DEPTH)].concat()),
        (
            "dead code",
            [BLOCK, BR_0, &BLOCK.repeat(DEPTH), &END.repeat(DEPTH), END].concat(),
        ),
    ];
    for (name, code) in cases {
        let load = move || {
            let file = module(&code);
            let parsed = parse(file.clone());
            let mut store = Store::new();
            let id = store.create_instance(&parsed, None).unwrap();
            store.invoke_export(id, "run", vec![], None).unwrap();
            drop(store);

            let edited = ValidatedModule::new(parsed.into_inner().unwrap()).unwrap();
            assert!(encoder::encode(&edited).unwrap() == file, "{name} changed in encoding");
        };
        let thread = thread::Builder::new().stack_size(HOST_STACK).spawn(load).unwrap();
        thread.join().unwrap();
    }
}

#[test]
fn blocks_above_many_operands_load_in_linear_time() {
    const COUNT: usize = 200_000;
    let blocks = [BLOCK, END].concat().repeat(COUNT);
    let load_time = |code: &[u8]| -> Duration {
        let file = module(code);
        let start = Instant::now();
        Store::new().create_instance(&parse(file), None).unwrap();
        start.elapsed()
    };
    // The same instructions, with the operands beneath every block or none.
    let beneath = load_time(&[&I32_CONST.repeat(COUNT)[..], &blocks, &DROP.repeat(COUNT)].concat());
    let apart = load_time(&[&[I32_CONST, DROP].concat().repeat(COUNT)[..], &blocks].concat());
    // Visiting every operand for every block would take about 50 times as long.
    assert!(beneath < apart * 15, "{beneath:?} against {apart:?}");
}
