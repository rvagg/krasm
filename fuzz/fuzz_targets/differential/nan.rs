//! Give float arithmetic one right answer, so that engines can be compared.
//!
//! An operation that returns NaN may choose between several (spec 4.3.3), and
//! integer code can observe which. Two correct engines may therefore return
//! different results. [`fix`] adds code after each such operation to replace
//! any NaN by the canonical one. In Rust, the result `x` would become:
//!
//! ```text
//! if x == x { x } else { NAN }
//! ```
//!
//! NaN is the only value that isn't equal to itself, so `x == x` is false for
//! NaN alone. WebAssembly has no `is_nan`, and `x == NAN` is false for every
//! `x`. The code needs `x` three times, twice to compare and once to keep.
//! WebAssembly can't duplicate the top of the stack, so a local holds `x`:
//!
//! ```text
//!                   stack afterwards
//! f32.add           x                   the module's own instruction
//! local.tee $x      x
//! f32.const nan     x  NAN
//! local.get $x      x  NAN  x
//! local.get $x      x  NAN  x  x
//! f32.eq            x  NAN  (x == x)
//! select            x, or NAN where x == x is false
//! ```
//!
//! A SIMD operation may return NaN in some lanes and not in others, so there
//! the comparison gives a mask and `v128.bitselect` chooses lane by lane.
//!
//! The module's own instructions are copied byte for byte, so each engine still
//! decodes them itself. The spec suite checks that an engine chooses one of the
//! NaNs it may.

use krasm::ValidatedModule;
use krasm::parser::instruction::{InstructionKind, SimdOp};
use krasm::parser::module::FunctionBody;
use krasm::parser::{self, reader::Reader};
use std::borrow::Cow;
use std::collections::HashMap;

/// The most locals a function may declare, in krasm and in Wasmi.
const MAX_LOCALS: u64 = 50_000;

/// The locals that hold `x` (see the module docs), each a count and a type. A
/// local has one type, so `f32`, `f64` and the SIMD shapes need one each. A
/// function that needs any of them gets all three: working out which would take
/// more code, to save locals that few functions could run out of.
const SCRATCH: [[u8; 2]; 3] = [[1, 0x7d], [1, 0x7c], [1, 0x7b]];

/// `module` and its `bytes` with every computed NaN made canonical. `None` if a
/// function that needs it has no room for more locals.
pub fn fix<'a>(module: &ValidatedModule, bytes: &'a [u8]) -> Option<(ValidatedModule, Cow<'a, [u8]>)> {
    let mut bodies = module.code.code.iter().filter(|body| chooses_nan(body)).peekable();
    if bodies.peek().is_none() {
        return Some((module.clone(), Cow::Borrowed(bytes)));
    }
    if bodies.any(|body| body.locals.len() + SCRATCH.len() as u64 > MAX_LOCALS) {
        return None;
    }

    let fixed = rewrite_code_section(module, bytes);
    let mut decoded = parser::parse(&HashMap::new(), "fuzz", &mut Reader::new(fixed.clone()))
        .unwrap_or_else(|error| panic!("krasm rejects a module with its NaNs fixed: {error}"))
        .into_inner()
        .expect("a freshly parsed module is unshared");
    // A target may have tightened the limits that `bytes` declares.
    for (memory, original) in decoded.memory.memory.iter_mut().zip(&module.memory.memory) {
        memory.limits = original.limits;
    }
    for (table, original) in decoded.table.tables.iter_mut().zip(&module.table.tables) {
        table.limits = original.limits;
    }
    let decoded = ValidatedModule::new(decoded).expect("decoder and module validation agree");
    Some((decoded, Cow::Owned(fixed)))
}

/// Copy the module, whose sections each hold an id, a size and contents
/// (spec 5.5.2), with new contents for the code section.
fn rewrite_code_section(module: &ValidatedModule, bytes: &[u8]) -> Vec<u8> {
    const HEADER: usize = 8;
    const CODE_SECTION: u8 = 10;

    let mut out = bytes[..HEADER].to_vec();
    let mut rest = &bytes[HEADER..];
    while let Some(&id) = rest.first() {
        let mut contents = &rest[1..];
        let size = read_uleb128(&mut contents);
        let length = rest.len() - contents.len() + size;
        if id == CODE_SECTION {
            let mut code = Vec::new();
            write_uleb128(module.code.code.len(), &mut code);
            for (index, body) in module.code.code.iter().enumerate() {
                write_sized(&rewrite_body(module, index, body, bytes), &mut code);
            }
            out.push(CODE_SECTION);
            write_sized(&code, &mut out);
        } else {
            out.extend(&rest[..length]);
        }
        rest = &rest[length..];
    }
    out
}

/// A function body: its local declarations, then its instructions (spec 5.5.13).
fn rewrite_body(module: &ValidatedModule, index: usize, body: &FunctionBody, bytes: &[u8]) -> Vec<u8> {
    let (start, end) = (body.position.start as usize, body.position.end as usize);
    if !chooses_nan(body) {
        return bytes[start..end].to_vec();
    }
    let instructions = body.body.flatten();
    let first = instructions.first().expect("a body ends with `end`").position.offset;
    let mut declarations = &bytes[start..first];
    let count = read_uleb128(&mut declarations);

    let mut out = Vec::new();
    write_uleb128(count + SCRATCH.len(), &mut out);
    out.extend(declarations);
    out.extend(SCRATCH.concat());

    let function = module.imports.function_count() + index;
    let signature = module
        .get_function_type_by_idx(function as u32)
        .expect("the function has a type");
    // Parameters are numbered first, then locals as declared (spec 2.5.3).
    let scratch = signature.parameters.len() + body.locals.len() as usize;
    let mut copied = first;
    for instruction in &instructions {
        if let Some(shape) = nan_shape(&instruction.kind) {
            let next = instruction.position.offset + instruction.position.length;
            out.extend(&bytes[copied..next]);
            shape.replace_nan(scratch, &mut out);
            copied = next;
        }
    }
    out.extend(&bytes[copied..end]);
    out
}

/// The type of a result that may be NaN.
#[derive(Clone, Copy)]
enum Shape {
    F32,
    F64,
    F32x4,
    F64x2,
}

impl Shape {
    /// Code for `if x == x { x } else { NAN }`, lane by lane, where `x` is the
    /// value on top of the stack. The [`SCRATCH`] locals start at index
    /// `scratch`.
    fn replace_nan(self, scratch: usize, out: &mut Vec<u8>) {
        const LOCAL_GET: u8 = 0x20;
        const LOCAL_TEE: u8 = 0x22;
        let nan32 = 0x7fc0_0000_u32.to_le_bytes();
        let nan64 = 0x7ff8_0000_0000_0000_u64.to_le_bytes();

        // The local for `x`, the canonical NaN, and the code that compares `x`
        // with itself and chooses.
        let (local, constant, choose): (_, _, &[u8]) = match self {
            // f32.const, f32.eq, select
            Shape::F32 => (scratch, [&[0x43], &nan32[..]].concat(), &[0x5b, 0x1b]),
            // f64.const, f64.eq, select
            Shape::F64 => (scratch + 1, [&[0x44], &nan64[..]].concat(), &[0x61, 0x1b]),
            // v128.const, f32x4.eq, v128.bitselect
            Shape::F32x4 => (
                scratch + 2,
                [&[0xfd, 0x0c], &nan32.repeat(4)[..]].concat(),
                &[0xfd, 0x41, 0xfd, 0x52],
            ),
            // v128.const, f64x2.eq, v128.bitselect
            Shape::F64x2 => (
                scratch + 2,
                [&[0xfd, 0x0c], &nan64.repeat(2)[..]].concat(),
                &[0xfd, 0x47, 0xfd, 0x52],
            ),
        };
        out.push(LOCAL_TEE);
        write_uleb128(local, out);
        out.extend(constant);
        for _ in 0..2 {
            out.push(LOCAL_GET);
            write_uleb128(local, out);
        }
        out.extend(choose);
    }
}

fn chooses_nan(body: &FunctionBody) -> bool {
    (body.body.flatten().iter()).any(|instruction| nan_shape(&instruction.kind).is_some())
}

/// The shape of the operation's result, if the specification lets it choose
/// which NaN to return.
fn nan_shape(kind: &InstructionKind) -> Option<Shape> {
    use InstructionKind::*;
    use SimdOp::*;
    Some(match kind {
        F32Ceil | F32Floor | F32Trunc | F32Nearest | F32Sqrt | F32Add | F32Sub | F32Mul | F32Div | F32Min | F32Max
        | F32DemoteF64 => Shape::F32,
        F64Ceil | F64Floor | F64Trunc | F64Nearest | F64Sqrt | F64Add | F64Sub | F64Mul | F64Div | F64Min | F64Max
        | F64PromoteF32 => Shape::F64,
        Simd(
            F32x4Ceil | F32x4Floor | F32x4Trunc | F32x4Nearest | F32x4Sqrt | F32x4Add | F32x4Sub | F32x4Mul | F32x4Div
            | F32x4Min | F32x4Max | F32x4DemoteF64x2Zero,
        ) => Shape::F32x4,
        Simd(
            F64x2Ceil | F64x2Floor | F64x2Trunc | F64x2Nearest | F64x2Sqrt | F64x2Add | F64x2Sub | F64x2Mul | F64x2Div
            | F64x2Min | F64x2Max | F64x2PromoteLowF32x4,
        ) => Shape::F64x2,
        _ => return None,
    })
}

/// Read an unsigned LEB128 integer (spec 5.2.2) that krasm has already
/// accepted, and step past it.
fn read_uleb128(bytes: &mut &[u8]) -> usize {
    let length = 1 + bytes.iter().take_while(|&&byte| byte & 0x80 != 0).count();
    let (integer, rest) = bytes.split_at(length);
    *bytes = rest;
    (integer.iter().rev()).fold(0, |value, byte| value << 7 | usize::from(byte & 0x7f))
}

fn write_uleb128(mut value: usize, out: &mut Vec<u8>) {
    while value >= 0x80 {
        out.push(value as u8 | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

fn write_sized(contents: &[u8], out: &mut Vec<u8>) {
    write_uleb128(contents.len(), out);
    out.extend(contents);
}
