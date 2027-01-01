//! Give float arithmetic one right answer, so that engines can be compared.
//!
//! An operation that returns NaN may choose between several (spec 4.3.3), and
//! integer code can observe which. Two correct engines may therefore return
//! different results. [`code_section`] adds code after each such operation to
//! replace any NaN by the canonical one. In Rust, the result `x` would become:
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

use super::rewrite::{read_uleb128, write_sized, write_uleb128};
use krasm::Module;
use krasm::parser::instruction::{InstructionKind, SimdOp};
use krasm::parser::module::FunctionBody;

/// The most locals a function may declare, in krasm and in Wasmi.
const MAX_LOCALS: u64 = 50_000;

/// The most bytes that krasm lets a function body take.
const MAX_BODY: usize = 7_654_321;

/// More bytes than one replacement adds, which is at most 34, or than declaring
/// [`SCRATCH`] does.
const MAX_ADDED: usize = 40;

/// The locals that hold `x` (see the module docs), each a count and a type. A
/// local has one type, so `f32`, `f64` and the SIMD shapes need one each. A
/// function that needs any of them gets all three: working out which would take
/// more code, to save locals that few functions could run out of.
const SCRATCH: [[u8; 2]; 3] = [[1, 0x7d], [1, 0x7c], [1, 0x7b]];

/// Whether every function that [`code_section`] rewrites stays within
/// [`MAX_LOCALS`] and [`MAX_BODY`].
pub fn has_room(module: &Module) -> bool {
    let mut bodies = module.code.code.iter().filter(|body| chooses_nan(body));
    bodies.all(|body| {
        let replacements = body
            .instructions
            .iter()
            .filter(|i| nan_shape(&i.kind).is_some())
            .count();
        let size = (body.position.end - body.position.start) as usize;
        body.locals.len() + SCRATCH.len() as u64 <= MAX_LOCALS && size + (replacements + 1) * MAX_ADDED <= MAX_BODY
    })
}

/// The contents of the code section (spec 5.5.13) with every computed NaN made
/// canonical. `None` if no function computes one.
pub fn code_section(module: &Module, bytes: &[u8]) -> Option<Vec<u8>> {
    let bodies = &module.code.code;
    if !bodies.iter().any(chooses_nan) {
        return None;
    }
    let mut code = Vec::new();
    write_uleb128(bodies.len(), &mut code);
    for (index, body) in bodies.iter().enumerate() {
        write_sized(&rewrite_body(module, index, body, bytes), &mut code);
    }
    Some(code)
}

/// A function body: its local declarations, then its instructions (spec 5.5.13).
fn rewrite_body(module: &Module, index: usize, body: &FunctionBody, bytes: &[u8]) -> Vec<u8> {
    let (start, end) = (body.position.start as usize, body.position.end as usize);
    if !chooses_nan(body) {
        return bytes[start..end].to_vec();
    }
    let first = body
        .instructions
        .first()
        .expect("a body ends with `end`")
        .position
        .offset;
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
    for instruction in &body.instructions {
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
    body.instructions
        .iter()
        .any(|instruction| nan_shape(&instruction.kind).is_some())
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
