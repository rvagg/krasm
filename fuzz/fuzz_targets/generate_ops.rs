#![no_main]

//! Give each instruction awkward operands, and compare what every engine does.
//!
//! An instruction goes wrong at its edges: the least integer divided by -1, a
//! shift by more bits than there are, a copy that overlaps itself.
//! `generate_module` gets the types right, but rarely brings two such values to
//! an instruction that minds. Here the input picks an instruction, then
//! operands from a list of edge cases, and each pick becomes a function:
//!
//! ```text
//! (func (export "7")
//!   (global.set $i32
//!     (i32.div_s
//!       (global.get $i32)     ;; what an earlier function left
//!       (i32.const -1))))     ;; or an edge case
//! ```
//!
//! State is compared after every call, so a result needs only to reach a
//! global. A function holds nothing but its instruction, so the generator has
//! no stack to keep track of, and a trap costs only one function.
//!
//! [`groups`] is written from the specification. Reading krasm's own tables
//! would hide a mistake in them.

mod differential;

use Type::*;
use arbitrary::{Result, Unstructured};
use differential::rewrite::{write_sized, write_uleb128};
use krasm::parser::{self, reader::Reader};
use libfuzzer_sys::fuzz_target;
use std::collections::HashMap;
use std::ops::RangeInclusive;
use std::sync::LazyLock;

/// The most instructions to try in one module.
const MAX_FUNCTIONS: usize = 100;

/// What an instruction takes or gives. The module has a mutable global for each
/// type, in this order, to hold the latest result.
#[derive(Clone, Copy)]
enum Type {
    I32,
    I64,
    F32,
    F64,
    V128,
    FuncRef,
    /// An `i32` that is an address, an index or a length.
    Index,
}

/// What follows an opcode.
enum Immediate {
    /// Any of these bytes.
    OneOf(&'static [&'static [u8]]),
    /// The alignment and offset of a memory access.
    Memarg,
    /// A lane, of this many.
    Lane(u8),
    MemargAndLane(u8),
    /// The 16 lanes that `i8x16.shuffle` picks.
    Shuffle,
}

/// Instructions that take the same operands.
struct Group {
    prefix: &'static [u8],
    opcodes: Vec<u8>,
    immediate: Immediate,
    operands: &'static [Type],
    result: Option<Type>,
}

impl Group {
    fn new(prefix: &'static [u8], opcodes: &[RangeInclusive<u8>], operands: &'static [Type]) -> Self {
        Group {
            prefix,
            opcodes: opcodes.iter().cloned().flatten().collect(),
            immediate: Immediate::OneOf(&[&[]]),
            operands,
            result: None,
        }
    }

    fn with(self, immediate: Immediate) -> Self {
        Group { immediate, ..self }
    }

    fn gives(self, result: Type) -> Self {
        let result = Some(result);
        Group { result, ..self }
    }

    /// A function body (spec 5.5.13) that runs one of these instructions.
    fn function(&self, u: &mut Unstructured) -> Result<Vec<u8>> {
        const NO_LOCALS: u8 = 0;
        let mut body = vec![NO_LOCALS];
        for operand in self.operands {
            operand.push(u, &mut body)?;
        }
        body.extend(self.prefix);
        match self.prefix {
            [] => body.push(*u.choose(&self.opcodes)?),
            // An opcode after a prefix is a LEB128 integer.
            _ => write_uleb128((*u.choose(&self.opcodes)?).into(), &mut body),
        }
        self.immediate.write(u, &mut body)?;
        if let Some(result) = self.result {
            body.extend([GLOBAL_SET, result as u8]);
        }
        body.push(END);
        Ok(body)
    }
}

static GROUPS: LazyLock<Vec<Group>> = LazyLock::new(groups);

/// Every instruction that computes a value or uses a memory or a table, by the
/// types it takes and gives (spec 5.4). The input picks a group before it picks
/// an opcode, so a small group's instructions come up more often.
// The lint takes an array of one range for a mistake. Here it's a group whose
// opcodes have no gaps.
#[allow(clippy::single_range_in_vec_init)]
fn groups() -> Vec<Group> {
    use Immediate::*;
    let one = |opcodes: &[_], operands| Group::new(&[], opcodes, operands);
    let bulk = |opcodes: &[_], operands| Group::new(&[0xfc], opcodes, operands);
    let simd = |opcodes: &[_], operands| Group::new(&[0xfd], opcodes, operands);
    vec![
        // Integers. Comparisons have a row of their own, apart from eqz.
        one(&[0x45..=0x45, 0x67..=0x69, 0xc0..=0xc1], &[I32]).gives(I32),
        one(&[0x46..=0x4f], &[I32, I32]).gives(I32),
        one(&[0x6a..=0x78], &[I32, I32]).gives(I32),
        one(&[0x50..=0x50, 0xa7..=0xa7], &[I64]).gives(I32),
        one(&[0x79..=0x7b, 0xc2..=0xc4], &[I64]).gives(I64),
        one(&[0x51..=0x5a], &[I64, I64]).gives(I32),
        one(&[0x7c..=0x8a], &[I64, I64]).gives(I64),
        // Floats
        one(&[0x5b..=0x60], &[F32, F32]).gives(I32),
        one(&[0x8b..=0x91], &[F32]).gives(F32),
        one(&[0x92..=0x98], &[F32, F32]).gives(F32),
        one(&[0x61..=0x66], &[F64, F64]).gives(I32),
        one(&[0x99..=0x9f], &[F64]).gives(F64),
        one(&[0xa0..=0xa6], &[F64, F64]).gives(F64),
        // Conversions, the saturating ones last
        one(&[0xa8..=0xa9, 0xbc..=0xbc], &[F32]).gives(I32),
        one(&[0xaa..=0xab], &[F64]).gives(I32),
        one(&[0xac..=0xad], &[I32]).gives(I64),
        one(&[0xae..=0xaf], &[F32]).gives(I64),
        one(&[0xb0..=0xb1, 0xbd..=0xbd], &[F64]).gives(I64),
        one(&[0xb2..=0xb3, 0xbe..=0xbe], &[I32]).gives(F32),
        one(&[0xb4..=0xb5], &[I64]).gives(F32),
        one(&[0xb6..=0xb6], &[F64]).gives(F32),
        one(&[0xb7..=0xb8], &[I32]).gives(F64),
        one(&[0xb9..=0xba, 0xbf..=0xbf], &[I64]).gives(F64),
        one(&[0xbb..=0xbb], &[F32]).gives(F64),
        bulk(&[0..=1], &[F32]).gives(I32),
        bulk(&[2..=3], &[F64]).gives(I32),
        bulk(&[4..=5], &[F32]).gives(I64),
        bulk(&[6..=7], &[F64]).gives(I64),
        // select, whose second form names its type, and a loop with a parameter
        one(&[0x1b..=0x1b], &[I64, I64, I32]).gives(I64),
        one(&[0x1b..=0x1b], &[V128, V128, I32]).gives(V128),
        one(&[0x1c..=0x1c], &[FuncRef, FuncRef, I32])
            .with(OneOf(&[&[1, FUNCREF]]))
            .gives(FuncRef),
        one(&[0x03..=0x03], &[I32]).with(OneOf(&[COUNT_UP])).gives(I32),
        // Loads, stores, memory.size and memory.grow
        one(&[0x28..=0x28, 0x2c..=0x2f], &[Index]).with(Memarg).gives(I32),
        one(&[0x29..=0x29, 0x30..=0x35], &[Index]).with(Memarg).gives(I64),
        one(&[0x2a..=0x2a], &[Index]).with(Memarg).gives(F32),
        one(&[0x2b..=0x2b], &[Index]).with(Memarg).gives(F64),
        one(&[0x36..=0x36, 0x3a..=0x3b], &[Index, I32]).with(Memarg),
        one(&[0x37..=0x37, 0x3c..=0x3e], &[Index, I64]).with(Memarg),
        one(&[0x38..=0x38], &[Index, F32]).with(Memarg),
        one(&[0x39..=0x39], &[Index, F64]).with(Memarg),
        one(&[0x3f..=0x3f], &[]).with(OneOf(&[&[0]])).gives(I32),
        one(&[0x40..=0x40], &[Index]).with(OneOf(&[&[0]])).gives(I32),
        // memory.init, data.drop, memory.copy, memory.fill
        bulk(&[8..=8], &[Index, Index, Index]).with(OneOf(&[&[0, 0], &[1, 0]])),
        bulk(&[9..=9], &[]).with(EITHER),
        bulk(&[10..=10], &[Index, Index, Index]).with(OneOf(&[&[0, 0]])),
        bulk(&[11..=11], &[Index, I32, Index]).with(OneOf(&[&[0]])),
        // table.init, elem.drop, table.copy, table.grow, table.size, table.fill
        bulk(&[12..=12], &[Index, Index, Index]).with(EITHER_PAIR),
        bulk(&[13..=13], &[]).with(EITHER),
        bulk(&[14..=14], &[Index, Index, Index]).with(EITHER_PAIR),
        bulk(&[15..=15], &[FuncRef, Index]).with(EITHER).gives(I32),
        bulk(&[16..=16], &[]).with(EITHER).gives(I32),
        bulk(&[17..=17], &[Index, FuncRef, Index]).with(EITHER),
        // table.get, table.set, call_indirect, ref.is_null, ref.func
        one(&[0x25..=0x25], &[Index]).with(EITHER).gives(FuncRef),
        one(&[0x26..=0x26], &[Index, FuncRef]).with(EITHER),
        one(&[0x11..=0x11], &[Index]).with(OneOf(&[&[0, 0], &[0, 1]])),
        one(&[0xd1..=0xd1], &[FuncRef]).gives(I32),
        one(&[0xd2..=0xd2], &[]).with(EITHER).gives(FuncRef),
        // Vector loads and stores, the second lot by lane
        simd(&[0..=10, 92..=93], &[Index]).with(Memarg).gives(V128),
        simd(&[11..=11], &[Index, V128]).with(Memarg),
        simd(&[84..=84], &[Index, V128]).with(MemargAndLane(16)).gives(V128),
        simd(&[85..=85], &[Index, V128]).with(MemargAndLane(8)).gives(V128),
        simd(&[86..=86], &[Index, V128]).with(MemargAndLane(4)).gives(V128),
        simd(&[87..=87], &[Index, V128]).with(MemargAndLane(2)).gives(V128),
        simd(&[88..=88], &[Index, V128]).with(MemargAndLane(16)),
        simd(&[89..=89], &[Index, V128]).with(MemargAndLane(8)),
        simd(&[90..=90], &[Index, V128]).with(MemargAndLane(4)),
        simd(&[91..=91], &[Index, V128]).with(MemargAndLane(2)),
        // shuffle, splat, extract_lane, replace_lane
        simd(&[13..=13], &[V128, V128]).with(Shuffle).gives(V128),
        simd(&[15..=17], &[I32]).gives(V128),
        simd(&[18..=18], &[I64]).gives(V128),
        simd(&[19..=19], &[F32]).gives(V128),
        simd(&[20..=20], &[F64]).gives(V128),
        simd(&[21..=22], &[V128]).with(Lane(16)).gives(I32),
        simd(&[23..=23], &[V128, I32]).with(Lane(16)).gives(V128),
        simd(&[24..=25], &[V128]).with(Lane(8)).gives(I32),
        simd(&[26..=26], &[V128, I32]).with(Lane(8)).gives(V128),
        simd(&[27..=27], &[V128]).with(Lane(4)).gives(I32),
        simd(&[28..=28], &[V128, I32]).with(Lane(4)).gives(V128),
        simd(&[29..=29], &[V128]).with(Lane(2)).gives(I64),
        simd(&[30..=30], &[V128, I64]).with(Lane(2)).gives(V128),
        simd(&[31..=31], &[V128]).with(Lane(4)).gives(F32),
        simd(&[32..=32], &[V128, F32]).with(Lane(4)).gives(V128),
        simd(&[33..=33], &[V128]).with(Lane(2)).gives(F64),
        simd(&[34..=34], &[V128, F64]).with(Lane(2)).gives(V128),
        // Two vectors: comparisons, bitwise and swizzle, i8x16, i16x8, i32x4,
        // i64x2, floats
        simd(&[35..=76, 214..=219], &[V128, V128]).gives(V128),
        simd(&[14..=14, 78..=81], &[V128, V128]).gives(V128),
        simd(&[101..=102, 110..=115, 118..=121, 123..=123], &[V128, V128]).gives(V128),
        simd(&[130..=130, 133..=134, 142..=147, 149..=153, 155..=159], &[V128, V128]).gives(V128),
        simd(&[174..=174, 177..=177, 181..=186, 188..=191], &[V128, V128]).gives(V128),
        simd(&[206..=206, 209..=209, 213..=213, 220..=223], &[V128, V128]).gives(V128),
        simd(&[228..=235, 240..=247], &[V128, V128]).gives(V128),
        // One vector: not and i8x16, i16x8, i32x4, i64x2, floats, conversions
        simd(&[77..=77, 96..=98], &[V128]).gives(V128),
        simd(&[124..=125, 128..=129, 135..=138], &[V128]).gives(V128),
        simd(&[126..=127, 160..=161, 167..=170], &[V128]).gives(V128),
        simd(&[192..=193, 199..=202], &[V128]).gives(V128),
        simd(&[103..=106, 224..=225, 227..=227], &[V128]).gives(V128),
        simd(&[116..=117, 122..=122, 148..=148, 236..=237, 239..=239], &[V128]).gives(V128),
        simd(&[94..=95, 248..=255], &[V128]).gives(V128),
        // bitselect, then any_true, all_true and bitmask, then shifts
        simd(&[82..=82], &[V128, V128, V128]).gives(V128),
        simd(&[83..=83, 99..=100, 131..=132, 163..=164, 195..=196], &[V128]).gives(I32),
        simd(&[107..=109, 139..=141, 171..=173, 203..=205], &[V128, I32]).gives(V128),
    ]
}

/// One of the two tables, functions, data segments or element segments.
const EITHER: Immediate = Immediate::OneOf(&[&[0], &[1]]);

/// An element segment and a table, or two tables.
const EITHER_PAIR: Immediate = Immediate::OneOf(&[&[0, 0], &[0, 1], &[1, 0], &[1, 1]]);

/// The rest of a loop that adds 1 to its parameter until a multiple of 8.
#[rustfmt::skip]
const COUNT_UP: &[u8] = &[
    COUNT_UP_TYPE,
    I32_CONST, 1, 0x6a,             // i32.add
    GLOBAL_SET, I32 as u8,
    GLOBAL_GET, I32 as u8,          // the next iteration's parameter
    GLOBAL_GET, I32 as u8,
    I32_CONST, 7, 0x71, 0x0d, 0,    // i32.and, br_if 0
    END,
];

const END: u8 = 0x0b;
const GLOBAL_GET: u8 = 0x23;
const GLOBAL_SET: u8 = 0x24;
const I32_CONST: u8 = 0x41;
const I64_CONST: u8 = 0x42;
const F32_CONST: u8 = 0x43;
const F64_CONST: u8 = 0x44;
const V128_CONST: [u8; 2] = [0xfd, 0x0c];
const REF_NULL: u8 = 0xd0;
const REF_FUNC: u8 = 0xd2;
const FUNCREF: u8 = 0x70;

impl Immediate {
    fn write(&self, u: &mut Unstructured, out: &mut Vec<u8>) -> Result<()> {
        if let Immediate::Memarg | Immediate::MemargAndLane(_) = self {
            // Every access may claim to be aligned to a single byte, 2^0.
            out.push(0);
            write_uleb128(index(u)? as usize, out);
        }
        match self {
            Immediate::OneOf(choices) => out.extend(*u.choose(choices)?),
            Immediate::Memarg => {}
            Immediate::Lane(lanes) | Immediate::MemargAndLane(lanes) => out.push(u.int_in_range(0..=lanes - 1)?),
            Immediate::Shuffle => {
                for _ in 0..16 {
                    out.push(u.int_in_range(0..=31)?);
                }
            }
        }
        Ok(())
    }
}

/// An address, an index or a length. Most are small, so that they are in bounds
/// and ranges often overlap. The rest are at the end of a table, before or after
/// it grows, at the end of the first page of memory, or far beyond both.
fn index(u: &mut Unstructured) -> Result<u32> {
    if u.ratio(1, 8)? {
        return Ok(*u.choose(&[10, 11, 12, 65_535, 65_536, u32::MAX])?);
    }
    u.int_in_range(0..=9)
}

const I8_EDGES: [i8; 5] = [0, 1, -1, i8::MIN, i8::MAX];
const I16_EDGES: [i16; 5] = [0, 1, -1, i16::MIN, i16::MAX];

/// The last is halfway between two `f32`s.
#[rustfmt::skip]
const I32_EDGES: [i32; 12] = [0, 1, -1, 2, 31, 32, 33, 0x80, 0x8000, i32::MIN, i32::MAX, 0x0100_0001];

/// The last is just over halfway between two `f32`s. As an `f64` it would be
/// exactly halfway, so a conversion to `f32` by way of `f64` rounds it wrongly.
#[rustfmt::skip]
const I64_EDGES: [i64; 12] = [
    0, 1, -1, 2, 63, 64, 65, 0x8000_0000, 1 << 32, i64::MIN, i64::MAX, 0x4000_0040_0000_0001,
];

/// Zeros, infinities, limits of the integers, and NaNs: canonical, negative and
/// signalling.
#[rustfmt::skip]
const F32_EDGES: [f32; 12] = [
    0.0, -0.0, 1.5, -1.5, 2_147_483_648.0, 9_223_372_036_854_775_808.0, f32::INFINITY, f32::NEG_INFINITY,
    f32::MIN_POSITIVE, f32::from_bits(0x7fc0_0000), f32::from_bits(0xffc0_0000), f32::from_bits(0x7fa0_0001),
];
#[rustfmt::skip]
const F64_EDGES: [f64; 12] = [
    0.0, -0.0, 1.5, -1.5, 2_147_483_648.0, 9_223_372_036_854_775_808.0, f64::INFINITY, f64::NEG_INFINITY,
    f64::MIN_POSITIVE, f64::from_bits(0x7ff8 << 48), f64::from_bits(0xfff8 << 48), f64::from_bits(0x7ff4 << 48 | 1),
];

impl Type {
    /// Code that leaves a value of this type on the stack.
    fn push(self, u: &mut Unstructured, out: &mut Vec<u8>) -> Result<()> {
        if !matches!(self, Index) && u.ratio(1, 4)? {
            out.extend([GLOBAL_GET, self as u8]);
            return Ok(());
        }
        match self {
            I32 => {
                out.push(I32_CONST);
                write_sleb128((*u.choose(&I32_EDGES)?).into(), out);
            }
            Index => {
                out.push(I32_CONST);
                write_sleb128((index(u)? as i32).into(), out);
            }
            I64 => {
                out.push(I64_CONST);
                write_sleb128(*u.choose(&I64_EDGES)?, out);
            }
            F32 => {
                out.push(F32_CONST);
                out.extend(u.choose(&F32_EDGES)?.to_le_bytes());
            }
            F64 => {
                out.push(F64_CONST);
                out.extend(u.choose(&F64_EDGES)?.to_le_bytes());
            }
            V128 => {
                out.extend(V128_CONST);
                out.extend(vector(u)?);
            }
            FuncRef => out.extend(*u.choose(&[&[REF_NULL, FUNCREF], &[REF_FUNC, 0], &[REF_FUNC, 1]])?),
        }
        Ok(())
    }
}

/// Lanes of one shape. Half of the time they're all alike, so that two vectors
/// often have the same pair of edge cases in some lane.
fn vector(u: &mut Unstructured) -> Result<Vec<u8>> {
    let lane = *u.choose::<fn(&mut Unstructured) -> Result<Vec<u8>>>(&[
        |u| Ok(u.choose(&I8_EDGES)?.to_le_bytes().to_vec()),
        |u| Ok(u.choose(&I16_EDGES)?.to_le_bytes().to_vec()),
        |u| Ok(u.choose(&I32_EDGES)?.to_le_bytes().to_vec()),
        |u| Ok(u.choose(&I64_EDGES)?.to_le_bytes().to_vec()),
        |u| Ok(u.choose(&F32_EDGES)?.to_le_bytes().to_vec()),
        |u| Ok(u.choose(&F64_EDGES)?.to_le_bytes().to_vec()),
    ])?;
    let first = lane(u)?;
    let alike = u.arbitrary()?;
    let mut bytes = first.clone();
    while bytes.len() < 16 {
        bytes.extend(if alike { first.clone() } else { lane(u)? });
    }
    Ok(bytes)
}

/// Append a signed LEB128 integer (spec 5.2.2).
fn write_sleb128(mut value: i64, out: &mut Vec<u8>) {
    // The last byte holds seven bits, and the top one is the sign.
    while !(-0x40..0x40).contains(&value) {
        out.push(value as u8 | 0x80);
        value >>= 7;
    }
    out.push(value as u8 & 0x7f);
}

/// The type of [`COUNT_UP`], an `i32` to an `i32`.
const COUNT_UP_TYPE: u8 = 1;

/// A module (spec 5.5) that exports each of the function `bodies`.
///
/// Functions 0 and 1 are for references to name. Each leaves its own mark in a
/// global, as comparing tables shows only which elements are null.
fn module(bodies: Vec<Vec<u8>>) -> Vec<u8> {
    let marks = [1, 2].map(|mark| vec![0, I32_CONST, mark, GLOBAL_SET, I32 as u8, END]);
    let bodies: Vec<Vec<u8>> = marks.into_iter().chain(bodies).map(|body| sized(&body)).collect();
    let export = |function: usize| {
        let mut export = sized(function.to_string().as_bytes());
        export.push(0);
        write_uleb128(function, &mut export);
        export
    };
    // Mutable, and zero or null.
    let global = |typ: u8, zero: &[&[u8]]| [&[typ, 1], &zero.concat()[..], &[END]].concat();
    let element = |function: Option<u8>| match function {
        Some(function) => [REF_FUNC, function, END],
        None => [REF_NULL, FUNCREF, END],
    };
    // A passive segment of six elements.
    let elements = |functions: [Option<u8>; 6]| [&[5, FUNCREF, 6], &functions.map(element).concat()[..]].concat();
    let data = |bytes: &[u8]| [&[1], &sized(bytes)[..]].concat();

    let mut out = b"\0asm\x01\0\0\0".to_vec();
    let mut section = |id: u8, items: &[Vec<u8>]| {
        let mut contents = Vec::new();
        write_uleb128(items.len(), &mut contents);
        contents.extend(items.concat());
        out.push(id);
        write_sized(&contents, &mut out);
    };
    // Types: nothing to nothing, for every function, then `COUNT_UP_TYPE`.
    section(1, &[vec![0x60, 0, 0], vec![0x60, 1, 0x7f, 1, 0x7f]]);
    section(3, &vec![vec![0]; bodies.len()]);
    // Two tables of 10 elements that may grow to 12, and a page of memory that
    // may grow to two.
    section(4, &vec![vec![FUNCREF, 1, 10, 12]; 2]);
    section(5, &[vec![1, 1, 2]]);
    // Globals, in the order of `Type`.
    section(
        6,
        &[
            global(0x7f, &[&[I32_CONST, 0]]),
            global(0x7e, &[&[I64_CONST, 0]]),
            global(0x7d, &[&[F32_CONST], &[0; 4]]),
            global(0x7c, &[&[F64_CONST], &[0; 8]]),
            global(0x7b, &[&V128_CONST, &[0; 16]]),
            global(FUNCREF, &[&[REF_NULL, FUNCREF]]),
        ],
    );
    section(7, &(0..bodies.len()).map(export).collect::<Vec<_>>());
    section(
        9,
        &[
            elements([Some(0), None, Some(0), Some(0), None, None]),
            elements([None, Some(1), None, None, Some(1), Some(1)]),
        ],
    );
    // The number of data segments, and nothing else.
    section(12, &[vec![], vec![]]);
    section(10, &bodies);
    section(11, &[data(b"\x01\x80\x7f\xff\x02\xfe\x40\xc0"), data(b"wasm")]);
    out
}

/// `contents` after their size in bytes.
fn sized(contents: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    write_sized(contents, &mut out);
    out
}

fuzz_target!(|data: &[u8]| {
    let mut u = Unstructured::new(data);
    let mut bodies = Vec::new();
    while !u.is_empty() && bodies.len() < MAX_FUNCTIONS {
        let Ok(body) = u.choose(&GROUPS).and_then(|group| group.function(&mut u)) else {
            break;
        };
        bodies.push(body);
    }
    let bytes = module(bodies);
    let module = parser::parse(&HashMap::new(), "fuzz", &mut Reader::new(bytes.clone()))
        .unwrap_or_else(|error| panic!("krasm rejects a valid module: {error}"));
    differential::compare_engines(&module, &bytes, |_| vec![]);
});
