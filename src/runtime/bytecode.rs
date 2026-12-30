//! Flat bytecode representation for the WebAssembly interpreter.
//!
//! A linear sequence of `Op` values with pre-resolved branch targets. Each
//! function compiles to a `CompiledFunction` whose ops, each paired with its
//! handler, the flat executor (`flat_executor/`) walks with a program counter.
//! Branch targets are absolute indices into the function's ops.
//!
//! Operands live in 64-bit words: a `v128` takes two, every other value one.
//! Stack depths, branch arities and local indices all count words, and ops
//! whose operand width depends on its type come in a `V128` variant.
//!
//! The instruction budget is charged per run: the ops from where control
//! lands (a function's first op, a branch target, or the op after a `br_if`
//! that falls through) to the next op that [exits](Op::exits), inclusive.
//! Calls do not end a run. Each run's cost is the sum of its ops'
//! [weights](Op::weight), carried by the op or function that enters it.

use crate::parser::instruction::MemArg;
use crate::parser::module::ValueType;
use std::fmt;

/// Words a value occupies: a `v128` takes two, everything else one.
pub fn value_words(value_type: ValueType) -> u32 {
    if value_type == ValueType::V128 { 2 } else { 1 }
}

/// Where a branch lands, the stack cleanup on the way, and the run cost
/// charged on arrival.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(feature = "instruction-profile", derive(serde::Serialize))]
pub struct BrTarget {
    /// Absolute index in the bytecode array.
    pub pc: u32,
    /// Words to keep across the branch.
    pub arity: u16,
    /// Word depth, above the frame's operand base, to restore to below the
    /// kept words.
    pub stack_depth: u32,
    /// Instruction budget charged on landing at `pc`.
    #[cfg_attr(feature = "instruction-profile", serde(skip))]
    pub cost: u32,
}

/// A single operation in the flat bytecode.
///
/// Each variant carries its immediates inline. Branch targets are absolute
/// indices into the `Vec<Op>`, resolved at compile time.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "instruction-profile", derive(serde::Serialize))]
#[cfg_attr(feature = "instruction-profile", serde(tag = "opcode", content = "immediates"))]
// An explicit tag: dispatch reads it directly instead of decoding a niche.
#[repr(u16)]
pub enum Op {
    // -- Constants --
    I32Const(i32),
    I64Const(i64),
    F32Const(#[cfg_attr(feature = "instruction-profile", serde(serialize_with = "super::profile::f32_bits"))] f32),
    F64Const(#[cfg_attr(feature = "instruction-profile", serde(serialize_with = "super::profile::f64_bits"))] f64),

    // -- SIMD --
    V128Const([u8; 16]),
    V128Not,
    V128And,
    V128AndNot,
    V128Or,
    V128Xor,
    V128Bitselect,
    V128AnyTrue,
    // Integer abs and neg wrap on each signed lane's minimum value.
    I8x16Abs,
    I8x16Neg,
    I8x16Popcnt,
    I16x8Abs,
    I16x8Neg,
    I32x4Abs,
    I32x4Neg,
    I64x2Abs,
    I64x2Neg,
    // Lane reductions replace one v128 with one i32.
    I8x16AllTrue,
    I8x16Bitmask,
    I16x8AllTrue,
    I16x8Bitmask,
    I32x4AllTrue,
    I32x4Bitmask,
    I64x2AllTrue,
    I64x2Bitmask,
    // Scalar splats consume operand-stack values; V128Load*Splat below reads memory.
    I8x16Splat,
    I16x8Splat,
    I32x4Splat,
    I64x2Splat,
    F32x4Splat,
    F64x2Splat,
    // Shuffle indices are fixed validated immediates; swizzle indices are runtime values.
    I8x16Shuffle([u8; 16]),
    I8x16Swizzle,
    // SIMD comparisons produce all-ones or all-zeros masks at their lane width.
    I8x16Eq,
    I8x16Ne,
    I8x16LtS,
    I8x16LtU,
    I8x16GtS,
    I8x16GtU,
    I8x16LeS,
    I8x16LeU,
    I8x16GeS,
    I8x16GeU,
    I16x8Eq,
    I16x8Ne,
    I16x8LtS,
    I16x8LtU,
    I16x8GtS,
    I16x8GtU,
    I16x8LeS,
    I16x8LeU,
    I16x8GeS,
    I16x8GeU,
    I32x4Eq,
    I32x4Ne,
    I32x4LtS,
    I32x4LtU,
    I32x4GtS,
    I32x4GtU,
    I32x4LeS,
    I32x4LeU,
    I32x4GeS,
    I32x4GeU,
    F32x4Eq,
    F32x4Ne,
    F32x4Lt,
    F32x4Gt,
    F32x4Le,
    F32x4Ge,
    I64x2Eq,
    I64x2Ne,
    I64x2LtS,
    I64x2GtS,
    I64x2LeS,
    I64x2GeS,
    F64x2Eq,
    F64x2Ne,
    F64x2Lt,
    F64x2Gt,
    F64x2Le,
    F64x2Ge,
    // Shifts consume one shared scalar count that wraps at the lane width, unlike lane immediates below.
    I8x16Shl,
    I8x16ShrS,
    I8x16ShrU,
    I16x8Shl,
    I16x8ShrS,
    I16x8ShrU,
    I32x4Shl,
    I32x4ShrS,
    I32x4ShrU,
    I64x2Shl,
    I64x2ShrS,
    I64x2ShrU,
    // Arithmetic wraps independently within each lane, without cross-lane carry or borrow.
    I8x16Add,
    I8x16Sub,
    // Saturating arithmetic clamps each lane at its signed or unsigned bounds.
    I8x16AddSatS,
    I8x16AddSatU,
    I8x16SubSatS,
    I8x16SubSatU,
    // Min and max select each lane using the specified signed or unsigned ordering.
    I8x16MinS,
    I8x16MinU,
    I8x16MaxS,
    I8x16MaxU,
    // Unsigned averages round odd sums upward without lane-width overflow.
    I8x16AvgrU,
    I16x8Add,
    I16x8Sub,
    I16x8AddSatS,
    I16x8AddSatU,
    I16x8SubSatS,
    I16x8SubSatU,
    I16x8MinS,
    I16x8MinU,
    I16x8MaxS,
    I16x8MaxU,
    I16x8AvgrU,
    I16x8Mul,
    I32x4Add,
    I32x4Sub,
    I32x4MinS,
    I32x4MinU,
    I32x4MaxS,
    I32x4MaxU,
    I32x4Mul,
    I64x2Add,
    I64x2Sub,
    I64x2Mul,
    // Abs and neg manipulate only sign bits, preserving NaN payloads; sqrt and arithmetic follow floating NaN semantics.
    F32x4Abs,
    F32x4Neg,
    F32x4Sqrt,
    // Rounding produces integral floating lanes; nearest breaks ties to even.
    F32x4Ceil,
    F32x4Floor,
    F32x4Trunc,
    F32x4Nearest,
    F32x4Add,
    F32x4Sub,
    F32x4Mul,
    F32x4Div,
    // Min/max canonicalize NaNs and signed zero; pseudo-min/max select an operand instead.
    F32x4Min,
    F32x4Max,
    F32x4PMin,
    F32x4PMax,
    F64x2Abs,
    F64x2Neg,
    F64x2Sqrt,
    F64x2Ceil,
    F64x2Floor,
    F64x2Trunc,
    F64x2Nearest,
    F64x2Add,
    F64x2Sub,
    F64x2Mul,
    F64x2Div,
    F64x2Min,
    F64x2Max,
    F64x2PMin,
    F64x2PMax,
    // Low forms consume only low source lanes; zero forms clear all remaining destination lanes.
    I32x4TruncSatF32x4S,
    I32x4TruncSatF32x4U,
    F32x4ConvertI32x4S,
    F32x4ConvertI32x4U,
    I32x4TruncSatF64x2SZero,
    I32x4TruncSatF64x2UZero,
    F64x2ConvertLowI32x4S,
    F64x2ConvertLowI32x4U,
    F32x4DemoteF64x2Zero,
    F64x2PromoteLowF32x4,
    // Narrowing packs a and b into the low and high halves, selecting saturation bounds.
    I8x16NarrowI16x8S,
    I8x16NarrowI16x8U,
    I16x8NarrowI32x4S,
    I16x8NarrowI32x4U,
    // Extension selects the source low or high half, then sign- or zero-extends each lane.
    I16x8ExtendLowI8x16S,
    I16x8ExtendHighI8x16S,
    I16x8ExtendLowI8x16U,
    I16x8ExtendHighI8x16U,
    I32x4ExtendLowI16x8S,
    I32x4ExtendHighI16x8S,
    I32x4ExtendLowI16x8U,
    I32x4ExtendHighI16x8U,
    I64x2ExtendLowI32x4S,
    I64x2ExtendHighI32x4S,
    I64x2ExtendLowI32x4U,
    I64x2ExtendHighI32x4U,
    // Extended multiplication selects corresponding low or high lanes whose double-width products do not overflow at destination width.
    I16x8ExtMulLowI8x16S,
    I16x8ExtMulHighI8x16S,
    I16x8ExtMulLowI8x16U,
    I16x8ExtMulHighI8x16U,
    I32x4ExtMulLowI16x8S,
    I32x4ExtMulHighI16x8S,
    I32x4ExtMulLowI16x8U,
    I32x4ExtMulHighI16x8U,
    I64x2ExtMulLowI32x4S,
    I64x2ExtMulHighI32x4S,
    I64x2ExtMulLowI32x4U,
    I64x2ExtMulHighI32x4U,
    // Widen before adding adjacent lanes: result[i] = source[2*i] + source[2*i+1].
    I16x8ExtAddPairwiseI8x16S,
    I16x8ExtAddPairwiseI8x16U,
    I32x4ExtAddPairwiseI16x8S,
    I32x4ExtAddPairwiseI16x8U,
    // Sum adjacent signed i16 products, wrapping the sum to i32.
    I32x4DotI16x8S,
    // Q15 product: round to nearest (ties toward positive infinity), then saturate to i16.
    I16x8Q15MulrSatS,
    // Lane indices are validated immediates, not operand-stack values.
    // Extract: v128 -> scalar, stack delta 0.
    I8x16ExtractLaneS(u8),
    I8x16ExtractLaneU(u8),
    I16x8ExtractLaneS(u8),
    I16x8ExtractLaneU(u8),
    I32x4ExtractLane(u8),
    I64x2ExtractLane(u8),
    F32x4ExtractLane(u8),
    F64x2ExtractLane(u8),
    // Replace: v128 + scalar -> v128, stack delta -1.
    I8x16ReplaceLane(u8),
    I16x8ReplaceLane(u8),
    I32x4ReplaceLane(u8),
    I64x2ReplaceLane(u8),
    F32x4ReplaceLane(u8),
    F64x2ReplaceLane(u8),

    // -- i32 arithmetic --
    I32Add,
    I32Sub,
    I32Mul,
    I32DivS,
    I32DivU,
    I32RemS,
    I32RemU,
    I32Clz,
    I32Ctz,
    I32Popcnt,

    // -- i32 bitwise --
    I32And,
    I32Or,
    I32Xor,
    I32Shl,
    I32ShrS,
    I32ShrU,
    I32Rotl,
    I32Rotr,

    // -- i32 sign extension --
    I32Extend8S,
    I32Extend16S,

    // -- i64 (arithmetic, bitwise, comparison, extension) --
    I64Add,
    I64Sub,
    I64Mul,
    I64DivS,
    I64DivU,
    I64RemS,
    I64RemU,
    I64Clz,
    I64Ctz,
    I64Popcnt,
    I64And,
    I64Or,
    I64Xor,
    I64Shl,
    I64ShrS,
    I64ShrU,
    I64Rotl,
    I64Rotr,
    I64Eqz,
    I64Eq,
    I64Ne,
    I64LtS,
    I64LtU,
    I64GtS,
    I64GtU,
    I64LeS,
    I64LeU,
    I64GeS,
    I64GeU,
    I64Extend8S,
    I64Extend16S,
    I64Extend32S,
    I64ExtendI32S,
    I64ExtendI32U,
    I32WrapI64,

    // -- f32/f64 (arithmetic, comparison) and conversions --
    F32Add,
    F32Sub,
    F32Mul,
    F32Div,
    F32Min,
    F32Max,
    F32Copysign,
    F64Add,
    F64Sub,
    F64Mul,
    F64Div,
    F64Min,
    F64Max,
    F64Copysign,
    F32Abs,
    F32Neg,
    F32Sqrt,
    F32Ceil,
    F32Floor,
    F32Trunc,
    F32Nearest,
    F64Abs,
    F64Neg,
    F64Sqrt,
    F64Ceil,
    F64Floor,
    F64Trunc,
    F64Nearest,
    F32Eq,
    F32Ne,
    F32Lt,
    F32Gt,
    F32Le,
    F32Ge,
    F64Eq,
    F64Ne,
    F64Lt,
    F64Gt,
    F64Le,
    F64Ge,
    F32ConvertI32S,
    F32ConvertI32U,
    F32ConvertI64S,
    F32ConvertI64U,
    F64ConvertI32S,
    F64ConvertI32U,
    F64ConvertI64S,
    F64ConvertI64U,
    F32DemoteF64,
    F64PromoteF32,
    I32TruncF32S,
    I32TruncF32U,
    I32TruncF64S,
    I32TruncF64U,
    I64TruncF32S,
    I64TruncF32U,
    I64TruncF64S,
    I64TruncF64U,
    I32TruncSatF32S,
    I32TruncSatF32U,
    I32TruncSatF64S,
    I32TruncSatF64U,
    I64TruncSatF32S,
    I64TruncSatF32U,
    I64TruncSatF64S,
    I64TruncSatF64U,
    I32ReinterpretF32,
    I64ReinterpretF64,
    F32ReinterpretI32,
    F64ReinterpretI64,

    // -- Comparison --
    I32Eqz,
    I32Eq,
    I32Ne,
    I32LtS,
    I32LtU,
    I32GtS,
    I32GtU,
    I32LeS,
    I32LeU,
    I32GeS,
    I32GeU,

    // -- Local variables --
    // `index` is the local's first word in the frame.
    /// Push the value of local `index` onto the stack.
    LocalGet {
        index: u32,
    },
    /// Pop the stack and store into local `index`.
    LocalSet {
        index: u32,
    },
    /// Copy top of stack into local `index` (value stays on stack).
    LocalTee {
        index: u32,
    },
    LocalGetV128 {
        index: u32,
    },
    LocalSetV128 {
        index: u32,
    },
    LocalTeeV128 {
        index: u32,
    },

    // -- Global variables --
    /// Push the value of global at `index` (module-local) onto the stack.
    GlobalGet {
        index: u32,
    },
    /// Pop the stack and store into global at `index` (module-local).
    GlobalSet {
        index: u32,
    },

    // -- Memory --
    // Load ops pop an i32 address, apply offset from MemArg, push the loaded value.
    I32Load(MemArg),
    I32Load8S(MemArg),
    I32Load8U(MemArg),
    I32Load16S(MemArg),
    I32Load16U(MemArg),
    I64Load(MemArg),
    I64Load8S(MemArg),
    I64Load8U(MemArg),
    I64Load16S(MemArg),
    I64Load16U(MemArg),
    I64Load32S(MemArg),
    I64Load32U(MemArg),
    F32Load(MemArg),
    F64Load(MemArg),
    V128Load(MemArg),
    // These read less than 16 bytes but each produces a full v128.
    V128Load8x8S(MemArg),
    V128Load8x8U(MemArg),
    V128Load16x4S(MemArg),
    V128Load16x4U(MemArg),
    V128Load32x2S(MemArg),
    V128Load32x2U(MemArg),
    V128Load8Splat(MemArg),
    V128Load16Splat(MemArg),
    V128Load32Splat(MemArg),
    V128Load64Splat(MemArg),
    V128Load32Zero(MemArg),
    V128Load64Zero(MemArg),
    // Lane loads consume an existing v128 and replace only the selected lane.
    V128Load8Lane {
        memarg: MemArg,
        lane: u8,
    },
    V128Load16Lane {
        memarg: MemArg,
        lane: u8,
    },
    V128Load32Lane {
        memarg: MemArg,
        lane: u8,
    },
    V128Load64Lane {
        memarg: MemArg,
        lane: u8,
    },
    // Store ops pop a value and an i32 address, apply offset, write to memory.
    I32Store(MemArg),
    I32Store8(MemArg),
    I32Store16(MemArg),
    I64Store(MemArg),
    I64Store8(MemArg),
    I64Store16(MemArg),
    I64Store32(MemArg),
    F32Store(MemArg),
    F64Store(MemArg),
    V128Store(MemArg),
    V128Store8Lane {
        memarg: MemArg,
        lane: u8,
    },
    V128Store16Lane {
        memarg: MemArg,
        lane: u8,
    },
    V128Store32Lane {
        memarg: MemArg,
        lane: u8,
    },
    V128Store64Lane {
        memarg: MemArg,
        lane: u8,
    },
    MemorySize,
    MemoryGrow,
    MemoryCopy,
    MemoryFill,

    // -- Control flow --
    // Branch ops carry stack cleanup metadata: `arity` is the number of
    // words to keep (block results or loop params), `stack_depth` is the
    // word depth to restore to before pushing kept words back.
    // For branches that don't cross block boundaries (e.g. compiler-internal
    // skip-then jumps), arity=0 and the cleanup is a no-op.
    /// Unconditional jump to `target`.
    Br {
        target: BrTarget,
    },
    /// Pop i32; if non-zero, jump to `target`, otherwise continue and charge
    /// `fallthrough_cost`.
    BrIf {
        target: BrTarget,
        #[cfg_attr(feature = "instruction-profile", serde(skip))]
        fallthrough_cost: u32,
    },
    /// Pop i32 index; jump to `targets[index]` or `default` if out of bounds.
    /// All targets share the same arity (spec validation ensures this).
    BrTable {
        targets: Box<[BrTarget]>,
        default: BrTarget,
    },
    /// Call function at module-level `func_idx`. The flat executor adjusts
    /// by import count to index into the compiled functions slice.
    Call {
        func_idx: u32,
    },
    /// Pop an i32 element index, look up a funcref in table `table_idx`,
    /// check its signature against type `type_idx`, and call it. The callee
    /// may be local, imported (suspends execution), or foreign (a funcref
    /// from another module; also suspends, with the type check deferred to
    /// the Store).
    CallIndirect {
        type_idx: u32,
        table_idx: u32,
    },
    /// Return from the current function.
    Return,
    /// Wasm `nop`.
    Nop,
    /// End of function. The executor stops when it reaches this.
    End,
    /// Keep the executor's use of the host's stack bounded in code that goes on
    /// without a branch or call. The guest can't observe it.
    CheckHostStack,

    /// Unreachable trap.
    Unreachable,

    /// Drop top of stack.
    Drop,
    DropV128,
    /// Pop an i32 condition and two values; push the first if the condition
    /// is non-zero, the second otherwise. Typed and untyped select compile
    /// to the same op, or `SelectV128` for vectors.
    Select,
    SelectV128,

    // -- References --
    /// Push a null reference of the given type (FuncRef or ExternRef).
    RefNull(ValueType),
    /// Pop a reference; push 1 if null, 0 otherwise.
    RefIsNull,
    /// Push a funcref to module-level function `func_idx`.
    RefFunc {
        func_idx: u32,
    },

    // -- Tables and bulk memory --
    TableGet {
        table_idx: u32,
    },
    TableSet {
        table_idx: u32,
    },
    TableSize {
        table_idx: u32,
    },
    TableGrow {
        table_idx: u32,
    },
    TableFill {
        table_idx: u32,
    },
    TableCopy {
        dst_table: u32,
        src_table: u32,
    },
    TableInit {
        elem_idx: u32,
        table_idx: u32,
    },
    ElemDrop {
        elem_idx: u32,
    },
    MemoryInit {
        data_idx: u32,
    },
    DataDrop {
        data_idx: u32,
    },
}

/// A compiled function ready for flat execution.
#[derive(Debug, Clone)]
pub struct CompiledFunction {
    /// The function's ops, each paired with the handler that executes it.
    pub(crate) code: Box<[super::flat_executor::Slot]>,
    /// Result types, for reading the entry function's results back out.
    pub result_types: Box<[ValueType]>,
    /// Words the parameters occupy: the first locals.
    pub param_words: u32,
    /// Words all locals occupy, parameters included. Declared locals start
    /// as all-zero words, which is every type's zero.
    pub local_words: u32,
    /// Words the results occupy.
    pub result_words: u32,
    /// Most operand-stack words the function's own operands occupy at once.
    pub max_stack_words: u32,
    /// Instruction budget charged on entry: the cost of the run at op 0.
    pub entry_cost: u32,
}

impl Op {
    /// Whether the op ends a run: control leaves it by branching, returning
    /// or trapping, never by falling through unconditionally.
    pub fn exits(&self) -> bool {
        matches!(
            self,
            Op::Br { .. } | Op::BrIf { .. } | Op::BrTable { .. } | Op::Return | Op::End | Op::Unreachable
        )
    }

    /// Instruction budget units the op is charged: the ops of the unfused
    /// lowering it stands for. The executor's own bookkeeping is free.
    pub fn weight(&self) -> u32 {
        match self {
            Op::CheckHostStack => 0,
            _ => 1,
        }
    }

    /// The targets the op can branch to, in order: a `br_table`'s entries,
    /// then its default.
    #[cfg(any(test, feature = "instruction-profile"))]
    pub fn targets(&self) -> impl Iterator<Item = &BrTarget> {
        let (entries, last): (&[BrTarget], _) = match self {
            Op::Br { target } | Op::BrIf { target, .. } => (&[], Some(target)),
            Op::BrTable { targets, default } => (targets, Some(default)),
            _ => (&[], None),
        };
        entries.iter().chain(last)
    }

    /// [`Op::targets`], to fill in.
    pub fn targets_mut(&mut self) -> impl Iterator<Item = &mut BrTarget> {
        let (entries, last): (&mut [BrTarget], _) = match self {
            Op::Br { target } | Op::BrIf { target, .. } => (&mut [], Some(target)),
            Op::BrTable { targets, default } => (targets, Some(default)),
            _ => (&mut [], None),
        };
        entries.iter_mut().chain(last)
    }
}

impl CompiledFunction {
    /// The function's flat bytecode, indexed by program counter.
    pub fn ops(&self) -> impl ExactSizeIterator<Item = &Op> {
        self.code.iter().map(|slot| slot.op())
    }
}

impl fmt::Display for CompiledFunction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "CompiledFunction(param_words={}, local_words={}, result_words={}, max_stack_words={}, entry_cost={})",
            self.param_words, self.local_words, self.result_words, self.max_stack_words, self.entry_cost,
        )?;
        for (i, op) in self.ops().enumerate() {
            writeln!(f, "  {i:4}: {op}")?;
        }
        Ok(())
    }
}

/// A branch's stack cleanup, when it keeps any words.
fn write_keep(f: &mut fmt::Formatter<'_>, arity: u16, stack_depth: u32) -> fmt::Result {
    if arity == 0 {
        return Ok(());
    }
    write!(f, " (stack {stack_depth}, keep {arity} values)")
}

impl fmt::Display for Op {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Op::I32Const(v) => write!(f, "i32.const {v}"),
            Op::I64Const(v) => write!(f, "i64.const {v}"),
            Op::F32Const(v) => write!(f, "f32.const {v}"),
            Op::F64Const(v) => write!(f, "f64.const {v}"),
            Op::V128Const(value) => {
                write!(f, "v128.const")?;
                for i in 0..4 {
                    let lane = u32::from_le_bytes([value[i * 4], value[i * 4 + 1], value[i * 4 + 2], value[i * 4 + 3]]);
                    write!(f, " 0x{lane:08x}")?;
                }
                Ok(())
            }
            Op::I32Add => write!(f, "i32.add"),
            Op::I32Sub => write!(f, "i32.sub"),
            Op::I32Mul => write!(f, "i32.mul"),
            Op::I32DivS => write!(f, "i32.div_s"),
            Op::I32DivU => write!(f, "i32.div_u"),
            Op::I32RemS => write!(f, "i32.rem_s"),
            Op::I32RemU => write!(f, "i32.rem_u"),
            Op::I32Clz => write!(f, "i32.clz"),
            Op::I32Ctz => write!(f, "i32.ctz"),
            Op::I32Popcnt => write!(f, "i32.popcnt"),
            Op::I32And => write!(f, "i32.and"),
            Op::I32Or => write!(f, "i32.or"),
            Op::I32Xor => write!(f, "i32.xor"),
            Op::I32Shl => write!(f, "i32.shl"),
            Op::I32ShrS => write!(f, "i32.shr_s"),
            Op::I32ShrU => write!(f, "i32.shr_u"),
            Op::I32Rotl => write!(f, "i32.rotl"),
            Op::I32Rotr => write!(f, "i32.rotr"),
            Op::I32Extend8S => write!(f, "i32.extend8_s"),
            Op::I32Extend16S => write!(f, "i32.extend16_s"),
            Op::I64Add => write!(f, "i64.add"),
            Op::I64Sub => write!(f, "i64.sub"),
            Op::I64Mul => write!(f, "i64.mul"),
            Op::I64DivS => write!(f, "i64.div_s"),
            Op::I64DivU => write!(f, "i64.div_u"),
            Op::I64RemS => write!(f, "i64.rem_s"),
            Op::I64RemU => write!(f, "i64.rem_u"),
            Op::I64Clz => write!(f, "i64.clz"),
            Op::I64Ctz => write!(f, "i64.ctz"),
            Op::I64Popcnt => write!(f, "i64.popcnt"),
            Op::I64And => write!(f, "i64.and"),
            Op::I64Or => write!(f, "i64.or"),
            Op::I64Xor => write!(f, "i64.xor"),
            Op::I64Shl => write!(f, "i64.shl"),
            Op::I64ShrS => write!(f, "i64.shr_s"),
            Op::I64ShrU => write!(f, "i64.shr_u"),
            Op::I64Rotl => write!(f, "i64.rotl"),
            Op::I64Rotr => write!(f, "i64.rotr"),
            Op::I64Eqz => write!(f, "i64.eqz"),
            Op::I64Eq => write!(f, "i64.eq"),
            Op::I64Ne => write!(f, "i64.ne"),
            Op::I64LtS => write!(f, "i64.lt_s"),
            Op::I64LtU => write!(f, "i64.lt_u"),
            Op::I64GtS => write!(f, "i64.gt_s"),
            Op::I64GtU => write!(f, "i64.gt_u"),
            Op::I64LeS => write!(f, "i64.le_s"),
            Op::I64LeU => write!(f, "i64.le_u"),
            Op::I64GeS => write!(f, "i64.ge_s"),
            Op::I64GeU => write!(f, "i64.ge_u"),
            Op::I64Extend8S => write!(f, "i64.extend8_s"),
            Op::I64Extend16S => write!(f, "i64.extend16_s"),
            Op::I64Extend32S => write!(f, "i64.extend32_s"),
            Op::I64ExtendI32S => write!(f, "i64.extend_i32_s"),
            Op::I64ExtendI32U => write!(f, "i64.extend_i32_u"),
            Op::I32WrapI64 => write!(f, "i32.wrap_i64"),
            Op::F32Add => write!(f, "f32.add"),
            Op::F32Sub => write!(f, "f32.sub"),
            Op::F32Mul => write!(f, "f32.mul"),
            Op::F32Div => write!(f, "f32.div"),
            Op::F32Min => write!(f, "f32.min"),
            Op::F32Max => write!(f, "f32.max"),
            Op::F32Copysign => write!(f, "f32.copysign"),
            Op::F64Add => write!(f, "f64.add"),
            Op::F64Sub => write!(f, "f64.sub"),
            Op::F64Mul => write!(f, "f64.mul"),
            Op::F64Div => write!(f, "f64.div"),
            Op::F64Min => write!(f, "f64.min"),
            Op::F64Max => write!(f, "f64.max"),
            Op::F64Copysign => write!(f, "f64.copysign"),
            Op::F32Abs => write!(f, "f32.abs"),
            Op::F32Neg => write!(f, "f32.neg"),
            Op::F32Sqrt => write!(f, "f32.sqrt"),
            Op::F32Ceil => write!(f, "f32.ceil"),
            Op::F32Floor => write!(f, "f32.floor"),
            Op::F32Trunc => write!(f, "f32.trunc"),
            Op::F32Nearest => write!(f, "f32.nearest"),
            Op::F64Abs => write!(f, "f64.abs"),
            Op::F64Neg => write!(f, "f64.neg"),
            Op::F64Sqrt => write!(f, "f64.sqrt"),
            Op::F64Ceil => write!(f, "f64.ceil"),
            Op::F64Floor => write!(f, "f64.floor"),
            Op::F64Trunc => write!(f, "f64.trunc"),
            Op::F64Nearest => write!(f, "f64.nearest"),
            Op::F32Eq => write!(f, "f32.eq"),
            Op::F32Ne => write!(f, "f32.ne"),
            Op::F32Lt => write!(f, "f32.lt"),
            Op::F32Gt => write!(f, "f32.gt"),
            Op::F32Le => write!(f, "f32.le"),
            Op::F32Ge => write!(f, "f32.ge"),
            Op::F64Eq => write!(f, "f64.eq"),
            Op::F64Ne => write!(f, "f64.ne"),
            Op::F64Lt => write!(f, "f64.lt"),
            Op::F64Gt => write!(f, "f64.gt"),
            Op::F64Le => write!(f, "f64.le"),
            Op::F64Ge => write!(f, "f64.ge"),
            Op::F32ConvertI32S => write!(f, "f32.convert_i32_s"),
            Op::F32ConvertI32U => write!(f, "f32.convert_i32_u"),
            Op::F32ConvertI64S => write!(f, "f32.convert_i64_s"),
            Op::F32ConvertI64U => write!(f, "f32.convert_i64_u"),
            Op::F64ConvertI32S => write!(f, "f64.convert_i32_s"),
            Op::F64ConvertI32U => write!(f, "f64.convert_i32_u"),
            Op::F64ConvertI64S => write!(f, "f64.convert_i64_s"),
            Op::F64ConvertI64U => write!(f, "f64.convert_i64_u"),
            Op::F32DemoteF64 => write!(f, "f32.demote_f64"),
            Op::F64PromoteF32 => write!(f, "f64.promote_f32"),
            Op::I32TruncF32S => write!(f, "i32.trunc_f32_s"),
            Op::I32TruncF32U => write!(f, "i32.trunc_f32_u"),
            Op::I32TruncF64S => write!(f, "i32.trunc_f64_s"),
            Op::I32TruncF64U => write!(f, "i32.trunc_f64_u"),
            Op::I64TruncF32S => write!(f, "i64.trunc_f32_s"),
            Op::I64TruncF32U => write!(f, "i64.trunc_f32_u"),
            Op::I64TruncF64S => write!(f, "i64.trunc_f64_s"),
            Op::I64TruncF64U => write!(f, "i64.trunc_f64_u"),
            Op::I32TruncSatF32S => write!(f, "i32.trunc_sat_f32_s"),
            Op::I32TruncSatF32U => write!(f, "i32.trunc_sat_f32_u"),
            Op::I32TruncSatF64S => write!(f, "i32.trunc_sat_f64_s"),
            Op::I32TruncSatF64U => write!(f, "i32.trunc_sat_f64_u"),
            Op::I64TruncSatF32S => write!(f, "i64.trunc_sat_f32_s"),
            Op::I64TruncSatF32U => write!(f, "i64.trunc_sat_f32_u"),
            Op::I64TruncSatF64S => write!(f, "i64.trunc_sat_f64_s"),
            Op::I64TruncSatF64U => write!(f, "i64.trunc_sat_f64_u"),
            Op::I32ReinterpretF32 => write!(f, "i32.reinterpret_f32"),
            Op::I64ReinterpretF64 => write!(f, "i64.reinterpret_f64"),
            Op::F32ReinterpretI32 => write!(f, "f32.reinterpret_i32"),
            Op::F64ReinterpretI64 => write!(f, "f64.reinterpret_i64"),
            Op::V128Not => write!(f, "v128.not"),
            Op::V128And => write!(f, "v128.and"),
            Op::V128AndNot => write!(f, "v128.andnot"),
            Op::V128Or => write!(f, "v128.or"),
            Op::V128Xor => write!(f, "v128.xor"),
            Op::V128Bitselect => write!(f, "v128.bitselect"),
            Op::V128AnyTrue => write!(f, "v128.any_true"),
            Op::I8x16Abs => write!(f, "i8x16.abs"),
            Op::I8x16Neg => write!(f, "i8x16.neg"),
            Op::I8x16Popcnt => write!(f, "i8x16.popcnt"),
            Op::I16x8Abs => write!(f, "i16x8.abs"),
            Op::I16x8Neg => write!(f, "i16x8.neg"),
            Op::I32x4Abs => write!(f, "i32x4.abs"),
            Op::I32x4Neg => write!(f, "i32x4.neg"),
            Op::I64x2Abs => write!(f, "i64x2.abs"),
            Op::I64x2Neg => write!(f, "i64x2.neg"),
            Op::I8x16AllTrue => write!(f, "i8x16.all_true"),
            Op::I8x16Bitmask => write!(f, "i8x16.bitmask"),
            Op::I16x8AllTrue => write!(f, "i16x8.all_true"),
            Op::I16x8Bitmask => write!(f, "i16x8.bitmask"),
            Op::I32x4AllTrue => write!(f, "i32x4.all_true"),
            Op::I32x4Bitmask => write!(f, "i32x4.bitmask"),
            Op::I64x2AllTrue => write!(f, "i64x2.all_true"),
            Op::I64x2Bitmask => write!(f, "i64x2.bitmask"),
            Op::I8x16Splat => write!(f, "i8x16.splat"),
            Op::I16x8Splat => write!(f, "i16x8.splat"),
            Op::I32x4Splat => write!(f, "i32x4.splat"),
            Op::I64x2Splat => write!(f, "i64x2.splat"),
            Op::F32x4Splat => write!(f, "f32x4.splat"),
            Op::F64x2Splat => write!(f, "f64x2.splat"),
            Op::I8x16Shuffle(lanes) => {
                write!(f, "i8x16.shuffle")?;
                for i in 0..4 {
                    let lane = u32::from_le_bytes([lanes[i * 4], lanes[i * 4 + 1], lanes[i * 4 + 2], lanes[i * 4 + 3]]);
                    write!(f, " 0x{lane:08x}")?;
                }
                Ok(())
            }
            Op::I8x16Swizzle => write!(f, "i8x16.swizzle"),
            Op::I8x16Eq => write!(f, "i8x16.eq"),
            Op::I8x16Ne => write!(f, "i8x16.ne"),
            Op::I8x16LtS => write!(f, "i8x16.lt_s"),
            Op::I8x16LtU => write!(f, "i8x16.lt_u"),
            Op::I8x16GtS => write!(f, "i8x16.gt_s"),
            Op::I8x16GtU => write!(f, "i8x16.gt_u"),
            Op::I8x16LeS => write!(f, "i8x16.le_s"),
            Op::I8x16LeU => write!(f, "i8x16.le_u"),
            Op::I8x16GeS => write!(f, "i8x16.ge_s"),
            Op::I8x16GeU => write!(f, "i8x16.ge_u"),
            Op::I16x8Eq => write!(f, "i16x8.eq"),
            Op::I16x8Ne => write!(f, "i16x8.ne"),
            Op::I16x8LtS => write!(f, "i16x8.lt_s"),
            Op::I16x8LtU => write!(f, "i16x8.lt_u"),
            Op::I16x8GtS => write!(f, "i16x8.gt_s"),
            Op::I16x8GtU => write!(f, "i16x8.gt_u"),
            Op::I16x8LeS => write!(f, "i16x8.le_s"),
            Op::I16x8LeU => write!(f, "i16x8.le_u"),
            Op::I16x8GeS => write!(f, "i16x8.ge_s"),
            Op::I16x8GeU => write!(f, "i16x8.ge_u"),
            Op::I32x4Eq => write!(f, "i32x4.eq"),
            Op::I32x4Ne => write!(f, "i32x4.ne"),
            Op::I32x4LtS => write!(f, "i32x4.lt_s"),
            Op::I32x4LtU => write!(f, "i32x4.lt_u"),
            Op::I32x4GtS => write!(f, "i32x4.gt_s"),
            Op::I32x4GtU => write!(f, "i32x4.gt_u"),
            Op::I32x4LeS => write!(f, "i32x4.le_s"),
            Op::I32x4LeU => write!(f, "i32x4.le_u"),
            Op::I32x4GeS => write!(f, "i32x4.ge_s"),
            Op::I32x4GeU => write!(f, "i32x4.ge_u"),
            Op::F32x4Eq => write!(f, "f32x4.eq"),
            Op::F32x4Ne => write!(f, "f32x4.ne"),
            Op::F32x4Lt => write!(f, "f32x4.lt"),
            Op::F32x4Gt => write!(f, "f32x4.gt"),
            Op::F32x4Le => write!(f, "f32x4.le"),
            Op::F32x4Ge => write!(f, "f32x4.ge"),
            Op::I64x2Eq => write!(f, "i64x2.eq"),
            Op::I64x2Ne => write!(f, "i64x2.ne"),
            Op::I64x2LtS => write!(f, "i64x2.lt_s"),
            Op::I64x2GtS => write!(f, "i64x2.gt_s"),
            Op::I64x2LeS => write!(f, "i64x2.le_s"),
            Op::I64x2GeS => write!(f, "i64x2.ge_s"),
            Op::F64x2Eq => write!(f, "f64x2.eq"),
            Op::F64x2Ne => write!(f, "f64x2.ne"),
            Op::F64x2Lt => write!(f, "f64x2.lt"),
            Op::F64x2Gt => write!(f, "f64x2.gt"),
            Op::F64x2Le => write!(f, "f64x2.le"),
            Op::F64x2Ge => write!(f, "f64x2.ge"),
            Op::I8x16Shl => write!(f, "i8x16.shl"),
            Op::I8x16ShrS => write!(f, "i8x16.shr_s"),
            Op::I8x16ShrU => write!(f, "i8x16.shr_u"),
            Op::I16x8Shl => write!(f, "i16x8.shl"),
            Op::I16x8ShrS => write!(f, "i16x8.shr_s"),
            Op::I16x8ShrU => write!(f, "i16x8.shr_u"),
            Op::I32x4Shl => write!(f, "i32x4.shl"),
            Op::I32x4ShrS => write!(f, "i32x4.shr_s"),
            Op::I32x4ShrU => write!(f, "i32x4.shr_u"),
            Op::I64x2Shl => write!(f, "i64x2.shl"),
            Op::I64x2ShrS => write!(f, "i64x2.shr_s"),
            Op::I64x2ShrU => write!(f, "i64x2.shr_u"),
            Op::I8x16Add => write!(f, "i8x16.add"),
            Op::I8x16Sub => write!(f, "i8x16.sub"),
            Op::I8x16AddSatS => write!(f, "i8x16.add_sat_s"),
            Op::I8x16AddSatU => write!(f, "i8x16.add_sat_u"),
            Op::I8x16SubSatS => write!(f, "i8x16.sub_sat_s"),
            Op::I8x16SubSatU => write!(f, "i8x16.sub_sat_u"),
            Op::I8x16MinS => write!(f, "i8x16.min_s"),
            Op::I8x16MinU => write!(f, "i8x16.min_u"),
            Op::I8x16MaxS => write!(f, "i8x16.max_s"),
            Op::I8x16MaxU => write!(f, "i8x16.max_u"),
            Op::I8x16AvgrU => write!(f, "i8x16.avgr_u"),
            Op::I16x8Add => write!(f, "i16x8.add"),
            Op::I16x8Sub => write!(f, "i16x8.sub"),
            Op::I16x8AddSatS => write!(f, "i16x8.add_sat_s"),
            Op::I16x8AddSatU => write!(f, "i16x8.add_sat_u"),
            Op::I16x8SubSatS => write!(f, "i16x8.sub_sat_s"),
            Op::I16x8SubSatU => write!(f, "i16x8.sub_sat_u"),
            Op::I16x8MinS => write!(f, "i16x8.min_s"),
            Op::I16x8MinU => write!(f, "i16x8.min_u"),
            Op::I16x8MaxS => write!(f, "i16x8.max_s"),
            Op::I16x8MaxU => write!(f, "i16x8.max_u"),
            Op::I16x8AvgrU => write!(f, "i16x8.avgr_u"),
            Op::I16x8Mul => write!(f, "i16x8.mul"),
            Op::I32x4Add => write!(f, "i32x4.add"),
            Op::I32x4Sub => write!(f, "i32x4.sub"),
            Op::I32x4MinS => write!(f, "i32x4.min_s"),
            Op::I32x4MinU => write!(f, "i32x4.min_u"),
            Op::I32x4MaxS => write!(f, "i32x4.max_s"),
            Op::I32x4MaxU => write!(f, "i32x4.max_u"),
            Op::I32x4Mul => write!(f, "i32x4.mul"),
            Op::I64x2Add => write!(f, "i64x2.add"),
            Op::I64x2Sub => write!(f, "i64x2.sub"),
            Op::I64x2Mul => write!(f, "i64x2.mul"),
            Op::F32x4Abs => write!(f, "f32x4.abs"),
            Op::F32x4Neg => write!(f, "f32x4.neg"),
            Op::F32x4Sqrt => write!(f, "f32x4.sqrt"),
            Op::F32x4Ceil => write!(f, "f32x4.ceil"),
            Op::F32x4Floor => write!(f, "f32x4.floor"),
            Op::F32x4Trunc => write!(f, "f32x4.trunc"),
            Op::F32x4Nearest => write!(f, "f32x4.nearest"),
            Op::F32x4Add => write!(f, "f32x4.add"),
            Op::F32x4Sub => write!(f, "f32x4.sub"),
            Op::F32x4Mul => write!(f, "f32x4.mul"),
            Op::F32x4Div => write!(f, "f32x4.div"),
            Op::F32x4Min => write!(f, "f32x4.min"),
            Op::F32x4Max => write!(f, "f32x4.max"),
            Op::F32x4PMin => write!(f, "f32x4.pmin"),
            Op::F32x4PMax => write!(f, "f32x4.pmax"),
            Op::F64x2Abs => write!(f, "f64x2.abs"),
            Op::F64x2Neg => write!(f, "f64x2.neg"),
            Op::F64x2Sqrt => write!(f, "f64x2.sqrt"),
            Op::F64x2Ceil => write!(f, "f64x2.ceil"),
            Op::F64x2Floor => write!(f, "f64x2.floor"),
            Op::F64x2Trunc => write!(f, "f64x2.trunc"),
            Op::F64x2Nearest => write!(f, "f64x2.nearest"),
            Op::F64x2Add => write!(f, "f64x2.add"),
            Op::F64x2Sub => write!(f, "f64x2.sub"),
            Op::F64x2Mul => write!(f, "f64x2.mul"),
            Op::F64x2Div => write!(f, "f64x2.div"),
            Op::F64x2Min => write!(f, "f64x2.min"),
            Op::F64x2Max => write!(f, "f64x2.max"),
            Op::F64x2PMin => write!(f, "f64x2.pmin"),
            Op::F64x2PMax => write!(f, "f64x2.pmax"),
            Op::I32x4TruncSatF32x4S => write!(f, "i32x4.trunc_sat_f32x4_s"),
            Op::I32x4TruncSatF32x4U => write!(f, "i32x4.trunc_sat_f32x4_u"),
            Op::F32x4ConvertI32x4S => write!(f, "f32x4.convert_i32x4_s"),
            Op::F32x4ConvertI32x4U => write!(f, "f32x4.convert_i32x4_u"),
            Op::I32x4TruncSatF64x2SZero => write!(f, "i32x4.trunc_sat_f64x2_s_zero"),
            Op::I32x4TruncSatF64x2UZero => write!(f, "i32x4.trunc_sat_f64x2_u_zero"),
            Op::F64x2ConvertLowI32x4S => write!(f, "f64x2.convert_low_i32x4_s"),
            Op::F64x2ConvertLowI32x4U => write!(f, "f64x2.convert_low_i32x4_u"),
            Op::F32x4DemoteF64x2Zero => write!(f, "f32x4.demote_f64x2_zero"),
            Op::F64x2PromoteLowF32x4 => write!(f, "f64x2.promote_low_f32x4"),
            Op::I8x16NarrowI16x8S => write!(f, "i8x16.narrow_i16x8_s"),
            Op::I8x16NarrowI16x8U => write!(f, "i8x16.narrow_i16x8_u"),
            Op::I16x8NarrowI32x4S => write!(f, "i16x8.narrow_i32x4_s"),
            Op::I16x8NarrowI32x4U => write!(f, "i16x8.narrow_i32x4_u"),
            Op::I16x8ExtendLowI8x16S => write!(f, "i16x8.extend_low_i8x16_s"),
            Op::I16x8ExtendHighI8x16S => write!(f, "i16x8.extend_high_i8x16_s"),
            Op::I16x8ExtendLowI8x16U => write!(f, "i16x8.extend_low_i8x16_u"),
            Op::I16x8ExtendHighI8x16U => write!(f, "i16x8.extend_high_i8x16_u"),
            Op::I32x4ExtendLowI16x8S => write!(f, "i32x4.extend_low_i16x8_s"),
            Op::I32x4ExtendHighI16x8S => write!(f, "i32x4.extend_high_i16x8_s"),
            Op::I32x4ExtendLowI16x8U => write!(f, "i32x4.extend_low_i16x8_u"),
            Op::I32x4ExtendHighI16x8U => write!(f, "i32x4.extend_high_i16x8_u"),
            Op::I64x2ExtendLowI32x4S => write!(f, "i64x2.extend_low_i32x4_s"),
            Op::I64x2ExtendHighI32x4S => write!(f, "i64x2.extend_high_i32x4_s"),
            Op::I64x2ExtendLowI32x4U => write!(f, "i64x2.extend_low_i32x4_u"),
            Op::I64x2ExtendHighI32x4U => write!(f, "i64x2.extend_high_i32x4_u"),
            Op::I16x8ExtMulLowI8x16S => write!(f, "i16x8.extmul_low_i8x16_s"),
            Op::I16x8ExtMulHighI8x16S => write!(f, "i16x8.extmul_high_i8x16_s"),
            Op::I16x8ExtMulLowI8x16U => write!(f, "i16x8.extmul_low_i8x16_u"),
            Op::I16x8ExtMulHighI8x16U => write!(f, "i16x8.extmul_high_i8x16_u"),
            Op::I32x4ExtMulLowI16x8S => write!(f, "i32x4.extmul_low_i16x8_s"),
            Op::I32x4ExtMulHighI16x8S => write!(f, "i32x4.extmul_high_i16x8_s"),
            Op::I32x4ExtMulLowI16x8U => write!(f, "i32x4.extmul_low_i16x8_u"),
            Op::I32x4ExtMulHighI16x8U => write!(f, "i32x4.extmul_high_i16x8_u"),
            Op::I64x2ExtMulLowI32x4S => write!(f, "i64x2.extmul_low_i32x4_s"),
            Op::I64x2ExtMulHighI32x4S => write!(f, "i64x2.extmul_high_i32x4_s"),
            Op::I64x2ExtMulLowI32x4U => write!(f, "i64x2.extmul_low_i32x4_u"),
            Op::I64x2ExtMulHighI32x4U => write!(f, "i64x2.extmul_high_i32x4_u"),
            Op::I16x8ExtAddPairwiseI8x16S => write!(f, "i16x8.extadd_pairwise_i8x16_s"),
            Op::I16x8ExtAddPairwiseI8x16U => write!(f, "i16x8.extadd_pairwise_i8x16_u"),
            Op::I32x4ExtAddPairwiseI16x8S => write!(f, "i32x4.extadd_pairwise_i16x8_s"),
            Op::I32x4ExtAddPairwiseI16x8U => write!(f, "i32x4.extadd_pairwise_i16x8_u"),
            Op::I32x4DotI16x8S => write!(f, "i32x4.dot_i16x8_s"),
            Op::I16x8Q15MulrSatS => write!(f, "i16x8.q15mulr_sat_s"),
            Op::I8x16ExtractLaneS(lane) => write!(f, "i8x16.extract_lane_s {lane}"),
            Op::I8x16ExtractLaneU(lane) => write!(f, "i8x16.extract_lane_u {lane}"),
            Op::I16x8ExtractLaneS(lane) => write!(f, "i16x8.extract_lane_s {lane}"),
            Op::I16x8ExtractLaneU(lane) => write!(f, "i16x8.extract_lane_u {lane}"),
            Op::I32x4ExtractLane(lane) => write!(f, "i32x4.extract_lane {lane}"),
            Op::I64x2ExtractLane(lane) => write!(f, "i64x2.extract_lane {lane}"),
            Op::F32x4ExtractLane(lane) => write!(f, "f32x4.extract_lane {lane}"),
            Op::F64x2ExtractLane(lane) => write!(f, "f64x2.extract_lane {lane}"),
            Op::I8x16ReplaceLane(lane) => write!(f, "i8x16.replace_lane {lane}"),
            Op::I16x8ReplaceLane(lane) => write!(f, "i16x8.replace_lane {lane}"),
            Op::I32x4ReplaceLane(lane) => write!(f, "i32x4.replace_lane {lane}"),
            Op::I64x2ReplaceLane(lane) => write!(f, "i64x2.replace_lane {lane}"),
            Op::F32x4ReplaceLane(lane) => write!(f, "f32x4.replace_lane {lane}"),
            Op::F64x2ReplaceLane(lane) => write!(f, "f64x2.replace_lane {lane}"),
            Op::Select => write!(f, "select"),
            Op::SelectV128 => write!(f, "select.v128"),
            Op::RefNull(t) => write!(f, "ref.null {t}"),
            Op::RefIsNull => write!(f, "ref.is_null"),
            Op::RefFunc { func_idx } => write!(f, "ref.func {func_idx}"),
            Op::TableGet { table_idx } => write!(f, "table.get {table_idx}"),
            Op::TableSet { table_idx } => write!(f, "table.set {table_idx}"),
            Op::TableSize { table_idx } => write!(f, "table.size {table_idx}"),
            Op::TableGrow { table_idx } => write!(f, "table.grow {table_idx}"),
            Op::TableFill { table_idx } => write!(f, "table.fill {table_idx}"),
            Op::TableCopy { dst_table, src_table } => write!(f, "table.copy {dst_table} {src_table}"),
            Op::TableInit { elem_idx, table_idx } => write!(f, "table.init {elem_idx} {table_idx}"),
            Op::ElemDrop { elem_idx } => write!(f, "elem.drop {elem_idx}"),
            Op::MemoryInit { data_idx } => write!(f, "memory.init {data_idx}"),
            Op::DataDrop { data_idx } => write!(f, "data.drop {data_idx}"),
            Op::I32Eqz => write!(f, "i32.eqz"),
            Op::I32Eq => write!(f, "i32.eq"),
            Op::I32Ne => write!(f, "i32.ne"),
            Op::I32LtS => write!(f, "i32.lt_s"),
            Op::I32LtU => write!(f, "i32.lt_u"),
            Op::I32GtS => write!(f, "i32.gt_s"),
            Op::I32GtU => write!(f, "i32.gt_u"),
            Op::I32LeS => write!(f, "i32.le_s"),
            Op::I32LeU => write!(f, "i32.le_u"),
            Op::I32GeS => write!(f, "i32.ge_s"),
            Op::I32GeU => write!(f, "i32.ge_u"),
            Op::LocalGet { index } => write!(f, "local.get {index}"),
            Op::LocalSet { index } => write!(f, "local.set {index}"),
            Op::LocalTee { index } => write!(f, "local.tee {index}"),
            Op::LocalGetV128 { index } => write!(f, "local.get.v128 {index}"),
            Op::LocalSetV128 { index } => write!(f, "local.set.v128 {index}"),
            Op::LocalTeeV128 { index } => write!(f, "local.tee.v128 {index}"),
            Op::GlobalGet { index } => write!(f, "global.get {index}"),
            Op::GlobalSet { index } => write!(f, "global.set {index}"),
            Op::I32Load(m) => write!(f, "i32.load offset={}", m.offset),
            Op::I32Load8S(m) => write!(f, "i32.load8_s offset={}", m.offset),
            Op::I32Load8U(m) => write!(f, "i32.load8_u offset={}", m.offset),
            Op::I32Load16S(m) => write!(f, "i32.load16_s offset={}", m.offset),
            Op::I32Load16U(m) => write!(f, "i32.load16_u offset={}", m.offset),
            Op::I64Load(m) => write!(f, "i64.load offset={}", m.offset),
            Op::I64Load8S(m) => write!(f, "i64.load8_s offset={}", m.offset),
            Op::I64Load8U(m) => write!(f, "i64.load8_u offset={}", m.offset),
            Op::I64Load16S(m) => write!(f, "i64.load16_s offset={}", m.offset),
            Op::I64Load16U(m) => write!(f, "i64.load16_u offset={}", m.offset),
            Op::I64Load32S(m) => write!(f, "i64.load32_s offset={}", m.offset),
            Op::I64Load32U(m) => write!(f, "i64.load32_u offset={}", m.offset),
            Op::F32Load(m) => write!(f, "f32.load offset={}", m.offset),
            Op::F64Load(m) => write!(f, "f64.load offset={}", m.offset),
            Op::V128Load(m) => write!(f, "v128.load offset={}", m.offset),
            Op::V128Load8x8S(m) => write!(f, "v128.load8x8_s offset={}", m.offset),
            Op::V128Load8x8U(m) => write!(f, "v128.load8x8_u offset={}", m.offset),
            Op::V128Load16x4S(m) => write!(f, "v128.load16x4_s offset={}", m.offset),
            Op::V128Load16x4U(m) => write!(f, "v128.load16x4_u offset={}", m.offset),
            Op::V128Load32x2S(m) => write!(f, "v128.load32x2_s offset={}", m.offset),
            Op::V128Load32x2U(m) => write!(f, "v128.load32x2_u offset={}", m.offset),
            Op::V128Load8Splat(m) => write!(f, "v128.load8_splat offset={}", m.offset),
            Op::V128Load16Splat(m) => write!(f, "v128.load16_splat offset={}", m.offset),
            Op::V128Load32Splat(m) => write!(f, "v128.load32_splat offset={}", m.offset),
            Op::V128Load64Splat(m) => write!(f, "v128.load64_splat offset={}", m.offset),
            Op::V128Load32Zero(m) => write!(f, "v128.load32_zero offset={}", m.offset),
            Op::V128Load64Zero(m) => write!(f, "v128.load64_zero offset={}", m.offset),
            Op::V128Load8Lane { memarg, lane } => {
                write!(f, "v128.load8_lane offset={} {lane}", memarg.offset)
            }
            Op::V128Load16Lane { memarg, lane } => {
                write!(f, "v128.load16_lane offset={} {lane}", memarg.offset)
            }
            Op::V128Load32Lane { memarg, lane } => {
                write!(f, "v128.load32_lane offset={} {lane}", memarg.offset)
            }
            Op::V128Load64Lane { memarg, lane } => {
                write!(f, "v128.load64_lane offset={} {lane}", memarg.offset)
            }
            Op::I32Store(m) => write!(f, "i32.store offset={}", m.offset),
            Op::I32Store8(m) => write!(f, "i32.store8 offset={}", m.offset),
            Op::I32Store16(m) => write!(f, "i32.store16 offset={}", m.offset),
            Op::I64Store(m) => write!(f, "i64.store offset={}", m.offset),
            Op::I64Store8(m) => write!(f, "i64.store8 offset={}", m.offset),
            Op::I64Store16(m) => write!(f, "i64.store16 offset={}", m.offset),
            Op::I64Store32(m) => write!(f, "i64.store32 offset={}", m.offset),
            Op::F32Store(m) => write!(f, "f32.store offset={}", m.offset),
            Op::F64Store(m) => write!(f, "f64.store offset={}", m.offset),
            Op::V128Store(m) => write!(f, "v128.store offset={}", m.offset),
            Op::V128Store8Lane { memarg, lane } => {
                write!(f, "v128.store8_lane offset={} {lane}", memarg.offset)
            }
            Op::V128Store16Lane { memarg, lane } => {
                write!(f, "v128.store16_lane offset={} {lane}", memarg.offset)
            }
            Op::V128Store32Lane { memarg, lane } => {
                write!(f, "v128.store32_lane offset={} {lane}", memarg.offset)
            }
            Op::V128Store64Lane { memarg, lane } => {
                write!(f, "v128.store64_lane offset={} {lane}", memarg.offset)
            }
            Op::MemorySize => write!(f, "memory.size"),
            Op::MemoryGrow => write!(f, "memory.grow"),
            Op::MemoryCopy => write!(f, "memory.copy"),
            Op::MemoryFill => write!(f, "memory.fill"),
            Op::Br { target } => {
                write!(f, "br -> {} [{}]", target.pc, target.cost)?;
                write_keep(f, target.arity, target.stack_depth)
            }
            Op::BrIf {
                target,
                fallthrough_cost,
            } => {
                write!(f, "br_if -> {} [{}, else {fallthrough_cost}]", target.pc, target.cost)?;
                write_keep(f, target.arity, target.stack_depth)
            }
            Op::BrTable { targets, default } => {
                write!(f, "br_table [")?;
                for (i, t) in targets.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{} [{}]", t.pc, t.cost)?;
                }
                write!(f, "] default -> {} [{}]", default.pc, default.cost)?;
                write_keep(f, default.arity, default.stack_depth)
            }
            Op::Call { func_idx } => write!(f, "call {func_idx}"),
            Op::CallIndirect { type_idx, table_idx } => {
                write!(f, "call_indirect (type {type_idx}) (table {table_idx})")
            }
            Op::Return => write!(f, "return"),
            Op::Nop => write!(f, "nop"),
            Op::End => write!(f, "end"),
            Op::CheckHostStack => write!(f, "check_host_stack"),
            Op::Unreachable => write!(f, "unreachable"),
            Op::Drop => write!(f, "drop"),
            Op::DropV128 => write!(f, "drop.v128"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn branch_costs_fit_without_growing_ops() {
        // BrTable sets the size: a boxed slice and a default target, after the tag.
        assert_eq!(size_of::<Op>(), 40);
        assert_eq!(size_of::<BrTarget>(), 16);
    }
}
