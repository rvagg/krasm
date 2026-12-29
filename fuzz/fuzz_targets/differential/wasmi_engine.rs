//! Wasmi as an independent check on krasm's engines.
//!
//! krasm's engines share a decoder, a validator and the operations in `ops/`,
//! so they agree on any mistake made there. Wasmi shares none of that code. It
//! decodes the bytes krasm decoded, and must accept them, return the same
//! results and trap for the same reasons.
//!
//! Wasmi can be wrong too: the specification settles a disagreement.

use krasm::parser::instruction::{InstructionKind, SimdOp};
use krasm::parser::module::Limits;
use krasm::{RuntimeError, ValidatedModule, Value};
use wasmi::errors::{ErrorKind, InstantiationError};
use wasmi::{
    CompilationMode, Config, Engine, Error, F32, F64, Instance, Module, Nullable, Store, StoreLimits,
    StoreLimitsBuilder, TrapCode, V128, Val,
};

/// Fuel for instantiation and for each call. Wasmi only runs calls the flat
/// engine completed within its budget, so running out is rare: this allows ten
/// units for each of krasm's.
const FUEL: u64 = 10 * super::BUDGET;

/// Bytes in a page of linear memory (spec 4.2.8).
const PAGE_SIZE: usize = 65536;

/// A module instantiated on Wasmi.
pub struct WasmiInstance {
    store: Store<StoreLimits>,
    instance: Instance,
}

impl WasmiInstance {
    /// Instantiate `module` from the `bytes` it was decoded from, given how it
    /// went on the flat engine. `None` if there is nothing further to compare:
    /// instantiation trapped, or the module is one that Wasmi may treat
    /// differently.
    pub fn new(module: &ValidatedModule, bytes: &[u8], flat: Result<(), &RuntimeError>) -> Option<Self> {
        if !module.imports.imports.is_empty() || may_choose_nan(module) {
            return None;
        }
        let engine = Engine::new(&config());
        let limits = store_limits(module);
        let module = match Module::new(&engine, bytes) {
            Ok(module) => module,
            Err(error) => match error.kind() {
                ErrorKind::Translation(_) | ErrorKind::ImplementationLimits(_) => return None,
                _ => panic!("Wasmi rejects a module krasm validated: {error}"),
            },
        };
        let mut store = Store::new(&engine, limits);
        store.limiter(|limits| limits);
        store.set_fuel(FUEL).expect("fuel is metered");
        match (flat, Instance::new(&mut store, &module, &[])) {
            (Ok(()), Ok(instance)) => Some(WasmiInstance { store, instance }),
            (Err(flat), Err(wasmi)) => {
                assert_same_trap(flat, trap_code(&wasmi), "instantiation");
                None
            }
            (flat, wasmi) => panic!("engines disagree on instantiation: flat {flat:?}, Wasmi {wasmi:?}"),
        }
    }

    /// Call the export `name` and panic unless the outcome matches the flat
    /// engine's. `None` if Wasmi ran out of fuel or stack: its state may differ
    /// from then on.
    pub fn check(mut self, name: &str, args: &[Value], flat: &Result<Vec<Value>, RuntimeError>) -> Option<Self> {
        let func = (self.instance.get_func(&self.store, name)).expect("Wasmi has every export");
        let args: Vec<Val> = args.iter().map(to_wasmi).collect();
        let results = func.ty(&self.store).results().len();
        let mut results = vec![Val::I32(0); results];

        self.store.set_fuel(FUEL).expect("fuel is metered");
        match (flat, func.call(&mut self.store, &args, &mut results)) {
            (Ok(flat), Ok(())) => assert!(
                flat.len() == results.len() && flat.iter().zip(&results).all(|(f, w)| same_value(f, w)),
                "engines disagree on {name}: flat {flat:?}, Wasmi {results:?}"
            ),
            (flat, Err(error)) => match (flat, trap_code(&error)) {
                (_, TrapCode::OutOfFuel | TrapCode::StackOverflow) => return None,
                (Err(flat), code) => assert_same_trap(flat, code, name),
                (Ok(flat), code) => panic!("engines disagree on {name}: flat {flat:?}, Wasmi {code:?}"),
            },
            (Err(flat), Ok(())) => panic!("engines disagree on {name}: flat {flat}, Wasmi {results:?}"),
        }
        Some(self)
    }
}

/// WebAssembly 2.0 and nothing later, so that Wasmi rejects what krasm must.
fn config() -> Config {
    let mut config = Config::default();
    config
        .wasm_multi_memory(false)
        .wasm_tail_call(false)
        .wasm_extended_const(false)
        .wasm_custom_page_sizes(false)
        .wasm_wide_arithmetic(false)
        .wasm_relaxed_simd(false)
        .consume_fuel(true)
        // Translate up front, so Wasmi's own limits show before any call.
        .compilation_mode(CompilationMode::Eager);
    config
}

/// Growth limits for the store: a target may give `module` lower maximums than
/// its bytes declare. Wasmi applies the declared ones itself.
fn store_limits(module: &ValidatedModule) -> StoreLimits {
    let pages = largest_maximum(module.memory.memory.iter().map(|memory| &memory.limits));
    let elements = largest_maximum(module.table.tables.iter().map(|table| &table.limits));
    StoreLimitsBuilder::new()
        .memory_size(pages * PAGE_SIZE)
        .table_elements(elements)
        .build()
}

fn largest_maximum<'a>(limits: impl Iterator<Item = &'a Limits>) -> usize {
    let maximums = limits.map(|limits| limits.max.unwrap_or(u32::MAX));
    maximums.max().unwrap_or(0) as usize
}

/// Whether `module` holds an operation whose NaN results the specification
/// leaves open (spec 4.3.3, NaN propagation). Two correct engines may return
/// different bits for it, which integer code can then observe.
fn may_choose_nan(module: &ValidatedModule) -> bool {
    (module.code.code.iter())
        .flat_map(|function| function.body.flatten())
        .any(|instruction| match instruction.kind {
            InstructionKind::Simd(op) => matches!(
                op,
                SimdOp::F32x4Ceil
                    | SimdOp::F32x4Floor
                    | SimdOp::F32x4Trunc
                    | SimdOp::F32x4Nearest
                    | SimdOp::F32x4Sqrt
                    | SimdOp::F32x4Add
                    | SimdOp::F32x4Sub
                    | SimdOp::F32x4Mul
                    | SimdOp::F32x4Div
                    | SimdOp::F32x4Min
                    | SimdOp::F32x4Max
                    | SimdOp::F32x4DemoteF64x2Zero
                    | SimdOp::F64x2Ceil
                    | SimdOp::F64x2Floor
                    | SimdOp::F64x2Trunc
                    | SimdOp::F64x2Nearest
                    | SimdOp::F64x2Sqrt
                    | SimdOp::F64x2Add
                    | SimdOp::F64x2Sub
                    | SimdOp::F64x2Mul
                    | SimdOp::F64x2Div
                    | SimdOp::F64x2Min
                    | SimdOp::F64x2Max
                    | SimdOp::F64x2PromoteLowF32x4
            ),
            kind => matches!(
                kind,
                InstructionKind::F32Ceil
                    | InstructionKind::F32Floor
                    | InstructionKind::F32Trunc
                    | InstructionKind::F32Nearest
                    | InstructionKind::F32Sqrt
                    | InstructionKind::F32Add
                    | InstructionKind::F32Sub
                    | InstructionKind::F32Mul
                    | InstructionKind::F32Div
                    | InstructionKind::F32Min
                    | InstructionKind::F32Max
                    | InstructionKind::F32DemoteF64
                    | InstructionKind::F64Ceil
                    | InstructionKind::F64Floor
                    | InstructionKind::F64Trunc
                    | InstructionKind::F64Nearest
                    | InstructionKind::F64Sqrt
                    | InstructionKind::F64Add
                    | InstructionKind::F64Sub
                    | InstructionKind::F64Mul
                    | InstructionKind::F64Div
                    | InstructionKind::F64Min
                    | InstructionKind::F64Max
                    | InstructionKind::F64PromoteF32
            ),
        })
}

/// The trap behind `error`. Wasmi reports an active element segment that
/// overruns its table as a failed instantiation, where the specification traps.
fn trap_code(error: &Error) -> TrapCode {
    match error.kind() {
        ErrorKind::Instantiation(InstantiationError::ElementSegmentDoesNotFit { .. }) => TrapCode::TableOutOfBounds,
        kind => (kind.as_trap_code()).unwrap_or_else(|| panic!("Wasmi failed without a trap: {error}")),
    }
}

fn assert_same_trap(flat: &RuntimeError, wasmi: TrapCode, what: &str) {
    let same = match flat {
        RuntimeError::Trap(message) => message == "unreachable" && wasmi == TrapCode::UnreachableCodeReached,
        RuntimeError::DivisionByZero => wasmi == TrapCode::IntegerDivisionByZero,
        RuntimeError::IntegerOverflow => wasmi == TrapCode::IntegerOverflow,
        RuntimeError::InvalidConversion(_) => wasmi == TrapCode::BadConversionToInteger,
        RuntimeError::MemoryError(_) => wasmi == TrapCode::MemoryOutOfBounds,
        RuntimeError::TableIndexOutOfBounds(_) => wasmi == TrapCode::TableOutOfBounds,
        // `call_indirect` through a null entry, or past the end of the table.
        RuntimeError::UndefinedElement(_) => {
            matches!(wasmi, TrapCode::IndirectCallToNull | TrapCode::TableOutOfBounds)
        }
        RuntimeError::IndirectCallTypeMismatch { .. } => wasmi == TrapCode::BadSignature,
        _ => false,
    };
    assert!(same, "engines trap differently in {what}: flat {flat}, Wasmi {wasmi:?}");
}

fn to_wasmi(value: &Value) -> Val {
    match value {
        Value::I32(v) => Val::I32(*v),
        Value::I64(v) => Val::I64(*v),
        Value::F32(v) => Val::F32(F32::from_bits(v.to_bits())),
        Value::F64(v) => Val::F64(F64::from_bits(v.to_bits())),
        Value::V128(bytes) => Val::V128(V128::from(u128::from_le_bytes(*bytes))),
        Value::FuncRef(None) => Val::FuncRef(Nullable::Null),
        Value::ExternRef(None) => Val::ExternRef(Nullable::Null),
        Value::FuncRef(Some(_)) | Value::ExternRef(Some(_)) => unreachable!("reference arguments are null"),
    }
}

/// Equal values, comparing floats by bits. Function references name different
/// stores, so only their nullness compares.
fn same_value(flat: &Value, wasmi: &Val) -> bool {
    match (flat, wasmi) {
        (Value::I32(f), Val::I32(w)) => f == w,
        (Value::I64(f), Val::I64(w)) => f == w,
        (Value::F32(f), Val::F32(w)) => f.to_bits() == w.to_bits(),
        (Value::F64(f), Val::F64(w)) => f.to_bits() == w.to_bits(),
        (Value::V128(f), Val::V128(w)) => u128::from_le_bytes(*f) == w.as_u128(),
        (Value::FuncRef(f), Val::FuncRef(w)) => f.is_none() == w.is_null(),
        (Value::ExternRef(f), Val::ExternRef(w)) => f.is_none() == w.is_null(),
        _ => false,
    }
}
