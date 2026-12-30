//! Wasmi as an independent check on krasm's engines.
//!
//! krasm's engines share a decoder, a validator and the operations in `ops/`,
//! so they agree on any mistake made there. Wasmi shares none of that code. It
//! decodes the bytes krasm decoded, and must accept them, return the same
//! results, trap for the same reasons and leave the same state behind.
//!
//! Wasmi can be wrong too: the specification settles a disagreement.

use super::state::{PAGE_SIZE, State};
use krasm::parser::module::Limits;
use krasm::{RuntimeError, ValidatedModule, Value};
use std::borrow::Cow;
use wasmi::errors::{ErrorKind, InstantiationError};
use wasmi::{
    CompilationMode, Config, Engine, Error, Extern, F32, F64, Instance, Module, Nullable, Store, StoreLimits,
    StoreLimitsBuilder, TrapCode, V128, Val,
};

/// Fuel for instantiation and for each call. Wasmi only runs calls the flat
/// engine completed within its budget, so running out is rare: this allows ten
/// units for each of krasm's.
const FUEL: u64 = 10 * super::BUDGET;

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
        if !module.imports.imports.is_empty() {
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

    /// Panic unless the memory, table or global exported as `name` holds what
    /// it does on the flat engine `after` a call.
    pub fn check_state(&self, name: &str, flat: &State<Value>, after: &str) {
        let export = (self.instance.get_export(&self.store, name)).expect("Wasmi has every export");
        let wasmi = match export {
            Extern::Table(table) => {
                let elements = (0..table.size(&self.store)).map(|index| table.get(&self.store, index));
                State::Table(elements.map(|e| e.expect("the index is in bounds").into()).collect())
            }
            Extern::Memory(memory) => State::Memory(Cow::Borrowed(memory.data(&self.store))),
            Extern::Global(global) => State::Global(global.get(&self.store)),
            Extern::Func(_) => unreachable!("a function holds no state"),
        };
        flat.assert_same("Wasmi", &wasmi, same_value, format_args!("{name} after {after}"));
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
