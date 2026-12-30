#![no_main]

//! Run generated modules on every engine and compare what they do.
//!
//! Most changes to a binary's bytes break it, so `execute_module` spends much
//! of its time on modules that krasm rightly rejects. Here the input is a list
//! of choices instead: `wasm-smith` reads it to decide what goes into a module,
//! tracking types as it goes, so any input makes a valid module. That makes
//! this a test of the validator as well, which must accept every one.

mod differential;

use arbitrary::Unstructured;
use krasm::parser::module::ValueType;
use krasm::parser::{self, reader::Reader};
use krasm::runtime::Value;
use libfuzzer_sys::fuzz_target;
use std::collections::HashMap;
use wasm_smith::{Config, Module};

/// How many function calls and loop iterations a module gets before it traps.
/// Its own trap is one that every engine must reach, unlike the end of an
/// instruction budget, which each engine counts in its own way.
const FUEL: u32 = 1_000;

/// Bytes of input that become arguments.
const ARGUMENTS: usize = 64;

/// WebAssembly 2.0 without the later proposals, and small enough to compare all
/// of a module's state after every call.
fn config(u: &mut Unstructured) -> arbitrary::Result<Config> {
    Ok(Config {
        compact_imports_enabled: false,
        custom_descriptors_enabled: false,
        exceptions_enabled: false,
        extended_const_enabled: false,
        gc_enabled: false,
        memory64_enabled: false,
        relaxed_simd_enabled: false,
        tail_call_enabled: false,
        threads_enabled: false,
        wide_arithmetic_enabled: false,

        // Wasmi runs only modules without imports. In a start function, one
        // engine may run out of call stack before another does, which would
        // look like a disagreement.
        max_imports: 0,
        allow_start_export: false,

        min_funcs: 1,
        max_funcs: 8,
        min_globals: 1,
        min_memories: 1,
        max_memory32_bytes: 16 * 65_536,
        memory_max_size_required: true,
        min_tables: 1,
        max_tables: 3,
        max_table_elements: 100,
        table_max_size_required: true,
        export_everything: true,

        // Random code soon traps, often before it does much. Half of the
        // modules guard whatever could.
        disallow_traps: u.arbitrary()?,
        ..Config::default()
    })
}

/// An argument from the front of `u`, which reads as zeros once it runs out.
fn argument(typ: &ValueType, u: &mut Unstructured) -> arbitrary::Result<Value> {
    Ok(match typ {
        ValueType::I32 => Value::I32(u.arbitrary()?),
        ValueType::I64 => Value::I64(u.arbitrary()?),
        ValueType::F32 => Value::F32(u.arbitrary()?),
        ValueType::F64 => Value::F64(u.arbitrary()?),
        ValueType::V128 => Value::V128(u.arbitrary()?),
        ValueType::FuncRef => Value::FuncRef(None),
        ValueType::ExternRef => Value::ExternRef(None),
    })
}

fuzz_target!(|data: &[u8]| {
    let (arguments, choices) = data.split_at(ARGUMENTS.min(data.len()));
    let mut choices = Unstructured::new(choices);
    let Ok(mut module) = config(&mut choices).and_then(|config| Module::new(config, &mut choices)) else {
        return;
    };
    module
        .ensure_termination(FUEL)
        .expect("every function body is generated");
    let bytes = module.to_bytes();

    let module = parser::parse(&HashMap::new(), "fuzz", &mut Reader::new(bytes.clone()))
        .unwrap_or_else(|error| panic!("krasm rejects a valid module: {error}"));

    let mut arguments = Unstructured::new(arguments);
    differential::compare_engines(&module, &bytes, |params| {
        let arguments = params.iter().map(|typ| argument(typ, &mut arguments));
        arguments
            .collect::<Result<_, _>>()
            .expect("an integer or a float can be any bytes")
    });
});
