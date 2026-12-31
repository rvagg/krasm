//! Differential execution: run a module's exports on krasm and on Wasmi, and
//! require the same outcome from each.
//!
//! krasm's engine trusts validation and the typed compiler: it executes untagged
//! words and rechecks no types. Wasmi shares none of krasm's code, so agreement on
//! every result and trap is evidence that this trust is earned, and that the
//! decoder and the operations are right (see [`wasmi_engine`]).
//!
//! After instantiation and after each call, every memory, table and global must
//! match too (see [`state`]). Both engines run the module with its NaNs made
//! canonical, so that each result has one right answer (see [`nan`]).
//!
//! With `instruction-profile`, each krasm call is also checked against the
//! budget it should need: exactly the ops the profile counts.

mod nan;
pub mod rewrite;
mod state;
mod wasmi_engine;

use krasm::parser::module::{ExportIndex, ValueType};
use krasm::{RuntimeError, Store, ValidatedModule, Value};
use state::State;
use wasmi_engine::WasmiInstance;

/// Instruction budget per krasm call. Wasmi's fuel counts different units, so
/// comparison stops when krasm exhausts it.
const BUDGET: u64 = 100_000;

/// Invoke every exported function on both engines with `args(params)` and
/// panic on any difference in results, trap kinds or the state left behind.
/// `bytes` is the binary `module` was decoded from; only its limits may have
/// been tightened since.
pub fn compare_engines(module: &ValidatedModule, bytes: &[u8], mut args: impl FnMut(&[ValueType]) -> Vec<Value>) {
    let Some((module, bytes)) = rewrite::prepare(module, bytes) else {
        return;
    };
    let mut store = Store::new();
    let instantiated = store.create_instance(&module, None);
    let mut wasmi = WasmiInstance::new(&module, &bytes, instantiated.as_ref().map(|_| ()));
    let Ok(id) = instantiated else {
        return;
    };
    // The memories, tables and globals that both engines hold after a call.
    // One with several names is compared by each, as an engine could be wrong
    // about what any of them refers to.
    let compare_state = |store: &Store, wasmi: Option<&WasmiInstance>, after: &str| {
        let Some(wasmi) = wasmi else {
            return;
        };
        for export in &module.exports.exports {
            if let Some(krasm) = State::read(store, id, export) {
                wasmi.check_state(&export.name, &krasm, after);
            }
        }
    };
    compare_state(&store, wasmi.as_ref(), "instantiation");
    #[cfg(feature = "instruction-profile")]
    let mut oracle = budget::Oracle::new(&module);

    for export in &module.exports.exports {
        let ExportIndex::Function(func_idx) = export.index else {
            continue;
        };
        let Some(func_type) = module.get_function_type_by_idx(func_idx) else {
            continue;
        };
        let args = args(&func_type.parameters);
        #[cfg(feature = "instruction-profile")]
        let before = budget::executed(&store, id);
        let krasm = store.invoke_export(id, &export.name, args.clone(), Some(BUDGET));
        if exhausted(&krasm) {
            // The call stopped part way, so the state it left has no match.
            return;
        }
        #[cfg(feature = "instruction-profile")]
        oracle.check(
            &export.name,
            args.clone(),
            &krasm,
            budget::executed(&store, id) - before,
        );
        wasmi = wasmi.and_then(|wasmi| wasmi.check(&export.name, &args, &krasm));
        compare_state(&store, wasmi.as_ref(), &export.name);
    }
}

fn exhausted(outcome: &Result<Vec<Value>, RuntimeError>) -> bool {
    matches!(
        outcome,
        Err(RuntimeError::InstructionBudgetExhausted | RuntimeError::CallStackOverflow)
    )
}

#[cfg(feature = "instruction-profile")]
mod budget {
    use krasm::{RuntimeError, Store, ValidatedModule, Value};

    /// Budget the instance has spent: each op's count times its weight.
    pub fn executed(store: &Store, id: usize) -> u64 {
        let instance = store.get_instance(id).expect("instance exists");
        let profile = instance.instruction_profile().expect("the flat engine is profiled");
        (profile.functions.iter())
            .flat_map(|f| f.ops.iter().zip(f.counts))
            .map(|(op, count)| u64::from(op.weight()) * count)
            .sum()
    }

    /// Replays the calls made so far on fresh instances, under exact
    /// budgets, so each replay starts from the state the original call saw.
    pub struct Oracle<'m> {
        module: &'m ValidatedModule,
        calls: Vec<(String, Vec<Value>)>,
    }

    impl<'m> Oracle<'m> {
        pub fn new(module: &'m ValidatedModule) -> Self {
            Oracle {
                module,
                calls: Vec::new(),
            }
        }

        /// The state after the calls so far, with no budget applied.
        fn replay(&self) -> (Store, usize) {
            let mut store = Store::new();
            let id = store.create_instance(self.module, None).expect("instantiated before");
            for (name, args) in &self.calls {
                let _ = store.invoke_export(id, name, args.clone(), None);
            }
            (store, id)
        }

        /// A call that executed `count` ops exhausts under one less: every
        /// charge pays for ops before they run. One that completed also
        /// completes again under exactly `count`.
        pub fn check(&mut self, name: &str, args: Vec<Value>, outcome: &Result<Vec<Value>, RuntimeError>, count: u64) {
            if let Some(short_budget) = count.checked_sub(1) {
                let (mut store, id) = self.replay();
                let short = store.invoke_export(id, name, args.clone(), Some(short_budget));
                assert!(
                    matches!(short, Err(RuntimeError::InstructionBudgetExhausted)),
                    "{name} under {short_budget} gave {short:?}, expected exhaustion"
                );
            }
            if let Ok(expected) = outcome {
                let (mut store, id) = self.replay();
                match store.invoke_export(id, name, args.clone(), Some(count)) {
                    Ok(results) => assert!(
                        results.len() == expected.len() && results.iter().zip(expected).all(|(a, b)| same_value(a, b)),
                        "{name} returned {results:?} under its exact budget {count}, {expected:?} without"
                    ),
                    Err(error) => panic!("{name} failed under its exact budget {count}: {error}"),
                }
            }
            self.calls.push((name.to_string(), args));
        }
    }

    /// Equal values, comparing floats by bits so NaN payloads must match too.
    fn same_value(a: &Value, b: &Value) -> bool {
        match (a, b) {
            (Value::F32(a), Value::F32(b)) => a.to_bits() == b.to_bits(),
            (Value::F64(a), Value::F64(b)) => a.to_bits() == b.to_bits(),
            _ => a == b,
        }
    }
}
