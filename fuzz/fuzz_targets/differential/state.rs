//! What a call leaves behind: the contents of memories, tables and globals.
//!
//! A store to the wrong address, or one that a trap should have prevented,
//! doesn't show in a call's results unless the module happens to read it back.
//! A runtime gives access to a module's state by export name alone, so
//! [`missing_exports`] names whatever the module keeps to itself:
//!
//! ```text
//! (module                                  (module
//!   (memory 1)                               (memory 1)
//!   (global $sum (mut i32) ...)              (global $sum (mut i32) ...)
//!   (func (export "add") ...)                (func (export "add") ...)
//!                                            (export "state0 memory 0" (memory 0))
//! )                                          (export "state0 global 0" (global $sum)))
//! ```

use super::rewrite::{write_sized, write_uleb128};
use krasm::parser::module::{Export, ExportIndex};
use krasm::{Module, Store, Value};
use std::borrow::Cow;
use std::collections::HashSet;
use std::fmt::{self, Debug};

/// Bytes in a page of linear memory (spec 4.2.8).
pub const PAGE_SIZE: usize = 65536;

/// An encoded export (spec 5.5.10) for each table, memory and global that has
/// none.
///
/// Engines are compared through their public APIs, which find state only by
/// its export name. A wrong write to anything the module doesn't export would
/// go unseen unless the module read it back, so these exports give the rest a
/// name to be compared by.
pub fn missing_exports(module: &Module) -> Vec<Vec<u8>> {
    let exports = &module.exports.exports;
    let exported: HashSet<(u8, u32)> = (exports.iter())
        .filter_map(|export| kind_and_index(export.index))
        .collect();
    // Export names are unique, so ours start as none of the module's do.
    let prefix = (0..)
        .map(|salt| format!("state{salt} "))
        .find(|prefix| !exports.iter().any(|export| export.name.starts_with(prefix)))
        .expect("the module has finitely many names");

    let tables = module.imports.table_count() + module.table.tables.len();
    let memories = module.imports.memory_count() + module.memory.memory.len();
    let globals = module.imports.global_count() + module.globals.globals.len();
    let mut missing = Vec::new();
    for (kind, name, count) in [
        (TABLE, "table", tables),
        (MEMORY, "memory", memories),
        (GLOBAL, "global", globals),
    ] {
        for index in (0..count).filter(|&index| !exported.contains(&(kind, index as u32))) {
            let mut export = Vec::new();
            write_sized(format!("{prefix}{name} {index}").as_bytes(), &mut export);
            export.push(kind);
            write_uleb128(index, &mut export);
            missing.push(export);
        }
    }
    missing
}

const TABLE: u8 = 1;
const MEMORY: u8 = 2;
const GLOBAL: u8 = 3;

/// How an export is encoded, unless it's a function.
fn kind_and_index(export: ExportIndex) -> Option<(u8, u32)> {
    match export {
        ExportIndex::Function(_) => None,
        ExportIndex::Table(index) => Some((TABLE, index)),
        ExportIndex::Memory(index) => Some((MEMORY, index)),
        ExportIndex::Global(index) => Some((GLOBAL, index)),
    }
}

/// The contents of one export. Each engine has its own type of value, `V`.
pub enum State<'a, V> {
    Table(Vec<V>),
    Memory(Cow<'a, [u8]>),
    Global(V),
}

impl State<'_, Value> {
    /// Read what `export` holds in a krasm instance. `None` for a function.
    pub fn read(store: &Store, instance_id: usize, export: &Export) -> Option<Self> {
        let instance = store.get_instance(instance_id).expect("the instance exists");
        let name = &export.name;
        Some(match export.index {
            ExportIndex::Function(_) => return None,
            ExportIndex::Table(_) => {
                let address = instance.get_table_addr(name).expect("the table is exported");
                let table = store.get_table(address).expect("the table exists");
                let elements = (0..table.size()).map(|index| table.get(index).expect("the index is in bounds"));
                State::Table(elements.collect())
            }
            ExportIndex::Memory(_) => {
                let address = instance.get_memory_addr(name).expect("the memory is exported");
                let memory = store.get_memory(address).expect("the memory exists");
                let bytes = memory.read_bytes(0, memory.size() as usize * PAGE_SIZE);
                State::Memory(Cow::Owned(bytes.expect("the range is the whole memory")))
            }
            ExportIndex::Global(_) => {
                State::Global((store.get_global_export(instance_id, name)).expect("the global is exported"))
            }
        })
    }

    /// Panic unless `engine` holds the same as the flat engine, whose state
    /// this is, going by `same` for values. `what` names the export.
    pub fn assert_same<V: Debug>(
        &self,
        engine: &str,
        other: &State<V>,
        same: fn(&Value, &V) -> bool,
        what: fmt::Arguments,
    ) {
        match (self, other) {
            (State::Table(flat), State::Table(other)) => assert_same_elements(engine, flat, other, same, what),
            // Comparing whole slices is much the quicker way to find them equal.
            (State::Memory(flat), State::Memory(other)) if flat != other => {
                assert_same_elements(engine, flat, other, u8::eq, what);
            }
            (State::Memory(_), State::Memory(_)) => {}
            (State::Global(flat), State::Global(other)) => assert!(
                same(flat, other),
                "engines disagree on {what}: flat {flat:?}, {engine} {other:?}"
            ),
            _ => unreachable!("an export is one kind of thing"),
        }
    }
}

fn assert_same_elements<F: Debug, O: Debug>(
    engine: &str,
    flat: &[F],
    other: &[O],
    same: fn(&F, &O) -> bool,
    what: fmt::Arguments,
) {
    let (f, o) = (flat.len(), other.len());
    assert!(f == o, "engines disagree on the size of {what}: flat {f}, {engine} {o}");
    if let Some(at) = flat.iter().zip(other).position(|(f, o)| !same(f, o)) {
        let (f, o) = (&flat[at], &other[at]);
        panic!("engines disagree on {what}, at {at}: flat {f:?}, {engine} {o:?}");
    }
}
