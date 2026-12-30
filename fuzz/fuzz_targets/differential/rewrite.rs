//! Edit a module's binary so that its runs can be compared.
//!
//! [`nan`] gives float arithmetic one right answer, and [`state`] exports what
//! a call may leave behind. Those change the code and export sections. The rest
//! is copied byte for byte, as are the instructions and exports the module
//! already has, so each engine still decodes them itself. An edited section's
//! sizes and counts are written afresh, so Wasmi may miss a mistake in how krasm
//! reads the originals.

use super::{nan, state};
use krasm::ValidatedModule;
use krasm::parser::{self, reader::Reader};
use std::borrow::Cow;
use std::collections::HashMap;

/// The magic number and version that start a module (spec 5.5.16).
const HEADER: usize = 8;

const EXPORT_SECTION: u8 = 7;
const CODE_SECTION: u8 = 10;

/// The most exports to give a module. An engine may refuse more than 1,000,000,
/// and krasm finds each by a linear search, after every call.
const MAX_EXPORTS: usize = 1_000;

/// `module` and its `bytes`, ready to compare. `None` if the edits would take it
/// past a limit.
pub fn prepare<'a>(module: &ValidatedModule, bytes: &'a [u8]) -> Option<(ValidatedModule, Cow<'a, [u8]>)> {
    if !nan::has_room(module) {
        return None;
    }
    let code = nan::code_section(module, bytes);
    let exports = state::missing_exports(module);
    if !exports.is_empty() && module.exports.exports.len() + exports.len() > MAX_EXPORTS {
        return None;
    }
    if code.is_none() && exports.is_empty() {
        return Some((module.clone(), Cow::Borrowed(bytes)));
    }

    let mut out = bytes[..HEADER].to_vec();
    for section in sections(bytes) {
        match (section.id, &code) {
            (EXPORT_SECTION, _) if !exports.is_empty() => {
                out.push(section.id);
                write_sized(&extend_vector(section.contents, &exports), &mut out);
            }
            (CODE_SECTION, Some(code)) => {
                out.push(section.id);
                write_sized(code, &mut out);
            }
            _ => out.extend(section.bytes),
        }
    }
    Some((decode(&out, module), Cow::Owned(out)))
}

/// Decode an edited module, with the limits of the `original`: a target may
/// have tightened those that the bytes declare.
fn decode(bytes: &[u8], original: &ValidatedModule) -> ValidatedModule {
    let mut module = parser::parse(&HashMap::new(), "fuzz", &mut Reader::new(bytes.to_vec()))
        .unwrap_or_else(|error| panic!("krasm accepts a module but not its edited copy: {error}"))
        .into_inner()
        .expect("a freshly parsed module is unshared");
    for (memory, original) in module.memory.memory.iter_mut().zip(&original.memory.memory) {
        memory.limits = original.limits;
    }
    for (table, original) in module.table.tables.iter_mut().zip(&original.table.tables) {
        table.limits = original.limits;
    }
    ValidatedModule::new(module).expect("decoder and module validation agree")
}

/// A section: an id, a size and contents (spec 5.5.2).
struct Section<'a> {
    id: u8,
    /// All of it, id and size included.
    bytes: &'a [u8],
    contents: &'a [u8],
}

/// The sections of a module, with an export section whether or not it has one.
fn sections(bytes: &[u8]) -> Vec<Section<'_>> {
    let mut sections = Vec::new();
    let mut rest = &bytes[HEADER..];
    while let Some(&id) = rest.first() {
        let mut contents = &rest[1..];
        let size = read_uleb128(&mut contents);
        let (section, after) = rest.split_at(rest.len() - contents.len() + size);
        sections.push(Section {
            id,
            bytes: section,
            contents: &contents[..size],
        });
        rest = after;
    }
    if !sections.iter().any(|section| section.id == EXPORT_SECTION) {
        // A missing section is an empty one. Every section that must follow
        // it has a higher id, and custom sections, id 0, may go anywhere.
        let follows = sections.iter().position(|section| section.id > EXPORT_SECTION);
        let empty = Section {
            id: EXPORT_SECTION,
            bytes: &[EXPORT_SECTION, 1, 0],
            contents: &[0],
        };
        sections.insert(follows.unwrap_or(sections.len()), empty);
    }
    sections
}

/// Append encoded `items` to a vector, a count and its elements (spec 5.1.3).
fn extend_vector(vector: &[u8], items: &[Vec<u8>]) -> Vec<u8> {
    let mut elements = vector;
    let count = read_uleb128(&mut elements);
    let mut out = Vec::new();
    write_uleb128(count + items.len(), &mut out);
    out.extend(elements);
    out.extend(items.concat());
    out
}

/// Read an unsigned LEB128 integer (spec 5.2.2) that krasm has already
/// accepted, and step past it.
pub fn read_uleb128(bytes: &mut &[u8]) -> usize {
    let length = 1 + bytes.iter().take_while(|&&byte| byte & 0x80 != 0).count();
    let (integer, rest) = bytes.split_at(length);
    *bytes = rest;
    (integer.iter().rev()).fold(0, |value, byte| value << 7 | usize::from(byte & 0x7f))
}

pub fn write_uleb128(mut value: usize, out: &mut Vec<u8>) {
    while value >= 0x80 {
        out.push(value as u8 | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

/// Append `contents` after their size in bytes.
pub fn write_sized(contents: &[u8], out: &mut Vec<u8>) {
    write_uleb128(contents.len(), out);
    out.extend(contents);
}
