//! Memory operations for WebAssembly
//!
//! This module provides implementations of memory load and store operations
//! as specified in the WebAssembly specification section 4.4.7 (Memory Instructions).

use super::*;

// ============================================================================
// Helper Functions
// ============================================================================

/// Copy data from a byte slice into memory
/// This is used by both memory.init and data section initialization
pub fn copy_to_memory(memory: &mut Memory, dest_addr: u32, data: &[u8]) -> Result<(), RuntimeError> {
    // Write data to memory with bounds checking
    for (i, &byte) in data.iter().enumerate() {
        memory.write_u8(dest_addr + i as u32, byte)?;
    }
    Ok(())
}

/// Compute the effective address for a memory load/store: base + memarg.offset.
///
/// Returns an error if the sum overflows or exceeds the 32-bit address space.
#[inline]
fn effective_address(base: i32, memarg: &MemArg) -> Result<u32, Trap> {
    u32::try_from(base as u32 as u64 + memarg.offset as u64).map_err(|_| Trap::MemoryOutOfBounds)
}

/// Check that addr + length falls within memory bounds.
///
/// WebAssembly bulk memory operations require this even when length is zero.
#[inline]
fn check_memory_bounds(memory: &Memory, addr: u32, length: u32) -> Result<(), Trap> {
    let mem_size = memory.size() as u64 * 65536;
    if addr as u64 + length as u64 > mem_size {
        return Err(Trap::MemoryOutOfBounds);
    }
    Ok(())
}

// ============================================================================
// Memory Load Operations (spec section 4.4.7.1)
// ============================================================================

/// i32.load - Load 32-bit integer from memory
/// spec: 4.4.7.1
/// [i32] → [i32]
pub fn i32_load(memory: &Memory, addr: i32, memarg: &MemArg) -> Result<i32, Trap> {
    let ea = effective_address(addr, memarg)?;

    memory.read_i32(ea)
}

/// i32.load8_s - Load 8-bit signed integer and sign-extend to 32-bit
/// spec: 4.4.7.1
/// [i32] → [i32]
pub fn i32_load8_s(memory: &Memory, addr: i32, memarg: &MemArg) -> Result<i32, Trap> {
    let ea = effective_address(addr, memarg)?;

    let value = memory.read_i8(ea)?;
    Ok(value as i32)
}

/// i32.load8_u - Load 8-bit unsigned integer and zero-extend to 32-bit
/// spec: 4.4.7.1
/// [i32] → [i32]
pub fn i32_load8_u(memory: &Memory, addr: i32, memarg: &MemArg) -> Result<i32, Trap> {
    let ea = effective_address(addr, memarg)?;

    let value = memory.read_u8(ea)?;
    Ok(value as i32)
}

/// i32.load16_s - Load 16-bit signed integer and sign-extend to 32-bit
/// spec: 4.4.7.1
/// [i32] → [i32]
pub fn i32_load16_s(memory: &Memory, addr: i32, memarg: &MemArg) -> Result<i32, Trap> {
    let ea = effective_address(addr, memarg)?;

    let value = memory.read_i16(ea)?;
    Ok(value as i32)
}

/// i32.load16_u - Load 16-bit unsigned integer and zero-extend to 32-bit
/// spec: 4.4.7.1
/// [i32] → [i32]
pub fn i32_load16_u(memory: &Memory, addr: i32, memarg: &MemArg) -> Result<i32, Trap> {
    let ea = effective_address(addr, memarg)?;

    let value = memory.read_u16(ea)?;
    Ok(value as i32)
}

/// i64.load - Load 64-bit integer from memory
/// spec: 4.4.7.1
/// [i32] → [i64]
pub fn i64_load(memory: &Memory, addr: i32, memarg: &MemArg) -> Result<i64, Trap> {
    let ea = effective_address(addr, memarg)?;

    memory.read_i64(ea)
}

/// i64.load8_s - Load 8-bit signed integer and sign-extend to 64-bit
/// spec: 4.4.7.1
/// [i32] → [i64]
pub fn i64_load8_s(memory: &Memory, addr: i32, memarg: &MemArg) -> Result<i64, Trap> {
    let ea = effective_address(addr, memarg)?;

    let value = memory.read_i8(ea)?;
    Ok(value as i64)
}

/// i64.load8_u - Load 8-bit unsigned integer and zero-extend to 64-bit
/// spec: 4.4.7.1
/// [i32] → [i64]
pub fn i64_load8_u(memory: &Memory, addr: i32, memarg: &MemArg) -> Result<i64, Trap> {
    let ea = effective_address(addr, memarg)?;

    let value = memory.read_u8(ea)?;
    Ok(value as i64)
}

/// i64.load16_s - Load 16-bit signed integer and sign-extend to 64-bit
/// spec: 4.4.7.1
/// [i32] → [i64]
pub fn i64_load16_s(memory: &Memory, addr: i32, memarg: &MemArg) -> Result<i64, Trap> {
    let ea = effective_address(addr, memarg)?;

    let value = memory.read_i16(ea)?;
    Ok(value as i64)
}

/// i64.load16_u - Load 16-bit unsigned integer and zero-extend to 64-bit
/// spec: 4.4.7.1
/// [i32] → [i64]
pub fn i64_load16_u(memory: &Memory, addr: i32, memarg: &MemArg) -> Result<i64, Trap> {
    let ea = effective_address(addr, memarg)?;

    let value = memory.read_u16(ea)?;
    Ok(value as i64)
}

/// i64.load32_s - Load 32-bit signed integer and sign-extend to 64-bit
/// spec: 4.4.7.1
/// [i32] → [i64]
pub fn i64_load32_s(memory: &Memory, addr: i32, memarg: &MemArg) -> Result<i64, Trap> {
    let ea = effective_address(addr, memarg)?;

    let value = memory.read_i32(ea)?;
    Ok(value as i64)
}

/// i64.load32_u - Load 32-bit unsigned integer and zero-extend to 64-bit
/// spec: 4.4.7.1
/// [i32] → [i64]
pub fn i64_load32_u(memory: &Memory, addr: i32, memarg: &MemArg) -> Result<i64, Trap> {
    let ea = effective_address(addr, memarg)?;

    let value = memory.read_u32(ea)?;
    Ok(value as i64)
}

/// f32.load - Load 32-bit float from memory
/// spec: 4.4.7.1
/// [i32] → [f32]
pub fn f32_load(memory: &Memory, addr: i32, memarg: &MemArg) -> Result<f32, Trap> {
    let ea = effective_address(addr, memarg)?;

    memory.read_f32(ea)
}

/// f64.load - Load 64-bit float from memory
/// spec: 4.4.7.1
/// [i32] → [f64]
pub fn f64_load(memory: &Memory, addr: i32, memarg: &MemArg) -> Result<f64, Trap> {
    let ea = effective_address(addr, memarg)?;

    memory.read_f64(ea)
}

// ============================================================================
// Memory Store Operations (spec section 4.4.7.6)
// ============================================================================

/// i32.store - Store 32-bit integer to memory
/// spec: 4.4.7.6
/// [i32, i32] → []
pub fn i32_store(memory: &mut Memory, addr: i32, value: i32, memarg: &MemArg) -> Result<(), Trap> {
    let ea = effective_address(addr, memarg)?;

    memory.write_i32(ea, value)?;
    Ok(())
}

/// i32.store8 - Store 32-bit integer as 8-bit value
/// spec: 4.4.7.6
/// [i32, i32] → []
pub fn i32_store8(memory: &mut Memory, addr: i32, value: i32, memarg: &MemArg) -> Result<(), Trap> {
    let ea = effective_address(addr, memarg)?;

    memory.write_u8(ea, value as u8)?;
    Ok(())
}

/// i32.store16 - Store 32-bit integer as 16-bit value
/// spec: 4.4.7.6
/// [i32, i32] → []
pub fn i32_store16(memory: &mut Memory, addr: i32, value: i32, memarg: &MemArg) -> Result<(), Trap> {
    let ea = effective_address(addr, memarg)?;

    memory.write_u16(ea, value as u16)?;
    Ok(())
}

/// i64.store - Store 64-bit integer to memory
/// spec: 4.4.7.6
/// [i32, i64] → []
pub fn i64_store(memory: &mut Memory, addr: i32, value: i64, memarg: &MemArg) -> Result<(), Trap> {
    let ea = effective_address(addr, memarg)?;

    memory.write_i64(ea, value)?;
    Ok(())
}

/// i64.store8 - Store 64-bit integer as 8-bit value
/// spec: 4.4.7.6
/// [i32, i64] → []
pub fn i64_store8(memory: &mut Memory, addr: i32, value: i64, memarg: &MemArg) -> Result<(), Trap> {
    let ea = effective_address(addr, memarg)?;

    memory.write_u8(ea, value as u8)?;
    Ok(())
}

/// i64.store16 - Store 64-bit integer as 16-bit value
/// spec: 4.4.7.6
/// [i32, i64] → []
pub fn i64_store16(memory: &mut Memory, addr: i32, value: i64, memarg: &MemArg) -> Result<(), Trap> {
    let ea = effective_address(addr, memarg)?;

    memory.write_u16(ea, value as u16)?;
    Ok(())
}

/// i64.store32 - Store 64-bit integer as 32-bit value
/// spec: 4.4.7.6
/// [i32, i64] → []
pub fn i64_store32(memory: &mut Memory, addr: i32, value: i64, memarg: &MemArg) -> Result<(), Trap> {
    let ea = effective_address(addr, memarg)?;

    memory.write_u32(ea, value as u32)?;
    Ok(())
}

/// f32.store - Store 32-bit float to memory
/// spec: 4.4.7.6
/// [i32, f32] → []
pub fn f32_store(memory: &mut Memory, addr: i32, value: f32, memarg: &MemArg) -> Result<(), Trap> {
    let ea = effective_address(addr, memarg)?;

    memory.write_f32(ea, value)?;
    Ok(())
}

/// f64.store - Store 64-bit float to memory
/// spec: 4.4.7.6
/// [i32, f64] → []
pub fn f64_store(memory: &mut Memory, addr: i32, value: f64, memarg: &MemArg) -> Result<(), Trap> {
    let ea = effective_address(addr, memarg)?;

    memory.write_f64(ea, value)?;
    Ok(())
}

// ============================================================================
// Memory Size Operations (spec section 4.4.7.8, 4.4.7.9)
// ============================================================================

/// memory.size - Get memory size in pages
/// spec: 4.4.7.8
/// [] → [i32]
pub fn memory_size(memory: &Memory) -> i32 {
    memory.size() as i32
}

/// memory.grow - Grow memory by delta pages
/// spec: 4.4.7.9
/// [i32] → [i32]
///
/// Returns the previous size in pages, or -1 if the operation fails
pub fn memory_grow(memory: &mut Memory, delta: i32) -> i32 {
    if delta < 0 {
        return -1;
    }
    memory.grow(delta as u32)
}

// Bulk Memory Operations
// These are part of the bulk memory operations proposal which is now standard

/// memory.init - Initialise memory from a data segment
/// spec: 4.4.7.12
/// [i32 i32 i32] → []
///
/// Copies length bytes from data segment at src_offset to memory at dest_addr
pub fn memory_init(
    memory: &mut Memory,
    dest_addr: i32,
    src_offset: i32,
    length: i32,
    data_idx: u32,
    data_segments: &[crate::parser::module::Data],
    dropped_data: &std::collections::HashSet<u32>,
) -> Result<(), RuntimeError> {
    let (dest_addr, src_offset, length) = (dest_addr as u32, src_offset as u32, length as u32);

    // A dropped segment acts as an empty segment
    let effective_len = if dropped_data.contains(&data_idx) {
        0
    } else {
        let data_segment = data_segments
            .get(data_idx as usize)
            .ok_or_else(|| RuntimeError::MemoryError(format!("invalid data segment index: {}", data_idx)))?;
        data_segment.init.len()
    };

    // Check bounds in data segment
    let src_end = (src_offset as usize)
        .checked_add(length as usize)
        .ok_or_else(|| RuntimeError::MemoryError("source range overflow in memory.init".to_string()))?;

    if src_end > effective_len {
        return Err(RuntimeError::MemoryError("out of bounds memory access".to_string()));
    }

    check_memory_bounds(memory, dest_addr, length)?;

    let data_segment = &data_segments[data_idx as usize];
    let src_data = &data_segment.init[src_offset as usize..src_end];
    copy_to_memory(memory, dest_addr, src_data)?;

    Ok(())
}

/// memory.copy - Copy memory within the same memory
/// spec: 4.4.7.11
/// [i32 i32 i32] → []
///
/// Copies length bytes from src_addr to dest_addr
pub fn memory_copy(memory: &mut Memory, dest_addr: i32, src_addr: i32, length: i32) -> Result<(), Trap> {
    let length = length as u32;
    let src_addr = src_addr as u32;
    let dest_addr = dest_addr as u32;
    check_memory_bounds(memory, src_addr, length)?;
    check_memory_bounds(memory, dest_addr, length)?;

    if length == 0 {
        return Ok(());
    }

    // Buffer the source bytes before writing — src and dest may overlap within
    // the same memory, so an in-place copy could corrupt unread source bytes.
    let mut bytes = Vec::with_capacity(length as usize);
    for i in 0..length {
        bytes.push(memory.read_u8(src_addr + i)?);
    }

    // Write bytes to destination
    for (i, byte) in bytes.iter().enumerate() {
        memory.write_u8(dest_addr + i as u32, *byte)?;
    }
    Ok(())
}

/// memory.fill - Fill memory with a byte value
/// spec: 4.4.7.10
/// [i32 i32 i32] → []
///
/// Fills length bytes at dest_addr with value
pub fn memory_fill(memory: &mut Memory, dest_addr: i32, value: i32, length: i32) -> Result<(), Trap> {
    let length = length as u32;
    let dest_addr = dest_addr as u32;
    check_memory_bounds(memory, dest_addr, length)?;

    // Value is treated as a byte (truncated to u8)
    let byte_value = (value & 0xFF) as u8;

    // Fill the memory
    for i in 0..length {
        memory.write_u8(dest_addr + i, byte_value)?;
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::approx_constant)] // 3.14 etc. are arbitrary test floats, not stand-ins for consts
mod tests {
    use crate::parser::instruction::{InstructionKind, MemArg};
    use crate::parser::module::ValueType;
    use crate::runtime::Value;
    use crate::runtime::memory::PAGE_SIZE;
    use crate::runtime::test_utils::test::ExecutorTest;
    // Allow shorthand names for instruction kinds in tests
    use InstructionKind::*;

    #[test]
    fn memory_instructions_need_a_memory() {
        let memarg = MemArg { offset: 0, align: 2 };
        ExecutorTest::new()
            .inst(MemorySize)
            .returns(vec![ValueType::I32])
            .expect_invalid("unknown memory");
        ExecutorTest::new()
            .inst(I32Const { value: 1 })
            .inst(MemoryGrow)
            .returns(vec![ValueType::I32])
            .expect_invalid("unknown memory");
        ExecutorTest::new()
            .inst(I32Const { value: 0 })
            .inst(I32Load { memarg })
            .returns(vec![ValueType::I32])
            .expect_invalid("unknown memory");
        ExecutorTest::new()
            .inst(I32Const { value: 0 })
            .inst(I32Const { value: 42 })
            .inst(I32Store { memarg })
            .expect_invalid("unknown memory");
    }

    #[test]
    fn memory_size_initial() {
        ExecutorTest::new()
            .with_memory()
            .inst(MemorySize)
            .returns(vec![ValueType::I32])
            .expect_stack(vec![Value::I32(1)]);
    }

    #[test]
    fn memory_grow_success() {
        ExecutorTest::new()
            .with_memory_limits(1, Some(10))
            .inst(I32Const { value: 2 })
            .inst(MemoryGrow) // the old size
            .inst(MemorySize)
            .returns(vec![ValueType::I32; 2])
            .expect_stack(vec![Value::I32(1), Value::I32(3)]);
    }

    #[test]
    fn memory_grow_failure_max() {
        ExecutorTest::new()
            .with_memory_limits(1, Some(2))
            .inst(I32Const { value: 5 })
            .inst(MemoryGrow)
            .returns(vec![ValueType::I32])
            .expect_stack(vec![Value::I32(-1)]);
    }

    #[test]
    fn memory_grow_negative() {
        ExecutorTest::new()
            .with_memory()
            .inst(I32Const { value: -1 })
            .inst(MemoryGrow)
            .returns(vec![ValueType::I32])
            .expect_stack(vec![Value::I32(-1)]);
    }

    #[test]
    fn memory_grow_zero() {
        ExecutorTest::new()
            .with_memory_limits(2, None)
            .inst(I32Const { value: 0 })
            .inst(MemoryGrow)
            .returns(vec![ValueType::I32])
            .expect_stack(vec![Value::I32(2)]);
    }

    #[test]
    fn memory_operations_sequence() {
        ExecutorTest::new()
            .with_memory_limits(1, Some(5))
            .inst(MemorySize)
            .inst(I32Const { value: 1 })
            .inst(MemoryGrow)
            .inst(I32Const { value: 2 })
            .inst(MemoryGrow)
            .inst(MemorySize)
            .inst(I32Const { value: 2 })
            .inst(MemoryGrow)
            .returns(vec![ValueType::I32; 5])
            .expect_stack(vec![
                Value::I32(1),  // Initial size
                Value::I32(1),  // Old size after first grow
                Value::I32(2),  // Old size after second grow
                Value::I32(4),  // Final size
                Value::I32(-1), // Failed grow
            ]);
    }

    #[test]
    fn i32_load_basic() {
        let memarg = MemArg { offset: 0, align: 2 };
        ExecutorTest::new()
            .with_memory()
            .inst(I32Const { value: 100 }) // address
            .inst(I32Const { value: 42 }) // value
            .inst(I32Store { memarg })
            .inst(I32Const { value: 100 })
            .inst(I32Load { memarg })
            .returns(vec![ValueType::I32])
            .expect_stack(vec![Value::I32(42)]);
    }

    #[test]
    fn i32_load_with_offset() {
        ExecutorTest::new()
            .with_memory()
            .inst(I32Const { value: 100 })
            .inst(I32Const { value: 0x12345678 })
            .inst(I32Store {
                memarg: MemArg { offset: 0, align: 2 },
            })
            .inst(I32Const { value: 90 })
            .inst(I32Load {
                memarg: MemArg { offset: 10, align: 2 },
            })
            .returns(vec![ValueType::I32])
            .expect_stack(vec![Value::I32(0x12345678)]);
    }

    #[test]
    fn i32_store_multiple() {
        let memarg = MemArg { offset: 0, align: 2 };
        ExecutorTest::new()
            .with_memory()
            .inst(I32Const { value: 0 })
            .inst(I32Const { value: 100 })
            .inst(I32Store { memarg })
            .inst(I32Const { value: 4 })
            .inst(I32Const { value: 200 })
            .inst(I32Store { memarg })
            .inst(I32Const { value: 8 })
            .inst(I32Const { value: 300 })
            .inst(I32Store { memarg })
            .inst(I32Const { value: 0 })
            .inst(I32Load { memarg })
            .inst(I32Const { value: 4 })
            .inst(I32Load { memarg })
            .inst(I32Const { value: 8 })
            .inst(I32Load { memarg })
            .returns(vec![ValueType::I32; 3])
            .expect_stack(vec![Value::I32(100), Value::I32(200), Value::I32(300)]);
    }

    /// The last address an i32 fits at, in a memory of one page.
    const LAST_I32: i32 = PAGE_SIZE as i32 - 4;

    #[test]
    fn i32_load_bounds_check() {
        let load = |address| {
            ExecutorTest::new()
                .with_memory()
                .inst(I32Const { value: address })
                .inst(I32Load {
                    memarg: MemArg { offset: 0, align: 2 },
                })
                .returns(vec![ValueType::I32])
        };
        load(LAST_I32).expect_stack(vec![Value::I32(0)]);
        load(LAST_I32 + 1).expect_error("out of bounds");
    }

    #[test]
    fn i32_store_bounds_check() {
        let store = |address| {
            ExecutorTest::new()
                .with_memory()
                .inst(I32Const { value: address })
                .inst(I32Const { value: 42 })
                .inst(I32Store {
                    memarg: MemArg { offset: 0, align: 2 },
                })
        };
        store(LAST_I32).expect_stack(vec![]);
        store(LAST_I32 + 1).expect_error("out of bounds");
    }

    #[test]
    fn i32_load_offset_overflow() {
        // The address and offset add up in 33 bits (spec 4.4.7), past i32::MAX.
        ExecutorTest::new()
            .with_memory()
            .inst(I32Const { value: i32::MAX })
            .inst(I32Load {
                memarg: MemArg { offset: 10, align: 2 },
            })
            .returns(vec![ValueType::I32])
            .expect_error("out of bounds");
    }

    #[test]
    fn i64_load_store() {
        ExecutorTest::new()
            .with_memory()
            .inst(I32Const { value: 8 }) // address
            .inst(I64Const {
                value: 0x123456789ABCDEF0,
            }) // value
            .inst(I64Store {
                memarg: MemArg { offset: 0, align: 3 },
            })
            .inst(I32Const { value: 8 }) // address
            .inst(I64Load {
                memarg: MemArg { offset: 0, align: 3 },
            })
            .returns(vec![ValueType::I64])
            .expect_stack(vec![Value::I64(0x123456789ABCDEF0)]);
    }

    #[test]
    fn f32_load_store() {
        ExecutorTest::new()
            .with_memory()
            .inst(I32Const { value: 16 }) // address
            .inst(F32Const { value: 3.14159 }) // value
            .inst(F32Store {
                memarg: MemArg { offset: 0, align: 2 },
            })
            .inst(I32Const { value: 16 }) // address
            .inst(F32Load {
                memarg: MemArg { offset: 0, align: 2 },
            })
            .returns(vec![ValueType::F32])
            .expect_stack(vec![Value::F32(3.14159)]);
    }

    #[test]
    fn f64_load_store() {
        ExecutorTest::new()
            .with_memory()
            .inst(I32Const { value: 24 }) // address
            .inst(F64Const {
                value: 2.718281828459045,
            }) // value
            .inst(F64Store {
                memarg: MemArg { offset: 0, align: 3 },
            })
            .inst(I32Const { value: 24 }) // address
            .inst(F64Load {
                memarg: MemArg { offset: 0, align: 3 },
            })
            .returns(vec![ValueType::F64])
            .expect_stack(vec![Value::F64(2.718281828459045)]);
    }

    #[test]
    fn i64_load_with_offset() {
        ExecutorTest::new()
            .with_memory()
            .inst(I32Const { value: 0 }) // address
            .inst(I64Const { value: i64::MAX }) // value
            .inst(I64Store {
                memarg: MemArg { offset: 100, align: 3 },
            })
            .inst(I32Const { value: 0 }) // address
            .inst(I64Load {
                memarg: MemArg { offset: 100, align: 3 },
            })
            .returns(vec![ValueType::I64])
            .expect_stack(vec![Value::I64(i64::MAX)]);
    }

    #[test]
    fn f32_store_multiple() {
        ExecutorTest::new()
            .with_memory()
            // Store multiple f32 values
            .inst(I32Const { value: 0 })
            .inst(F32Const { value: 1.0 })
            .inst(F32Store {
                memarg: MemArg { offset: 0, align: 2 },
            })
            .inst(I32Const { value: 4 })
            .inst(F32Const { value: 2.0 })
            .inst(F32Store {
                memarg: MemArg { offset: 0, align: 2 },
            })
            .inst(I32Const { value: 8 })
            .inst(F32Const { value: 3.0 })
            .inst(F32Store {
                memarg: MemArg { offset: 0, align: 2 },
            })
            // Load them back
            .inst(I32Const { value: 0 })
            .inst(F32Load {
                memarg: MemArg { offset: 0, align: 2 },
            })
            .inst(I32Const { value: 4 })
            .inst(F32Load {
                memarg: MemArg { offset: 0, align: 2 },
            })
            .inst(I32Const { value: 8 })
            .inst(F32Load {
                memarg: MemArg { offset: 0, align: 2 },
            })
            .returns(vec![ValueType::F32, ValueType::F32, ValueType::F32])
            .expect_stack(vec![Value::F32(1.0), Value::F32(2.0), Value::F32(3.0)]);
    }

    #[test]
    fn f64_bounds_check() {
        ExecutorTest::new()
            .with_memory()
            .inst(I32Const { value: 65536 - 4 }) // Near end of single page
            .inst(F64Const { value: 1.0 })
            .inst(F64Store {
                memarg: MemArg { offset: 0, align: 3 },
            })
            .expect_error("out of bounds");
    }

    #[test]
    fn i64_no_memory() {
        ExecutorTest::new()
            .inst(I32Const { value: 0 })
            .inst(I64Load {
                memarg: MemArg { offset: 0, align: 3 },
            })
            .expect_invalid("unknown memory");
    }

    #[test]
    fn i32_load8_u() {
        ExecutorTest::new()
            .with_memory()
            .inst(I32Const { value: 0 })
            .inst(I32Const { value: 0xFF }) // 255
            .inst(I32Store8 {
                memarg: MemArg { offset: 0, align: 0 },
            })
            .inst(I32Const { value: 0 })
            .inst(I32Load8U {
                memarg: MemArg { offset: 0, align: 0 },
            })
            .returns(vec![ValueType::I32])
            .expect_stack(vec![Value::I32(255)]);
    }

    #[test]
    fn i32_load8_s() {
        ExecutorTest::new()
            .with_memory()
            .inst(I32Const { value: 0 })
            .inst(I32Const { value: 0xFF }) // -1 when sign-extended
            .inst(I32Store8 {
                memarg: MemArg { offset: 0, align: 0 },
            })
            .inst(I32Const { value: 0 })
            .inst(I32Load8S {
                memarg: MemArg { offset: 0, align: 0 },
            })
            .returns(vec![ValueType::I32])
            .expect_stack(vec![Value::I32(-1)]);
    }

    #[test]
    fn i32_load16_u() {
        ExecutorTest::new()
            .with_memory()
            .inst(I32Const { value: 0 })
            .inst(I32Const { value: 0xFFFF }) // 65535
            .inst(I32Store16 {
                memarg: MemArg { offset: 0, align: 1 },
            })
            .inst(I32Const { value: 0 })
            .inst(I32Load16U {
                memarg: MemArg { offset: 0, align: 1 },
            })
            .returns(vec![ValueType::I32])
            .expect_stack(vec![Value::I32(65535)]);
    }

    #[test]
    fn i32_load16_s() {
        ExecutorTest::new()
            .with_memory()
            .inst(I32Const { value: 0 })
            .inst(I32Const { value: 0xFFFF }) // -1 when sign-extended
            .inst(I32Store16 {
                memarg: MemArg { offset: 0, align: 1 },
            })
            .inst(I32Const { value: 0 })
            .inst(I32Load16S {
                memarg: MemArg { offset: 0, align: 1 },
            })
            .returns(vec![ValueType::I32])
            .expect_stack(vec![Value::I32(-1)]);
    }

    #[test]
    fn i64_load8_u() {
        ExecutorTest::new()
            .with_memory()
            .inst(I32Const { value: 0 })
            .inst(I64Const { value: 0xFF }) // 255
            .inst(I64Store8 {
                memarg: MemArg { offset: 0, align: 0 },
            })
            .inst(I32Const { value: 0 })
            .inst(I64Load8U {
                memarg: MemArg { offset: 0, align: 0 },
            })
            .returns(vec![ValueType::I64])
            .expect_stack(vec![Value::I64(255)]);
    }

    #[test]
    fn i64_load32_s() {
        ExecutorTest::new()
            .with_memory()
            .inst(I32Const { value: 0 })
            .inst(I64Const { value: 0xFFFFFFFF }) // -1 when sign-extended from 32-bit
            .inst(I64Store32 {
                memarg: MemArg { offset: 0, align: 2 },
            })
            .inst(I32Const { value: 0 })
            .inst(I64Load32S {
                memarg: MemArg { offset: 0, align: 2 },
            })
            .returns(vec![ValueType::I64])
            .expect_stack(vec![Value::I64(-1)]);
    }
}
