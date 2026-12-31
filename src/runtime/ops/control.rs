//! Control flow operations for WebAssembly
//!
//! This module provides implementations of control flow operations
//! as specified in the WebAssembly specification section 4.4.8 (Control Instructions).

use super::*;
use crate::parser::structured::BlockEnd;
use crate::runtime::control::LabelStack;

/// Perform the actual branch operation to a target label
/// This is the common implementation used by br, br_if, and br_table
///
/// Steps:
/// 1. Get the target label to determine arity and stack height
/// 2. Pop arity values from the stack (these will be the results/parameters)
/// 3. Restore stack to the label's entry height (removes intermediate values)
/// 4. Push the result values back
/// 5. Return Branch(label_idx) to signal the branch
fn perform_branch(stack: &mut Stack, label_stack: &LabelStack, label_idx: u32) -> Result<BlockEnd, RuntimeError> {
    // Get the target label to determine arity and stack height
    let label = label_stack
        .get(label_idx)
        .ok_or(RuntimeError::InvalidLabel(label_idx))?;

    // Get the arity based on label type
    // For loops: we need to preserve parameters
    // For blocks/ifs: we need to preserve return values
    let arity = label.arity();

    // Pop arity values from stack (these will be the results/parameters)
    let mut values = Vec::with_capacity(arity);
    for _ in 0..arity {
        values.push(stack.pop()?);
    }
    values.reverse(); // Restore original order

    // Restore stack to the label's entry height
    // This removes any intermediate values that were on the stack
    while stack.len() > label.stack_height {
        stack.pop()?;
    }

    // Push the result values back
    for value in values {
        stack.push(value);
    }

    Ok(BlockEnd::Branch(label_idx))
}

/// br l - Unconditional branch
/// spec: 4.4.8
///
/// From the spec:
/// 1. Assert: due to validation, the stack contains at least l + 1 labels.
/// 2. Let L be the l-th label appearing on the stack, starting from the top and counting from zero.
/// 3. Let n be the arity of L.
/// 4. Assert: due to validation, there are at least n values on the top of the stack.
/// 5. Pop the values val^n from the stack.
/// 6. Repeat l + 1 times: pop a label from the stack.
/// 7. Push the values val^n to the stack.
/// 8. Jump to the continuation of L.
pub fn br(stack: &mut Stack, label_stack: &LabelStack, label_idx: u32) -> Result<BlockEnd, RuntimeError> {
    perform_branch(stack, label_stack, label_idx)
}

/// br_if l - Conditional branch
/// spec: 4.4.8
///
/// From the spec:
/// 1. Assert: due to validation, a value of type i32 is on the top of the stack.
/// 2. Pop the value c from the stack.
/// 3. If c is non-zero, then execute the instruction br l.
/// 4. Else, do nothing.
pub fn br_if(stack: &mut Stack, label_stack: &LabelStack, label_idx: u32) -> Result<BlockEnd, RuntimeError> {
    let condition = stack.pop_i32()?;
    if condition != 0 {
        perform_branch(stack, label_stack, label_idx)
    } else {
        Ok(BlockEnd::Normal)
    }
}

/// br_table l* lN - Indirect branch via table
/// spec: 4.4.8
///
/// From the spec:
/// A br_table performs an indirect branch through an operand indexing into
/// a list of labels.
/// 1. Pop i32 index from stack
/// 2. If `index` < len(labels), branch to labels\[index\]
/// 3. Else branch to default
pub fn br_table(
    stack: &mut Stack,
    label_stack: &LabelStack,
    labels: &[u32],
    default: u32,
) -> Result<BlockEnd, RuntimeError> {
    // Pop index from stack
    let index = stack.pop_i32()?;

    // Choose the target label based on index
    let target = if index >= 0 && (index as usize) < labels.len() {
        labels[index as usize]
    } else {
        default
    };

    // Now branch to the target using the common implementation
    perform_branch(stack, label_stack, target)
}

/// return - Return from function
/// spec: 4.4.8
///
/// From the spec:
/// The return instruction is a shortcut for an unconditional branch
/// to the outermost block, which implicitly is the body of the current function.
///
/// The branch unwinds the stack to the function label like any other
/// branch, then BlockEnd::Return propagates up through all nested blocks to
/// exit the function. The function label is the outermost in `label_stack`.
pub fn return_op(stack: &mut Stack, label_stack: &LabelStack) -> Result<BlockEnd, RuntimeError> {
    let function_label = label_stack.len().checked_sub(1).ok_or(RuntimeError::InvalidLabel(0))?;
    perform_branch(stack, label_stack, function_label as u32)?;
    Ok(BlockEnd::Return)
}

/// unreachable - Trap immediately
/// spec: 4.4.8
///
/// From the spec:
/// The unreachable instruction causes an immediate trap.
/// It is typically used to indicate unreachable code.
pub fn unreachable() -> Result<BlockEnd, RuntimeError> {
    Err(RuntimeError::Trap("unreachable instruction executed".to_string()))
}
