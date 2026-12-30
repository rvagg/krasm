//! The flat engine runs guests in bounded host stack.
//!
//! Its handlers dispatch by tail call, which the optimiser may compile to a
//! jump or to a call that leaves a frame behind. `cargo test --profile embedder`
//! builds krasm as a dependency is built, where some handlers call. Each guest
//! here runs enough of them to overflow the host stack if their frames were to
//! stay. An overflow aborts the test process.

use krasm::{EngineKind, Store, Value};
use std::thread;

const HOST_STACK: usize = 1 << 20;

/// Call the export `run` with `argument` on a thread with a small stack.
fn run(source: &str, argument: i32) -> Vec<Value> {
    let module = krasm::wat::parse(source).unwrap();
    let guest = move || {
        let mut store = Store::new();
        store.set_engine(EngineKind::Flat);
        let id = store.create_instance(&module, None).unwrap();
        store
            .invoke_export(id, "run", vec![Value::I32(argument)], None)
            .unwrap()
    };
    let thread = thread::Builder::new().stack_size(HOST_STACK).spawn(guest).unwrap();
    thread.join().unwrap()
}

#[test]
fn a_long_loop_runs_in_bounded_host_stack() {
    for body in [
        "(call_indirect (type $nothing) (i32.const 0))",
        "(table.set 0 (i32.const 0) (table.get 0 (i32.const 0)))",
        "(table.fill 0 (i32.const 0) (ref.null func) (i32.const 0))",
        "(local.set $v (i8x16.eq (local.get $v) (local.get $v)))",
        "(local.set $v (i8x16.min_s (local.get $v) (local.get $v)))",
        "(local.set $v (i8x16.add_sat_s (local.get $v) (local.get $v)))",
        "(local.set $v (i8x16.narrow_i16x8_s (local.get $v) (local.get $v)))",
        "(local.set $v (i16x8.q15mulr_sat_s (local.get $v) (local.get $v)))",
        "(local.set $v (f32x4.min (local.get $v) (local.get $v)))",
        "(global.set $g (global.get $g))",
    ] {
        let source = format!(
            "(module
               (type $nothing (func))
               (table 1 funcref)
               (elem (i32.const 0) func $nothing)
               (global $g (mut i32) (i32.const 0))
               (func $nothing)
               (func (export \"run\") (param $n i32) (result i32) (local $i i32) (local $v v128)
                 (loop $again
                   {body}
                   (local.set $i (i32.add (local.get $i) (i32.const 1)))
                   (br_if $again (i32.lt_u (local.get $i) (local.get $n))))
                 (local.get $i)))"
        );
        assert_eq!(run(&source, 100_000), [Value::I32(100_000)], "{body}");
    }
}

#[test]
fn long_code_without_a_branch_runs_in_bounded_host_stack() {
    let body = "(local.set $v (i8x16.eq (local.get $v) (local.get $v)))\n".repeat(50_001);
    let source = format!(
        "(module (func (export \"run\") (param i32) (result i32) (local $v v128)
           {body}
           (i32x4.extract_lane 0 (local.get $v))))"
    );
    assert_eq!(run(&source, 0), [Value::I32(-1)]);
}

#[test]
fn returning_from_deep_recursion_runs_in_bounded_host_stack() {
    // The work follows the recursive call, so it all happens on the way back.
    let source = "(module
        (global $v (mut v128) (v128.const i64x2 0 0))
        (global $returns (mut i32) (i32.const 0))
        (func $down (param $n i32)
          (if (local.get $n) (then (call $down (i32.sub (local.get $n) (i32.const 1)))))
          (global.set $v (i8x16.eq (global.get $v) (global.get $v)))
          (global.set $returns (i32.add (global.get $returns) (i32.const 1))))
        (func (export \"run\") (param $n i32) (result i32)
          (call $down (local.get $n))
          (global.get $returns)))";
    assert_eq!(run(source, 50_000), [Value::I32(50_001)]);
}
