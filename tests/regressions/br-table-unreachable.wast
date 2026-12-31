;; Every label of a `br_table` checks the same operands (spec 3.3.8). After
;; `unreachable` the stack also supplies any value that it lacks, which must not
;; stand in for one that is there.

;; Both labels take the i64, and neither looks at the i32 beneath it.
(module
  (func (result i64)
    (unreachable) (i32.const 1) (i64.const 2) (br_table 0 0 (i32.const 0)))
)
(module
  (func (result i32 i64)
    (unreachable) (f32.const 0) (i32.const 1) (i64.const 2) (br_table 0 0 0 (i32.const 0)))
)

;; Only the i64 is there: the i32 comes from the unreachable stack.
(module
  (func (result i32 i64)
    (unreachable) (i64.const 2) (br_table 0 0 0 (i32.const 0)))
)

;; With no operand there, labels of different types can both be satisfied.
(module
  (func (result i32)
    (block (result i64) (unreachable) (br_table 0 1 (i32.const 0)))
    (drop) (i32.const 0))
)

;; Label 0 takes the i64, but label 1 needs an i32.
(assert_invalid
  (module
    (func (result i32)
      (block (result i64) (unreachable) (i64.const 2) (br_table 0 1 (i32.const 0)))
      (drop) (i32.const 0))
  )
  "type mismatch"
)
(assert_invalid
  (module
    (func (result i32)
      (block (result i64) (unreachable) (i64.const 2) (br_table 1 0 (i32.const 0)))
      (drop) (i32.const 0))
  )
  "type mismatch"
)
