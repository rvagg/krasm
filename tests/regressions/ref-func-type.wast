;; `ref.func` produces a `funcref` (spec 3.3.2), so it can't initialise an
;; `externref`.

(module (global funcref (ref.func $f)) (func $f))
(module (elem funcref (ref.func $f)) (func $f))

(assert_invalid (module (global externref (ref.func $f)) (func $f)) "type mismatch")
(assert_invalid (module (elem externref (ref.func $f)) (func $f)) "type mismatch")
(assert_invalid
  (module (table 1 externref) (elem (i32.const 0) externref (ref.func $f)) (func $f))
  "type mismatch"
)
