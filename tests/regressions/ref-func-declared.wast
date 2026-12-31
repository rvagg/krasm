;; `ref.func` in a function body may name only a function that also appears
;; outside every body: in an export, a global or an element segment of any mode
;; (spec 3.1.1, 3.3.2). Which function's body it is in doesn't matter.

(module (func $f (export "f") (drop (ref.func $f))))
(module (global funcref (ref.func $f)) (func $f (drop (ref.func $f))))
(module (table 1 funcref) (elem (i32.const 0) $f) (func $f (drop (ref.func $f))))
(module (elem func $f) (func $f (drop (ref.func $f))))
(module (elem declare func $f) (func $f (drop (ref.func $f))))
(module (func $f (export "f")) (func (drop (ref.func $f))))

(assert_invalid
  (module (func $f) (func (drop (ref.func $f))))
  "undeclared function reference"
)
(assert_invalid
  (module (func (drop (ref.func $f))) (func $f))
  "undeclared function reference"
)
(assert_invalid
  (module (start $f) (func $f) (func (drop (ref.func $f))))
  "undeclared function reference"
)
(assert_invalid
  (module (func $f) (func (export "g") (drop (ref.func $f)) (call $f)))
  "undeclared function reference"
)

;; The binary decoder validates as it reads. Function 0 is imported, and the
;; code section's first body is function 1, which is exported.
(module binary
  "\00asm" "\01\00\00\00"
  "\01\04\01\60\00\00"                   ;; type section: [] -> []
  "\02\12\01\08spectest\05print\00\00"    ;; import section: spectest.print
  "\03\02\01\00"                         ;; function section: one function
  "\07\05\01\01f\00\01"                  ;; export section: "f" is function 1
  "\0a\07\01\05\00\d2\01\1a\0b"          ;; code section: ref.func 1, drop
)
(assert_invalid
  (module binary
    "\00asm" "\01\00\00\00"
    "\01\04\01\60\00\00"
    "\02\12\01\08spectest\05print\00\00"
    "\03\02\01\00"
    "\07\05\01\01f\00\01"
    "\0a\07\01\05\00\d2\00\1a\0b"        ;; ref.func 0, drop
  )
  "undeclared function reference"
)
