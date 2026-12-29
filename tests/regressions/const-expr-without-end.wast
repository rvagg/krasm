;; A constant expression is terminated by `end` (spec 5.4.9). The binary can run
;; out first when the expression is the last thing in the module.

;; (global i32 (i32.const 1)), then the same without its `end`
(module binary
  "\00asm" "\01\00\00\00"
  "\06\06\01\7f\00\41\01\0b"
)
(assert_malformed
  (module binary
    "\00asm" "\01\00\00\00"
    "\06\05\01\7f\00\41\01"
  )
  "unexpected end"
)

;; (global funcref) with no expression at all
(assert_malformed
  (module binary
    "\00asm" "\01\00\00\00"
    "\06\03\01\70\00"
  )
  "unexpected end"
)

;; A passive element segment whose only item is `ref.null func`, then the same
;; without its `end`
(module binary
  "\00asm" "\01\00\00\00"
  "\09\07\01\05\70\01\d0\70\0b"
)
(assert_malformed
  (module binary
    "\00asm" "\01\00\00\00"
    "\09\06\01\05\70\01\d0\70"
  )
  "unexpected end"
)
