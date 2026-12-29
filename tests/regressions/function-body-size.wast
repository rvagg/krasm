;; A function's declared size covers its code exactly: a mismatch is malformed
;; (spec 5.5.13). The code can still decode and validate past that size.

;; One function, (func), whose code is two bytes: no locals, then `end`
(module binary
  "\00asm" "\01\00\00\00"
  "\01\04\01\60\00\00"
  "\03\02\01\00"
  "\0a\04\01\02\00\0b"
)

;; Declared as one byte, leaving `end` outside
(assert_malformed
  (module binary
    "\00asm" "\01\00\00\00"
    "\01\04\01\60\00\00"
    "\03\02\01\00"
    "\0a\04\01\01\00\0b"
  )
  "section size mismatch"
)

;; The same mistake in the first of two functions
(assert_malformed
  (module binary
    "\00asm" "\01\00\00\00"
    "\01\04\01\60\00\00"
    "\03\03\02\00\00"
    "\0a\07\02\01\00\0b\02\00\0b"
  )
  "section size mismatch"
)

;; Declared as three bytes, with one to spare
(assert_malformed
  (module binary
    "\00asm" "\01\00\00\00"
    "\01\04\01\60\00\00"
    "\03\02\01\00"
    "\0a\05\01\03\00\0b\0b"
  )
  "unexpected end"
)
