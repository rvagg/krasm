//! A builder for tests of short instruction sequences.
//!
//! The instructions become the body of a one-function module, which is
//! validated, instantiated in a [`Store`](crate::Store) and called, as an
//! embedder's module would be.

#[cfg(test)]
pub mod test {
    use crate::parser::instruction::{ByteRange, Instruction, InstructionKind};
    use crate::parser::module::{
        Export, ExportIndex, Function, FunctionBody, FunctionType, Limits, Locals, Memory, Module, SectionPosition,
        ValueType,
    };
    use crate::parser::structure_builder::StructureBuilder;
    use crate::runtime::{RuntimeError, Value};
    use crate::{Store, ValidatedModule};

    /// A function under test: its body and results, and the memory of the
    /// module around it.
    pub struct ExecutorTest {
        instructions: Vec<Instruction>,
        return_types: Vec<ValueType>,
        memory: Option<Limits>,
    }

    impl ExecutorTest {
        pub fn new() -> Self {
            ExecutorTest {
                instructions: Vec::new(),
                return_types: Vec::new(),
                memory: None,
            }
        }

        /// Give the module a memory of one page, with no maximum.
        pub fn with_memory(self) -> Self {
            self.with_memory_limits(1, None)
        }

        pub fn with_memory_limits(mut self, min: u32, max: Option<u32>) -> Self {
            self.memory = Some(Limits { min, max });
            self
        }

        pub fn inst(mut self, kind: InstructionKind) -> Self {
            self.instructions.push(make_instruction(kind));
            self
        }

        pub fn returns(mut self, types: Vec<ValueType>) -> Self {
            self.return_types = types;
            self
        }

        fn module(&self) -> Module {
            let mut body = self.instructions.clone();
            body.push(make_instruction(InstructionKind::End));
            let body = StructureBuilder::build_function(&body, 0, self.return_types.clone())
                .expect("Structure building should succeed");

            let mut module = Module::new("test");
            module.types.types.push(FunctionType {
                parameters: vec![],
                return_types: self.return_types.clone(),
            });
            module.functions.functions.push(Function { ftype_index: 0 });
            module.code.code.push(FunctionBody {
                locals: Locals::empty(),
                body,
                position: SectionPosition::new(0, 0),
            });
            module.memory.memory.extend(self.memory.map(|limits| Memory { limits }));
            module.exports.exports.push(Export {
                name: "test".to_string(),
                index: ExportIndex::Function(0),
            });
            module
        }

        fn run(self) -> Result<Vec<Value>, RuntimeError> {
            let module = ValidatedModule::new(self.module()).expect("the function should be valid");
            let mut store = Store::new();
            let id = (store.create_instance(&module, None)).expect("instantiation should succeed");
            store.invoke_export(id, "test", vec![], None)
        }

        /// The call returns `expected`, the values left on the stack.
        pub fn expect_stack(self, expected: Vec<Value>) {
            assert_eq!(self.run().expect("Execution should succeed"), expected);
        }

        /// The call fails with an error containing `message`.
        pub fn expect_error(self, message: &str) {
            assert_contains(&self.run().unwrap_err().to_string(), message);
        }

        /// Validation rejects the function with an error containing `message`.
        pub fn expect_invalid(self, message: &str) {
            assert_contains(&ValidatedModule::new(self.module()).unwrap_err().to_string(), message);
        }
    }

    fn assert_contains(error: &str, message: &str) {
        assert!(
            error.contains(message),
            "expected an error containing '{message}', got: '{error}'"
        );
    }

    fn make_instruction(kind: InstructionKind) -> Instruction {
        Instruction {
            kind,
            position: ByteRange { offset: 0, length: 1 },
            original_bytes: vec![],
        }
    }
}
