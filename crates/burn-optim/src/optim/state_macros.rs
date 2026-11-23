// Extend record paths at each nesting boundary; component Rust names never enter the API.
macro_rules! impl_optimizer_state {
    ($name:ident {
        $(tensors { $($field:ident),* $(,)? })?
        $(nested { $($nested:ident),* $(,)? })?
        $(optional { $($optional:ident),* $(,)? })?
    }) => {
        impl<const D: usize> crate::StateMappable for $name<D> {
            fn map_tensors_at<M: crate::OptimizerStateMapper>(mut self, mapper: &mut M, path: &crate::StatePath<'_>) -> Self {
                $($(
                    self.$field = crate::optim::precision::TensorMappable::map(
                        self.$field, mapper, &path.field(stringify!($field)),
                    );
                )*)?
                $($(
                    self.$nested = crate::StateMappable::map_tensors_at(self.$nested, mapper, &path.field(stringify!($nested)));
                )*)?
                $($(
                    self.$optional = self.$optional.map(|state|
                        crate::StateMappable::map_tensors_at(state, mapper, &path.field(stringify!($optional)))
                    );
                )*)?
                self
            }
        }
    };
}
