use crate::{OptimizerStateMapper, RecordState, StatePath};

/// State whose floating tensors can be transformed, including nested and optional components.
/// Implementations visit every tensor exactly once and preserve scalar bookkeeping.
pub trait StateMappable: RecordState + Clone {
    /// Apply a mapper to each tensor leaf while preserving the structure of the state.
    fn map_tensors<M: OptimizerStateMapper>(self, mapper: &mut M) -> Self {
        self.map_tensors_at(mapper, &StatePath::Root)
    }

    /// Visit this component beneath an existing record path, extending it for each field.
    fn map_tensors_at<M: OptimizerStateMapper>(self, mapper: &mut M, path: &StatePath<'_>) -> Self;
}

impl StateMappable for () {
    fn map_tensors_at<M: OptimizerStateMapper>(
        self,
        _mapper: &mut M,
        _path: &StatePath<'_>,
    ) -> Self {
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::momentum::MomentumState;
    use alloc::{vec, vec::Vec};
    use burn::tensor::{Device, Tensor};
    use burn_core as burn;

    #[derive(Clone, RecordState)]
    struct TwinState<const D: usize> {
        pub left: MomentumState<D>,
        pub right: MomentumState<D>,
    }
    impl_optimizer_state!(TwinState { nested { left, right } });

    struct CollectPathsOptimizerStateMapper {
        paths: Vec<Vec<&'static str>>,
    }
    impl OptimizerStateMapper for CollectPathsOptimizerStateMapper {
        fn map<const D: usize>(&mut self, tensor: Tensor<D>, path: &StatePath<'_>) -> Tensor<D> {
            let mut fields: Vec<_> = path.fields_reversed().collect();
            fields.reverse();
            self.paths.push(fields);
            tensor
        }
    }

    #[test]
    fn nested_traversal_distinguishes_repeated_component_instances() {
        let device = Device::default();
        let state = TwinState {
            left: MomentumState::new(Tensor::<1>::zeros([1], &device)),
            right: MomentumState::new(Tensor::<1>::zeros([1], &device)),
        };
        let mut mapper = CollectPathsOptimizerStateMapper { paths: Vec::new() };
        state.map_tensors(&mut mapper);
        assert_eq!(
            mapper.paths,
            vec![vec!["left", "velocity"], vec!["right", "velocity"]]
        );
    }
}
