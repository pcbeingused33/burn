use crate::{OptimizerStateMapper, StatePath};
use burn_core::tensor::Tensor;

pub(crate) trait TensorMappable {
    fn map<M: OptimizerStateMapper>(self, mapper: &mut M, path: &StatePath<'_>) -> Self;
}
impl<const D: usize> TensorMappable for Tensor<D> {
    fn map<M: OptimizerStateMapper>(self, mapper: &mut M, path: &StatePath<'_>) -> Self {
        mapper.map(self, path)
    }
}
impl<T: TensorMappable> TensorMappable for Option<T> {
    fn map<M: OptimizerStateMapper>(self, mapper: &mut M, path: &StatePath<'_>) -> Self {
        self.map(|tensor| tensor.map(mapper, path))
    }
}
