use burn_ir::UnaryOpIr;
use burn_std::{
    DType,
    quantization::{QuantMode, QuantStore, QuantValue, ScaleDtype, global_scale_dtype},
};

/// The cooperative writer handles contiguous blocks of native signed bytes with f32 scales.
pub(crate) fn block_size(op: &UnaryOpIr, limit: usize) -> Option<usize> {
    let DType::QFloat(scheme) = op.out.dtype else {
        return None;
    };
    if limit == 0
        || op.input.dtype != DType::F32
        || scheme.mode != QuantMode::Symmetric
        || scheme.value != QuantValue::Q8S
        || scheme.store != QuantStore::Native
        || scheme.scale_dtype() != ScaleDtype::F32
        || global_scale_dtype(&scheme).is_some()
    {
        return None;
    }
    let block = scheme.block_size()?.to_dim_vec(op.input.shape.rank());
    let (&last, outer) = block.split_last()?;
    let size = last as usize;
    if outer.iter().any(|&extent| extent != 1) || !size.is_power_of_two() || size > limit {
        return None;
    }
    Some(size)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_ir::{TensorId, TensorIr, TensorStatus};
    use burn_std::{Shape, quantization::QuantScheme};

    #[test]
    fn cooperative_writer_declines_unsupported_schemes() {
        let input = TensorIr {
            id: TensorId::new(0),
            shape: Shape::from([2, 32]),
            dtype: DType::F32,
            status: TensorStatus::ReadWrite,
        };
        let base = QuantScheme::default()
            .with_value(QuantValue::Q8S)
            .with_store(QuantStore::Native);
        let op = |scheme| UnaryOpIr {
            input: input.clone(),
            out: TensorIr {
                id: TensorId::new(1),
                dtype: DType::QFloat(scheme),
                ..input.clone()
            },
        };
        for scheme in [
            base,
            base.per_block([2, 16], ScaleDtype::F32),
            base.per_block([32], ScaleDtype::F16),
            base.per_block([32], ScaleDtype::F32)
                .with_store(QuantStore::PackedU32(0)),
            base.per_block([32], ScaleDtype::F16)
                .per_tensor(ScaleDtype::F32),
        ] {
            assert_eq!(block_size(&op(scheme), 128), None);
        }
        let supported = op(base.per_block([32], ScaleDtype::F32));
        assert_eq!(block_size(&supported, 128), Some(32));
        assert_eq!(block_size(&supported, 16), None);
    }
}
