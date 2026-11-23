use super::optimization::ElemwiseOptimization;
use crate::{
    engine::{
        fuser::TraceOperationFuser,
        settings::{FuseSettings, RefLayoutSetting, VectorizationSetting},
    },
    optim::CubeOptimization,
};
use burn_fusion::OperationFuser;
use burn_std::Shape;
use cubecl::{
    features::TypeUsage,
    ir::{ElemType, IntKind},
};

/// Fuses element wise operations.
#[derive(Clone)]
pub struct ElementWiseFuser {
    fuser: TraceOperationFuser,
    device: cubecl::Device,
    quantization_block_limit: usize,
    quantization_shared_memory_limit: usize,
}

impl ElementWiseFuser {
    pub fn shape_id(&self) -> Shape {
        self.fuser.current_output_shape.clone()
    }

    pub fn new(device: cubecl::Device) -> Self {
        let client = device.client();
        let props = client.properties();
        let quantization_block_limit = match props
            .type_usage(ElemType::Int(IntKind::I8))
            .is_superset(TypeUsage::Buffer | TypeUsage::Conversion)
        {
            true => props
                .hardware
                .max_units_per_cube
                .min(props.hardware.max_cube_dim.0) as usize,
            false => 0,
        };
        Self {
            fuser: TraceOperationFuser::new(props.hardware.max_bindings, Self::settings()),
            device,
            quantization_block_limit,
            quantization_shared_memory_limit: props.hardware.max_shared_memory_size,
        }
    }
}

impl OperationFuser<CubeOptimization> for ElementWiseFuser {
    fn fuse(&mut self, operation: &burn_ir::OperationIr) {
        if let burn_ir::OperationIr::Float(_, burn_ir::FloatOperationIr::QuantizeDynamic(desc)) =
            operation
        {
            self.enable_quantization(desc);
        }
        self.fuser.fuse(operation);
    }

    fn finish(&mut self) -> CubeOptimization {
        let trace = self.fuser.finish();
        CubeOptimization::new(ElemwiseOptimization::new(
            trace,
            self.device.client(),
            self.device.clone(),
            self.len(),
        ))
    }
    fn reset(&mut self) {
        self.fuser.settings = Self::settings();
        self.fuser.reset();
    }
    fn status(&self) -> burn_fusion::FuserStatus {
        self.fuser.status()
    }
    fn properties(&self) -> burn_fusion::FuserProperties {
        self.fuser.properties()
    }
    fn len(&self) -> usize {
        self.fuser.len()
    }
    fn clone_dyn(&self) -> Box<dyn OperationFuser<CubeOptimization>> {
        Box::new(self.clone())
    }
}

impl ElementWiseFuser {
    fn settings() -> FuseSettings {
        FuseSettings {
            broadcast: true,
            output_shape_updates: true,
            inplace: true,
            vectorization: VectorizationSetting::Activated,
            ref_layout: RefLayoutSetting::Any,
            choose_output_layout: true,
        }
    }

    fn enable_quantization(&mut self, op: &burn_ir::UnaryOpIr) {
        if matches!(self.fuser.status(), burn_fusion::FuserStatus::Closed) {
            return;
        }
        if crate::engine::quantization::block_size(op, self.quantization_block_limit).is_none() {
            return;
        }
        self.fuser.enable_quantization(
            self.quantization_block_limit,
            self.quantization_shared_memory_limit,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CubeFusionHandle, engine::trace::RegisterTensor};
    use burn_fusion::stream::Context;
    use burn_ir::{BinaryOpIr, NumericOperationIr, TensorId, TensorIr, TensorStatus, UnaryOpIr};
    use burn_ir::{FloatOperationIr, OperationIr};
    use burn_std::{
        DType, Shape, TensorData,
        quantization::{QuantScheme, QuantStore, QuantValue, ScaleDtype},
    };

    #[test]
    fn producers_write_two_compressed_states_without_float_state_buffers() {
        let device = cubecl::test_device();
        let client = device.client();
        let shape = Shape::from([3, 32]);
        let scheme = QuantScheme::default()
            .with_value(QuantValue::Q8S)
            .with_store(QuantStore::Native)
            .per_block([32], ScaleDtype::F32);
        let tensor = |id, dtype| TensorIr {
            id: TensorId::new(id),
            shape: shape.clone(),
            dtype,
            status: TensorStatus::ReadWrite,
        };
        let a = tensor(0, DType::F32);
        let b = tensor(1, DType::F32);
        let m = tensor(2, DType::F32);
        let v = tensor(3, DType::F32);
        let mut w = tensor(4, DType::F32);
        w.status = TensorStatus::NotInit;
        let qm = tensor(5, DType::QFloat(scheme));
        let qv = tensor(6, DType::QFloat(scheme));
        let operations = [
            OperationIr::NumericFloat(
                DType::F32,
                NumericOperationIr::Add(BinaryOpIr {
                    lhs: a.clone(),
                    rhs: b.clone(),
                    out: m.clone(),
                }),
            ),
            OperationIr::NumericFloat(
                DType::F32,
                NumericOperationIr::Mul(BinaryOpIr {
                    lhs: a.clone(),
                    rhs: b.clone(),
                    out: v.clone(),
                }),
            ),
            OperationIr::NumericFloat(
                DType::F32,
                NumericOperationIr::Add(BinaryOpIr {
                    lhs: m.clone(),
                    rhs: v.clone(),
                    out: w.clone(),
                }),
            ),
            OperationIr::Float(
                DType::F32,
                FloatOperationIr::QuantizeDynamic(UnaryOpIr {
                    input: m.clone(),
                    out: qm.clone(),
                }),
            ),
            OperationIr::Float(
                DType::F32,
                FloatOperationIr::QuantizeDynamic(UnaryOpIr {
                    input: v.clone(),
                    out: qv.clone(),
                }),
            ),
        ];
        let mut fuser = ElementWiseFuser::new(device.clone());
        if fuser.quantization_block_limit < 32 {
            eprintln!("Skipped: device cannot write native Q8S blocks of 32 elements");
            return;
        }
        for operation in &operations {
            fuser.fuse(operation);
        }
        assert_eq!(fuser.len(), operations.len());
        assert!(fuser.properties().ready);
        let trace = fuser.fuser.finish();
        let float_outputs: Vec<_> = trace
            .resources
            .outputs
            .iter()
            .filter_map(RegisterTensor::as_normal_tensor)
            .map(|(ir, _)| ir.id)
            .collect();
        assert_eq!(float_outputs, [w.id]);
        assert_eq!(trace.resources.outputs.len(), 5);
        assert!(trace.resources.buffers.is_empty());
        let av: Vec<f32> = (0..96).map(|i| (i as f32 - 29.0) * 0.13).collect();
        let bv: Vec<f32> = (0..96).map(|i| (i % 7) as f32 * 0.07 - 0.2).collect();
        let mut context = Context {
            tensors: [
                a.clone(),
                b.clone(),
                m,
                v,
                w.clone(),
                qm.clone(),
                qv.clone(),
            ]
            .into_iter()
            .map(|ir| (ir.id, ir))
            .collect(),
            handles: Default::default(),
            scalars: Default::default(),
            shapes_relative2global: [(3, 3), (32, 32)].into_iter().collect(),
            ranges: Vec::new(),
        };
        for (ir, data) in [(&a, &av), (&b, &bv)] {
            let data = TensorData::new(data.clone(), shape.clone());
            context.handles.register_handle(
                ir.id,
                CubeFusionHandle {
                    client: client.clone(),
                    handle: client.create(data.into_bytes()),
                    device: device.clone(),
                    dtype: DType::F32,
                    strides: burn_std::tensor::contiguous_strides(&shape),
                    tiles: None,
                    qparams: None,
                },
            );
        }
        let operation = ElemwiseOptimization::new(trace, client.clone(), device, operations.len());
        operation.execute(&mut context);
        let weights = context.handles.get_handle_ref(&w.id).unwrap();
        let data = client.read_one(weights.handle.clone()).unwrap();
        let actual = TensorData::from_bytes(data, shape.clone(), DType::F32)
            .try_to_vec::<f32>()
            .unwrap();
        let expected_m: Vec<_> = av.iter().zip(&bv).map(|(a, b)| a + b).collect();
        let expected_v: Vec<_> = av.iter().zip(&bv).map(|(a, b)| a * b).collect();
        for (i, actual) in actual.iter().enumerate() {
            assert!((actual - (expected_m[i] + expected_v[i])).abs() < 1e-6);
        }
        for (ir, expected) in [(&qm, expected_m), (&qv, expected_v)] {
            let handle = context.handles.get_handle_ref(&ir.id).unwrap();
            let values = client.read_one(handle.handle.clone()).unwrap();
            let params = &handle.qparams.as_ref().unwrap().scales;
            let mut scales = handle.handle.clone();
            scales.offset_start = Some(params.offset_start as u64);
            scales.offset_end = Some(params.offset_end as u64);
            let scales = TensorData::from_bytes(client.read_one(scales).unwrap(), [3], DType::F32)
                .try_to_vec::<f32>()
                .unwrap();
            for (block, expected) in expected.chunks(32).enumerate() {
                let scale = expected.iter().map(|v| v.abs()).fold(0.0_f32, f32::max) / 127.0;
                assert!((scales[block] - scale).abs() < 1e-7);
                for (lane, value) in expected.iter().enumerate() {
                    assert_eq!(
                        values[block * 32 + lane] as i8,
                        (value / scale).round_ties_even() as i8
                    );
                }
            }
        }
    }
}
