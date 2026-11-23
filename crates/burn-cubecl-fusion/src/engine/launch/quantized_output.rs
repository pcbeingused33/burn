use crate::{CubeFusionHandle, QParams};
use burn_ir::TensorIr;
use burn_std::{
    DType, Metadata, Shape,
    quantization::{QParamTensor, params_shape},
};
use cubecl::{
    client::Client,
    server::{MemoryLayoutDescriptor, MemoryLayoutStrategy},
};

pub(crate) struct QuantizedOutput {
    pub tensor: CubeFusionHandle,
    pub scales: CubeFusionHandle,
    pub scales_shape: Shape,
}

impl QuantizedOutput {
    pub fn new(client: &Client, device: &cubecl::Device, tensor: &TensorIr) -> Self {
        let DType::QFloat(scheme) = tensor.dtype else {
            unreachable!()
        };
        let scales_shape = params_shape(&tensor.shape, &scheme);
        let kind = MemoryLayoutStrategy::Contiguous;
        let mut layouts = client
            .empty_tensors(vec![
                MemoryLayoutDescriptor::new(kind, tensor.shape.clone(), size_of::<i8>()),
                MemoryLayoutDescriptor::new(kind, scales_shape.clone(), size_of::<f32>()),
            ])
            .into_iter();
        let values = layouts.next().unwrap();
        let params = layouts.next().unwrap();
        let qparams = QParams {
            scales: QParamTensor {
                offset_start: params.memory.offset_start.unwrap_or(0) as usize,
                offset_end: params.memory.offset_end.unwrap_or(0) as usize,
                metadata: Metadata::new(scales_shape.clone(), params.strides.clone()),
                dtype: DType::F32,
            },
            global: None,
        };
        Self {
            tensor: CubeFusionHandle {
                client: client.clone(),
                handle: values.memory,
                device: device.clone(),
                dtype: tensor.dtype,
                strides: values.strides,
                tiles: None,
                qparams: Some(qparams),
            },
            scales: CubeFusionHandle {
                client: client.clone(),
                handle: params.memory,
                device: device.clone(),
                dtype: DType::F32,
                strides: params.strides,
                tiles: None,
                qparams: None,
            },
            scales_shape,
        }
    }
}
