use burn_core::tensor::{
    Device, FloatDType, Tensor, TensorData,
    quantization::{QuantScheme, QuantStore, QuantValue, ScaleDtype},
};
use burn_optim::{AdamWConfig, Optimizer, OptimizerPrecision, OptimizerStateStorage};

#[test]
fn adamw_uses_fresh_moments_and_decodes_compressed_state_on_the_next_step() {
    let device = Device::default();
    let scheme = QuantScheme::default()
        .with_value(QuantValue::Q8S)
        .with_store(QuantStore::Native)
        .per_block([32], ScaleDtype::F32);
    let optimizer = OptimizerPrecision {
        compute: FloatDType::F32,
        master_weights: false,
        state: OptimizerStateStorage::Quantized(scheme),
    }
    .wrap(
        AdamWConfig::new()
            .with_beta_1(0.75)
            .with_beta_2(0.5)
            .with_epsilon(0.01)
            .with_weight_decay(0.2)
            .build(),
    );
    let mut parameter = Tensor::<1>::ones([96], &device);
    let mut state = None;
    let mut expected = [1.0_f32; 96];
    let mut moment_1 = [0.0_f32; 96];
    let mut moment_2 = [0.0_f32; 96];
    for step in 1..=6 {
        let gradients: Vec<f32> = (0..96)
            .map(|i| match i < 64 {
                true => ((i * 17 + step as usize * 11) % 101) as f32 / 37.0 - 1.1,
                false => 0.0,
            })
            .collect();
        (parameter, state) = optimizer.step(
            0.1,
            parameter,
            Tensor::from_data(TensorData::new(gradients.clone(), [96]), &device),
            state,
        );
        for i in 0..96 {
            moment_1[i] = moment_1[i] * 0.75 + gradients[i] * 0.25;
            moment_2[i] = moment_2[i] * 0.5 + gradients[i] * gradients[i] * 0.5;
            let corrected_1 = moment_1[i] / (1.0 - 0.75_f32.powi(step));
            let corrected_2 = moment_2[i] / (1.0 - 0.5_f32.powi(step));
            expected[i] = expected[i] * 0.98 - 0.1 * corrected_1 / (corrected_2.sqrt() + 0.01);
        }
        for statistic in [&mut moment_1, &mut moment_2] {
            for block in statistic.chunks_mut(32) {
                let scale = block.iter().map(|x| x.abs()).fold(0.0_f32, f32::max) / 127.0;
                if scale == 0.0 {
                    continue;
                }
                for value in block {
                    *value = (*value / scale).round_ties_even() * scale;
                }
            }
        }
    }
    let actual = parameter.into_data().try_to_vec::<f32>().unwrap();
    for (actual, expected) in actual.into_iter().zip(expected) {
        assert!(
            (actual - expected).abs() < 1e-5,
            "actual {actual}, expected {expected}"
        );
    }
}
