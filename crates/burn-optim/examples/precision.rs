//! Compare F32 states, fused blockwise Q8 states, and materialized Q8 updates.
//! Run with `cargo run --release -p burn-optim --example precision --features burn-core/cuda -- fused`.
use burn_core::tensor::{
    Device, Distribution, FloatDType, ProfileOptions, Tensor,
    quantization::{QuantScheme, QuantStore, QuantValue, ScaleDtype},
    read_sync,
};
use burn_optim::{
    AdamWConfig, Optimizer, OptimizerPrecision, OptimizerStateMapper, OptimizerStateStorage,
    StatePath,
};
use std::time::Instant;

#[derive(Clone)]
struct MaterializedStorageMapper {
    scheme: QuantScheme,
}

impl OptimizerStateMapper for MaterializedStorageMapper {
    fn map<const D: usize>(&mut self, tensor: Tensor<D>, _: &StatePath<'_>) -> Tensor<D> {
        // Benchmark the cost of storing float statistics between their update and compression.
        tensor.device().flush().unwrap();
        tensor.quantize_dynamic(&self.scheme)
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mode = args.next().unwrap_or_else(|| "fused".into());
    let elements = args.next().map(|s| s.parse().unwrap()).unwrap_or(1 << 22);
    let steps = args.next().map(|s| s.parse().unwrap()).unwrap_or(64);
    assert!(steps > 0, "steps must be positive");
    let device = Device::default();
    let scheme = QuantScheme::default()
        .with_value(QuantValue::Q8S)
        .with_store(QuantStore::Native)
        .per_block([128], ScaleDtype::F32);
    let precision = OptimizerPrecision {
        compute: FloatDType::F32,
        master_weights: false,
        state: OptimizerStateStorage::Quantized(scheme),
    };
    let adamw = AdamWConfig::new().build();
    match mode.as_str() {
        "float" => benchmark(
            OptimizerPrecision {
                state: OptimizerStateStorage::Float(FloatDType::F32),
                ..precision
            }
            .wrap(adamw),
            &device,
            elements,
            steps,
        ),
        "fused" => benchmark(precision.wrap(adamw), &device, elements, steps),
        "materialized" => benchmark(
            precision.wrap_with_storage(adamw, MaterializedStorageMapper { scheme }),
            &device,
            elements,
            steps,
        ),
        _ => panic!("mode must be float, fused, or materialized"),
    }
}

fn benchmark<O: Optimizer>(optimizer: O, device: &Device, elements: usize, steps: usize) {
    let mut parameter = Tensor::<1>::ones([elements], device);
    let gradient = Tensor::<1>::random([elements], Distribution::Uniform(-0.1, 0.1), device);
    let mut state = None;
    for _ in 0..16 {
        (parameter, state) = optimizer.step(0.001, parameter, gradient.clone(), state);
        device.flush().unwrap();
    }
    device.sync().unwrap();
    let start = Instant::now();
    let ((parameter, state), duration) = device
        .profile_with(ProfileOptions::default().flush(), move || {
            for _ in 0..steps {
                (parameter, state) = optimizer.step(0.001, parameter, gradient.clone(), state);
                // Keep the graph bounded to one update, as in a training iteration.
                device.flush().unwrap();
            }
            (parameter, state)
        })
        .unwrap();
    let timing_method = duration.timing_method();
    let device_elapsed = read_sync(duration.resolve())
        .expect("updates launch kernels")
        .duration();
    device.sync().unwrap();
    println!(
        "elements={elements}, steps={steps}, {timing_method}={:.3} ms/update, wall={:.3} ms/update",
        device_elapsed.as_secs_f64() * 1e3 / steps as f64,
        start.elapsed().as_secs_f64() * 1e3 / steps as f64
    );
    println!(
        "live allocator usage: {:?}",
        device.measure_memory().map(|report| report.usage)
    );
    std::hint::black_box((parameter, state));
}
