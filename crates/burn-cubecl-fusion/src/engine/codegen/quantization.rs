use super::{
    DynElem, DynSize,
    io::{read, set_polyfill_typed, write},
    ir::{FuseArg, FuseBlockConfig, GlobalArgs, LocalArgs},
};
use cubecl::prelude::*;
use cubek::quantization::scale::GlobalScale;

/// Each cube owns one scale and its values. Statistics remain local until encoding.
#[cube]
pub(crate) fn cube_quantize_dynamic<N: Size>(
    inputs: &GlobalArgs,
    outputs: &mut GlobalArgs,
    locals: &mut LocalArgs,
    pos: usize,
    #[comptime] input: FuseArg,
    #[comptime] values: FuseArg,
    #[comptime] scales: FuseArg,
    #[comptime] block_size: usize,
    #[comptime] config: &FuseBlockConfig,
) {
    let value = read::<f32, N>(inputs, &*outputs, &*locals, pos, input, config);
    let (range_min, range_max) = comptime![burn_std::quantization::QuantValue::Q8S.range()];
    let scale: f32 = cube_max_abs::<N>(value, block_size) * 2.0 / (range_max - range_min);
    let global = GlobalScale::read(ComptimeOption::new_None());
    let scaled = global.at::<f32>(scale).quantize_symmetric::<f32, N>(value);
    let rounded = clamp(
        Vector::round(scaled),
        Vector::new(range_min),
        Vector::new(range_max),
    );
    let quantized = select_many(Vector::new(scale == 0.0), Vector::new(0.0), rounded);
    write::<i8, N>(
        inputs,
        outputs,
        locals,
        pos,
        Vector::cast_from(quantized),
        values,
        config,
    );
    if UNIT_POS == 0 {
        write_contiguous::<f32>(outputs, pos * config.width / block_size, scale, scales);
    }
}

#[cube]
fn cube_max_abs<N: Size>(value: Vector<f32, N>, #[comptime] block_size: usize) -> f32 {
    let units = block_size / N::value().comptime();
    let mut maximum = 0.0_f32;
    #[unroll]
    for lane in 0..N::value() {
        maximum = max_nan(maximum, f32::abs(value.extract(lane)));
    }
    let unit = UNIT_POS as usize;
    let mut maxima = Shared::<[f32]>::new_slice(units);
    maxima[unit] = maximum;
    sync_cube();
    let mut stride = (units / 2).runtime();
    while stride > 0 {
        if unit < stride {
            maxima[unit] = max_nan(maxima[unit], maxima[unit + stride]);
        }
        sync_cube();
        stride /= 2;
    }
    maxima[0]
}

#[cube]
fn write_contiguous<E: Scalar>(
    outputs: &mut GlobalArgs,
    pos: usize,
    value: E,
    #[comptime] output: FuseArg,
) {
    let output_pos = comptime![match output {
        FuseArg::Output(pos, ..) => pos,
        _ => unreachable!(),
    }];
    set_polyfill_typed::<Vector<E, Const<1>>, DynElem, DynSize>();
    outputs.tensors.index_mut(output_pos).tensor[pos] = Vector::cast_from(value);
}
