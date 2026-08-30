const runtime = @import("runtime");
const augment = @import("augment");

const embedded_model = @import("embedded_model").bytes;

var model: runtime.FastModel = undefined;
var workspace: runtime.FastModel.Workspace = undefined;
var image: [28][28]u8 = [_][28]u8{[_]u8{0} ** 28} ** 28;
var transformed: augment.Image = [_]f32{0} ** augment.PIXELS;
var probabilities: [runtime.CLASS_COUNT]f32 = [_]f32{0} ** runtime.CLASS_COUNT;
var initialized: bool = false;
var initialization_failed: bool = false;

fn ensureModel() bool {
    if (initialized) return true;
    if (initialization_failed) return false;
    model.loadBytes(embedded_model) catch {
        initialization_failed = true;
        return false;
    };
    initialized = true;
    return true;
}

export fn image_ptr() usize {
    return @intFromPtr(&image);
}
export fn transformed_image_ptr() usize {
    return @intFromPtr(&transformed);
}
export fn probabilities_ptr() usize {
    return @intFromPtr(&probabilities);
}

export fn predict() u32 {
    if (!ensureModel()) return runtime.UNKNOWN_CLASS;
    return model.predictBytes(&workspace, &image, &probabilities);
}

/// Apply one transform from Transform's enum ordinal and predict it.
/// Returns UNKNOWN_CLASS for an invalid transform id or embedded-model initialization failure.
export fn transform_predict(transform_id: u32, seed_lo: u32, seed_hi: u32) u32 {
    if (!ensureModel() or transform_id >= @typeInfo(augment.Transform).@"enum".fields.len) return runtime.UNKNOWN_CLASS;
    const base = augment.fromBytes(&image);
    const seed = @as(u64, seed_lo) | (@as(u64, seed_hi) << 32);
    transformed = augment.apply(&base, @enumFromInt(transform_id), seed);
    return model.predictFloats(&workspace, &transformed, &probabilities);
}

/// Generate one `augment_digits()` variation and predict it. Variation is mixed
/// into the seed exactly as native benchmarking does.
export fn variation_predict(seed_lo: u32, seed_hi: u32, variation: u32) u32 {
    if (!ensureModel()) return runtime.UNKNOWN_CLASS;
    const base = augment.fromBytes(&image);
    const seed = @as(u64, seed_lo) | (@as(u64, seed_hi) << 32);
    transformed = augment.augmentDigits(&base, augment.seedFor(seed, 0, variation));
    return model.predictFloats(&workspace, &transformed, &probabilities);
}

export fn class_count() u32 {
    return runtime.CLASS_COUNT;
}
export fn unknown_class() u32 {
    return runtime.UNKNOWN_CLASS;
}
export fn transform_count() u32 {
    return @typeInfo(augment.Transform).@"enum".fields.len;
}
