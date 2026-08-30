const std = @import("std");
const runtime = @import("runtime");
const augment = @import("augment");

var upload_ptr: usize = 0;
var upload_len: usize = 0;
var model: runtime.FastModel = undefined;
var workspace: runtime.FastModel.Workspace = undefined;
var image: [28][28]u8 = [_][28]u8{[_]u8{0} ** 28} ** 28;
var transformed: augment.Image = [_]f32{0} ** augment.PIXELS;
var probabilities: [runtime.CLASS_COUNT]f32 = [_]f32{0} ** runtime.CLASS_COUNT;
var loaded: bool = false;

fn uploadedSlice() ?[]u8 {
    if (upload_ptr == 0 or upload_len == 0) return null;
    const ptr: [*]u8 = @ptrFromInt(upload_ptr);
    return ptr[0..upload_len];
}

/// Allocate staging memory for the raw .mnz model.
export fn allocate_model_buffer(bytes: u32) usize {
    if (uploadedSlice()) |buffer| std.heap.wasm_allocator.free(buffer);
    upload_ptr = 0;
    upload_len = 0;
    loaded = false;
    if (bytes != runtime.SERIALIZED_MODEL_BYTES) return 0;
    const buffer = std.heap.wasm_allocator.alloc(u8, bytes) catch return 0;
    upload_ptr = @intFromPtr(buffer.ptr);
    upload_len = buffer.len;
    return upload_ptr;
}

/// Validate/load the staged .mnz and release staging memory. 0 means success.
export fn load_model() u32 {
    loaded = false;
    const bytes = uploadedSlice() orelse return 1;
    upload_ptr = 0;
    upload_len = 0;
    defer std.heap.wasm_allocator.free(bytes);
    model.loadBytes(bytes) catch return 2;
    loaded = true;
    return 0;
}

export fn model_loaded() u32 {
    return @intFromBool(loaded);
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
    if (!loaded) return runtime.UNKNOWN_CLASS;
    return model.predictBytes(&workspace, &image, &probabilities);
}

/// Apply one transform from Transform's enum ordinal and predict it.
/// Returns UNKNOWN_CLASS for an invalid transform id or unloaded model.
export fn transform_predict(transform_id: u32, seed_lo: u32, seed_hi: u32) u32 {
    if (!loaded or transform_id >= @typeInfo(augment.Transform).@"enum".fields.len) return runtime.UNKNOWN_CLASS;
    const base = augment.fromBytes(&image);
    const seed = @as(u64, seed_lo) | (@as(u64, seed_hi) << 32);
    transformed = augment.apply(&base, @enumFromInt(transform_id), seed);
    return model.predictFloats(&workspace, &transformed, &probabilities);
}

/// Generate one `augment_digits()` variation and predict it. Variation is mixed
/// into the seed exactly as native benchmarking does.
export fn variation_predict(seed_lo: u32, seed_hi: u32, variation: u32) u32 {
    if (!loaded) return runtime.UNKNOWN_CLASS;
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
export fn serialized_model_bytes() u32 {
    return runtime.SERIALIZED_MODEL_BYTES;
}
export fn transform_count() u32 {
    return @typeInfo(augment.Transform).@"enum".fields.len;
}
