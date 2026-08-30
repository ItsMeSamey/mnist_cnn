const runtime = @import("fast_model.zig");
const embedded = @import("embedded_model");

const model = runtime.EmbeddedModel.init(&embedded.bytes) catch |err|
    @compileError("invalid embedded model: " ++ @errorName(err));

var workspace: runtime.FastModel.Workspace = undefined;
var image: [28][28]u8 = [_][28]u8{[_]u8{0} ** 28} ** 28;
var probabilities: [runtime.CLASS_COUNT]f32 = [_]f32{0} ** runtime.CLASS_COUNT;

export fn image_ptr() usize {
    return @intFromPtr(&image);
}

export fn probabilities_ptr() usize {
    return @intFromPtr(&probabilities);
}

export fn predict() u32 {
    return model.predictBytes(&workspace, &image, &probabilities);
}

export fn class_count() u32 {
    return runtime.CLASS_COUNT;
}

export fn unknown_class() u32 {
    return runtime.UNKNOWN_CLASS;
}

export fn model_bytes() u32 {
    return runtime.SERIALIZED_MODEL_BYTES;
}
