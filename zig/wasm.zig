const std = @import("std");
const runtime = @import("runtime");
const xz_loader = @import("xz_loader");

// The model is deliberately separate from the module. JavaScript downloads
// the .mnz.xz into a temporary WASM allocation, then load_model() validates and
// decompresses it with Zig stdlib before expanding fp16 weights to fp32.
var upload_ptr: usize = 0;
var upload_len: usize = 0;
var model: runtime.FastModel = undefined;
var workspace: runtime.FastModel.Workspace = undefined;
var image: [28][28]u8 = [_][28]u8{[_]u8{0} ** 28} ** 28;
var probabilities: [runtime.CLASS_COUNT]f32 = [_]f32{0} ** runtime.CLASS_COUNT;
var loaded: bool = false;

fn uploadedSlice() ?[]u8 {
    if (upload_ptr == 0 or upload_len == 0) return null;
    const ptr: [*]u8 = @ptrFromInt(upload_ptr);
    return ptr[0..upload_len];
}

/// Allocate temporary input memory for the separately downloaded .mnz.xz.
/// A second call discards the previous unfinished upload.
export fn allocate_model_buffer(compressed_bytes: u32) usize {
    if (uploadedSlice()) |buffer| std.heap.wasm_allocator.free(buffer);
    upload_ptr = 0;
    upload_len = 0;
    loaded = false;
    if (compressed_bytes == 0) return 0;
    const buffer = std.heap.wasm_allocator.alloc(u8, compressed_bytes) catch return 0;
    upload_ptr = @intFromPtr(buffer.ptr);
    upload_len = buffer.len;
    return upload_ptr;
}

/// Load and release the temporary compressed upload. Returns 0 on success.
/// 1=no upload, 2=invalid/truncated XZ, 3=wrong uncompressed size/model,
/// 4=trailing compressed bytes, 5=out of memory.
export fn load_model() u32 {
    loaded = false;
    const compressed = uploadedSlice() orelse return 1;
    upload_ptr = 0;
    upload_len = 0;
    defer std.heap.wasm_allocator.free(compressed);

    const unpacked_storage = xz_loader.decompressExact(
        compressed,
        runtime.SERIALIZED_MODEL_BYTES,
        std.heap.wasm_allocator,
    ) catch |err| return switch (err) {
        error.InvalidXz, error.InvalidStream => 2,
        error.WrongSize => 3,
        error.TrailingCompressedData => 4,
        error.OutOfMemory => 5,
    };
    defer std.heap.wasm_allocator.free(unpacked_storage);

    model.loadBytes(unpacked_storage[0..runtime.SERIALIZED_MODEL_BYTES]) catch return 3;
    loaded = true;
    return 0;
}

export fn model_loaded() u32 {
    return @intFromBool(loaded);
}

export fn image_ptr() usize {
    return @intFromPtr(&image);
}

export fn probabilities_ptr() usize {
    return @intFromPtr(&probabilities);
}

export fn predict() u32 {
    if (!loaded) return runtime.UNKNOWN_CLASS;
    return model.predictBytes(&workspace, &image, &probabilities);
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
