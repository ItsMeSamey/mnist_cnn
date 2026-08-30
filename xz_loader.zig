const std = @import("std");

pub const Error = error{
    InvalidXz,
    InvalidStream,
    WrongSize,
    TrailingCompressedData,
    OutOfMemory,
};

/// Decompress exactly `expected_bytes`, validate XZ end/index/footer, and
/// return ownership of the XZ reader's output allocation. The useful payload
/// is `result[0..expected_bytes]`; callers must free the whole returned slice.
// Zig 0.16.0 can misoptimize this routine when its XZ reader is inlined into
// the larger wasm root. Keep the codec boundary out-of-line; all CNN hot
// kernels remain independently optimized with LLVM/ReleaseFast.
pub noinline fn decompressExact(
    compressed: []u8,
    expected_bytes: usize,
    allocator: std.mem.Allocator,
) Error![]u8 {
    var input = std.Io.Reader.fixed(compressed);
    var xz = std.compress.xz.Decompress.init(&input, allocator, &.{}) catch return error.InvalidXz;
    defer xz.deinit();

    xz.reader.fill(expected_bytes) catch |err| switch (err) {
        error.EndOfStream => return error.WrongSize,
        error.ReadFailed => return error.InvalidStream,
    };
    if (xz.reader.seek != 0) return error.InvalidStream;
    xz.reader.toss(expected_bytes);

    var trailing: [1]u8 = undefined;
    const n = xz.reader.readSliceShort(&trailing) catch return error.InvalidStream;
    if (n != 0) return error.WrongSize;
    if (xz.err != null) return error.InvalidStream;
    if (input.seek != input.end) return error.TrailingCompressedData;

    return xz.takeBuffer();
}
