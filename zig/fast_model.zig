const std = @import("std");

pub const CLASS_COUNT: usize = 11;
pub const UNKNOWN_CLASS: u8 = 10;
pub const MODEL_FILENAME = "models/cnn.mnz";
const MAGIC = "MNISTZ4\x00";
const VERSION: u32 = 4;
const ARCHITECTURE_ID: u32 = 1;
const IMAGE_MEAN: f32 = 0.13066048;
const IMAGE_STD: f32 = 0.3081078;
const HEADER_BYTES: usize = 32;

const STEM_W = 5 * 5 * 1 * 32;
const DW1_W = 3 * 3 * 32;
const PW1_W = 32 * 64;
const DW2_W = 3 * 3 * 64;
const PW2_W = 64 * 96;
const DW3_W = 3 * 3 * 96;
const PW3_W = 96 * 128;
const DW4_W = 3 * 3 * 128;
const PW4_W = 128 * 128;
const FC1_W = (3 * 3 * 128) * 160;
const FC2_W = 160 * 64;
const OUT_W = 64 * CLASS_COUNT;

pub const PARAMETER_COUNT: usize =
    STEM_W + 32 +
    DW1_W + 32 + PW1_W + 64 +
    DW2_W + 64 + PW2_W + 96 +
    DW3_W + 96 + PW3_W + 128 +
    DW4_W + 128 + PW4_W + 128 +
    FC1_W + 160 + FC2_W + 64 + OUT_W + CLASS_COUNT;

pub const SERIALIZED_MODEL_BYTES: usize = HEADER_BYTES + PARAMETER_COUNT * @sizeOf(f16);

const lanes = std.simd.suggestVectorLength(f32) orelse 4;
const Vec = @Vector(lanes, f32);
const zero_vec: Vec = @splat(0.0);

pub const FastModel = extern struct {
    stem_w: [STEM_W]f32,
    stem_b: [32]f32,
    dw1_w: [DW1_W]f32,
    dw1_b: [32]f32,
    pw1_w: [PW1_W]f32,
    pw1_b: [64]f32,
    dw2_w: [DW2_W]f32,
    dw2_b: [64]f32,
    pw2_w: [PW2_W]f32,
    pw2_b: [96]f32,
    dw3_w: [DW3_W]f32,
    dw3_b: [96]f32,
    pw3_w: [PW3_W]f32,
    pw3_b: [128]f32,
    dw4_w: [DW4_W]f32,
    dw4_b: [128]f32,
    pw4_w: [PW4_W]f32,
    pw4_b: [128]f32,
    fc1_w: [FC1_W]f32,
    fc1_b: [160]f32,
    fc2_w: [FC2_W]f32,
    fc2_b: [64]f32,
    out_w: [OUT_W]f32,
    out_b: [CLASS_COUNT]f32,

    pub const Workspace = struct {
        // Every intermediate tensor fits in either buffer. Ping-pong reuse keeps
        // the complete runtime to one allocation without per-image allocation.
        a: [28 * 28 * 32]f32,
        b: [28 * 28 * 32]f32,
    };

    pub fn load(self: *FastModel, io: std.Io, path: []const u8) !void {
        const dir = std.Io.Dir.cwd();
        const stat = try dir.statFile(io, path, .{});
        if (stat.size != SERIALIZED_MODEL_BYTES) return error.InvalidModelSize;

        var file = try dir.openFile(io, path, .{});
        defer file.close(io);
        var read_buffer: [16 * 1024]u8 = undefined;
        var file_reader = file.reader(io, &read_buffer);
        try self.loadReader(&file_reader.interface);
    }

    /// Load the fp16 deployment stream and expand it once into the fp32 SIMD
    /// runtime representation. Prediction remains fp32, so quantized storage
    /// reduces transfer/disk size without making the hot kernels slower.
    pub fn loadReader(self: *FastModel, reader: *std.Io.Reader) !void {
        var header: [HEADER_BYTES]u8 = undefined;
        try reader.readSliceAll(&header);
        try validateHeader(&header);

        const destination: [*]f32 = @ptrCast(self);
        var packed_bytes: [4096]u8 = undefined;
        var parameter_index: usize = 0;
        while (parameter_index < PARAMETER_COUNT) {
            const count: usize = @min(packed_bytes.len / 2, PARAMETER_COUNT - parameter_index);
            const bytes = packed_bytes[0 .. count * 2];
            try reader.readSliceAll(bytes);
            expandF16(destination + parameter_index, bytes, count);
            parameter_index += count;
        }
    }

    /// Load an already-materialized .mnz image, including the model embedded in WASM.
    pub fn loadBytes(self: *FastModel, bytes: []const u8) !void {
        if (bytes.len != SERIALIZED_MODEL_BYTES) return error.InvalidModelSize;
        try validateHeader(bytes[0..HEADER_BYTES]);
        const payload = bytes[HEADER_BYTES..];
        const destination: [*]f32 = @ptrCast(self);
        expandF16(destination, payload, PARAMETER_COUNT);
    }

    pub fn predictBytes(
        self: *const FastModel,
        workspace: *Workspace,
        image: *const [28][28]u8,
        probabilities: *[CLASS_COUNT]f32,
    ) u8 {
        const a = &workspace.a;
        const b = &workspace.b;

        stemConvBytes(image, &self.stem_w, &self.stem_b, a[0 .. 28 * 28 * 32]);
        maxPool2(28, 28, 32, a[0 .. 28 * 28 * 32], b[0 .. 14 * 14 * 32]);

        depthwiseRelu(14, 14, 32, &self.dw1_w, &self.dw1_b, b[0 .. 14 * 14 * 32], a[0 .. 14 * 14 * 32]);
        pointwiseRelu(14, 14, 32, 64, &self.pw1_w, &self.pw1_b, a[0 .. 14 * 14 * 32], b[0 .. 14 * 14 * 64]);
        depthwiseRelu(14, 14, 64, &self.dw2_w, &self.dw2_b, b[0 .. 14 * 14 * 64], a[0 .. 14 * 14 * 64]);
        pointwiseRelu(14, 14, 64, 96, &self.pw2_w, &self.pw2_b, a[0 .. 14 * 14 * 64], b[0 .. 14 * 14 * 96]);
        maxPool2(14, 14, 96, b[0 .. 14 * 14 * 96], a[0 .. 7 * 7 * 96]);

        depthwiseRelu(7, 7, 96, &self.dw3_w, &self.dw3_b, a[0 .. 7 * 7 * 96], b[0 .. 7 * 7 * 96]);
        pointwiseRelu(7, 7, 96, 128, &self.pw3_w, &self.pw3_b, b[0 .. 7 * 7 * 96], a[0 .. 7 * 7 * 128]);
        depthwiseRelu(7, 7, 128, &self.dw4_w, &self.dw4_b, a[0 .. 7 * 7 * 128], b[0 .. 7 * 7 * 128]);
        pointwiseRelu(7, 7, 128, 128, &self.pw4_w, &self.pw4_b, b[0 .. 7 * 7 * 128], a[0 .. 7 * 7 * 128]);
        maxPool2(7, 7, 128, a[0 .. 7 * 7 * 128], b[0 .. 3 * 3 * 128]);

        dense(3 * 3 * 128, 160, true, &self.fc1_w, &self.fc1_b, b[0 .. 3 * 3 * 128], a[0..160]);
        dense(160, 64, true, &self.fc2_w, &self.fc2_b, a[0..160], b[0..64]);
        dense(64, CLASS_COUNT, false, &self.out_w, &self.out_b, b[0..64], probabilities);
        return softmax(probabilities);
    }

    /// Predict an image already represented in training-space [0,1] floats.
    /// This avoids quantizing augmented images back through u8 before inference.
    pub fn predictFloats(
        self: *const FastModel,
        workspace: *Workspace,
        image: *const [28 * 28]f32,
        probabilities: *[CLASS_COUNT]f32,
    ) u8 {
        const a = &workspace.a;
        const b = &workspace.b;

        stemConvFloats(image, &self.stem_w, &self.stem_b, a[0 .. 28 * 28 * 32]);
        maxPool2(28, 28, 32, a[0 .. 28 * 28 * 32], b[0 .. 14 * 14 * 32]);
        depthwiseRelu(14, 14, 32, &self.dw1_w, &self.dw1_b, b[0 .. 14 * 14 * 32], a[0 .. 14 * 14 * 32]);
        pointwiseRelu(14, 14, 32, 64, &self.pw1_w, &self.pw1_b, a[0 .. 14 * 14 * 32], b[0 .. 14 * 14 * 64]);
        depthwiseRelu(14, 14, 64, &self.dw2_w, &self.dw2_b, b[0 .. 14 * 14 * 64], a[0 .. 14 * 14 * 64]);
        pointwiseRelu(14, 14, 64, 96, &self.pw2_w, &self.pw2_b, a[0 .. 14 * 14 * 64], b[0 .. 14 * 14 * 96]);
        maxPool2(14, 14, 96, b[0 .. 14 * 14 * 96], a[0 .. 7 * 7 * 96]);
        depthwiseRelu(7, 7, 96, &self.dw3_w, &self.dw3_b, a[0 .. 7 * 7 * 96], b[0 .. 7 * 7 * 96]);
        pointwiseRelu(7, 7, 96, 128, &self.pw3_w, &self.pw3_b, b[0 .. 7 * 7 * 96], a[0 .. 7 * 7 * 128]);
        depthwiseRelu(7, 7, 128, &self.dw4_w, &self.dw4_b, a[0 .. 7 * 7 * 128], b[0 .. 7 * 7 * 128]);
        pointwiseRelu(7, 7, 128, 128, &self.pw4_w, &self.pw4_b, b[0 .. 7 * 7 * 128], a[0 .. 7 * 7 * 128]);
        maxPool2(7, 7, 128, a[0 .. 7 * 7 * 128], b[0 .. 3 * 3 * 128]);
        dense(3 * 3 * 128, 160, true, &self.fc1_w, &self.fc1_b, b[0 .. 3 * 3 * 128], a[0..160]);
        dense(160, 64, true, &self.fc2_w, &self.fc2_b, a[0..160], b[0..64]);
        dense(64, CLASS_COUNT, false, &self.out_w, &self.out_b, b[0..64], probabilities);
        return softmax(probabilities);
    }
};

pub const FastRuntime = struct {
    model: FastModel,
    workspace: FastModel.Workspace,

    pub fn load(self: *FastRuntime, io: std.Io, path: []const u8) !void {
        try self.model.load(io, path);
    }
};

fn expandF16(destination: [*]f32, bytes: []const u8, count: usize) void {
    std.debug.assert(bytes.len == count * @sizeOf(f16));
    for (0..count) |i| {
        const bits = std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little);
        const half: f16 = @bitCast(bits);
        destination[i] = @floatCast(half);
    }
}

fn validateHeader(header: []const u8) !void {
    if (header.len != HEADER_BYTES) return error.InvalidModelSize;
    if (!std.mem.eql(u8, header[0..8], MAGIC)) return error.InvalidModelMagic;
    if (std.mem.readInt(u32, header[8..12], .little) != VERSION) return error.InvalidModelVersion;
    if (std.mem.readInt(u32, header[12..16], .little) != ARCHITECTURE_ID) return error.InvalidArchitecture;
    if (std.mem.readInt(u32, header[16..20], .little) != CLASS_COUNT) return error.InvalidClassCount;
    if (std.mem.readInt(u32, header[20..24], .little) != PARAMETER_COUNT) return error.InvalidParameterCount;
    const mean: f32 = @bitCast(std.mem.readInt(u32, header[24..28], .little));
    const stddev: f32 = @bitCast(std.mem.readInt(u32, header[28..32], .little));
    if (@abs(mean - IMAGE_MEAN) > 0.000001 or @abs(stddev - IMAGE_STD) > 0.000001)
        return error.InvalidNormalization;
}

fn stemConvBytes(
    image: *const [28][28]u8,
    weights: *const [STEM_W]f32,
    bias: *const [32]f32,
    output: []f32,
) void {
    const OUT = 32;
    const blocks = OUT / lanes;
    const tail = OUT % lanes;
    const inv255: f32 = 1.0 / 255.0;
    const inv_std: f32 = 1.0 / IMAGE_STD;

    for (0..28) |y| {
        for (0..28) |x| {
            var acc: [blocks]Vec = undefined;
            inline for (0..blocks) |block| acc[block] = bias[block * lanes ..][0..lanes].*;
            var tail_acc: [tail]f32 = undefined;
            inline for (0..tail) |i| tail_acc[i] = bias[blocks * lanes + i];

            for (0..5) |ky| {
                const iy_signed: isize = @as(isize, @intCast(y)) + @as(isize, @intCast(ky)) - 2;
                if (iy_signed < 0 or iy_signed >= 28) continue;
                const iy: usize = @intCast(iy_signed);
                for (0..5) |kx| {
                    const ix_signed: isize = @as(isize, @intCast(x)) + @as(isize, @intCast(kx)) - 2;
                    if (ix_signed < 0 or ix_signed >= 28) continue;
                    const ix: usize = @intCast(ix_signed);
                    const value = (@as(f32, @floatFromInt(image[iy][ix])) * inv255 - IMAGE_MEAN) * inv_std;
                    const splat: Vec = @splat(value);
                    const base = (ky * 5 + kx) * OUT;
                    inline for (0..blocks) |block| {
                        const w: Vec = weights[base + block * lanes ..][0..lanes].*;
                        acc[block] += splat * w;
                    }
                    inline for (0..tail) |i| tail_acc[i] += value * weights[base + blocks * lanes + i];
                }
            }

            const out_base = (y * 28 + x) * OUT;
            inline for (0..blocks) |block| {
                const v = @select(f32, acc[block] < zero_vec, zero_vec, acc[block]);
                inline for (0..lanes) |i| output[out_base + block * lanes + i] = v[i];
            }
            inline for (0..tail) |i| output[out_base + blocks * lanes + i] = @max(tail_acc[i], 0.0);
        }
    }
}

fn stemConvFloats(
    image: *const [28 * 28]f32,
    weights: *const [STEM_W]f32,
    bias: *const [32]f32,
    output: []f32,
) void {
    const OUT = 32;
    const blocks = OUT / lanes;
    const tail = OUT % lanes;
    const inv_std: f32 = 1.0 / IMAGE_STD;

    for (0..28) |y| {
        for (0..28) |x| {
            var acc: [blocks]Vec = undefined;
            inline for (0..blocks) |block| acc[block] = bias[block * lanes ..][0..lanes].*;
            var tail_acc: [tail]f32 = undefined;
            inline for (0..tail) |i| tail_acc[i] = bias[blocks * lanes + i];
            for (0..5) |ky| {
                const iy_signed: isize = @as(isize, @intCast(y)) + @as(isize, @intCast(ky)) - 2;
                if (iy_signed < 0 or iy_signed >= 28) continue;
                const iy: usize = @intCast(iy_signed);
                for (0..5) |kx| {
                    const ix_signed: isize = @as(isize, @intCast(x)) + @as(isize, @intCast(kx)) - 2;
                    if (ix_signed < 0 or ix_signed >= 28) continue;
                    const ix: usize = @intCast(ix_signed);
                    const value = (image[iy * 28 + ix] - IMAGE_MEAN) * inv_std;
                    const splat: Vec = @splat(value);
                    const base = (ky * 5 + kx) * OUT;
                    inline for (0..blocks) |block| {
                        const w: Vec = weights[base + block * lanes ..][0..lanes].*;
                        acc[block] += splat * w;
                    }
                    inline for (0..tail) |i| tail_acc[i] += value * weights[base + blocks * lanes + i];
                }
            }
            const out_base = (y * 28 + x) * OUT;
            inline for (0..blocks) |block| {
                const v = @select(f32, acc[block] < zero_vec, zero_vec, acc[block]);
                inline for (0..lanes) |i| output[out_base + block * lanes + i] = v[i];
            }
            inline for (0..tail) |i| output[out_base + blocks * lanes + i] = @max(tail_acc[i], 0.0);
        }
    }
}

fn depthwiseRelu(
    comptime H: usize,
    comptime W: usize,
    comptime C: usize,
    weights: *const [3 * 3 * C]f32,
    bias: *const [C]f32,
    input: []const f32,
    output: []f32,
) void {
    const blocks = C / lanes;
    const tail = C % lanes;
    for (0..H) |y| {
        for (0..W) |x| {
            var acc: [blocks]Vec = undefined;
            inline for (0..blocks) |block| acc[block] = bias[block * lanes ..][0..lanes].*;
            var tail_acc: [tail]f32 = undefined;
            inline for (0..tail) |i| tail_acc[i] = bias[blocks * lanes + i];

            for (0..3) |ky| {
                const iy_signed: isize = @as(isize, @intCast(y)) + @as(isize, @intCast(ky)) - 1;
                if (iy_signed < 0 or iy_signed >= H) continue;
                const iy: usize = @intCast(iy_signed);
                for (0..3) |kx| {
                    const ix_signed: isize = @as(isize, @intCast(x)) + @as(isize, @intCast(kx)) - 1;
                    if (ix_signed < 0 or ix_signed >= W) continue;
                    const ix: usize = @intCast(ix_signed);
                    const in_base = (iy * W + ix) * C;
                    const w_base = (ky * 3 + kx) * C;
                    inline for (0..blocks) |block| {
                        const v: Vec = input[in_base + block * lanes ..][0..lanes].*;
                        const w: Vec = weights[w_base + block * lanes ..][0..lanes].*;
                        acc[block] += v * w;
                    }
                    inline for (0..tail) |i| {
                        const channel = blocks * lanes + i;
                        tail_acc[i] += input[in_base + channel] * weights[w_base + channel];
                    }
                }
            }

            const out_base = (y * W + x) * C;
            inline for (0..blocks) |block| {
                const v = @select(f32, acc[block] < zero_vec, zero_vec, acc[block]);
                inline for (0..lanes) |i| output[out_base + block * lanes + i] = v[i];
            }
            inline for (0..tail) |i| output[out_base + blocks * lanes + i] = @max(tail_acc[i], 0.0);
        }
    }
}

fn pointwiseRelu(
    comptime H: usize,
    comptime W: usize,
    comptime IN: usize,
    comptime OUT: usize,
    weights: *const [IN * OUT]f32,
    bias: *const [OUT]f32,
    input: []const f32,
    output: []f32,
) void {
    const blocks = OUT / lanes;
    const tail = OUT % lanes;
    for (0..H * W) |pixel| {
        var acc: [blocks]Vec = undefined;
        inline for (0..blocks) |block| acc[block] = bias[block * lanes ..][0..lanes].*;
        var tail_acc: [tail]f32 = undefined;
        inline for (0..tail) |i| tail_acc[i] = bias[blocks * lanes + i];

        for (0..IN) |ic| {
            const value = input[pixel * IN + ic];
            const splat: Vec = @splat(value);
            const w_base = ic * OUT;
            inline for (0..blocks) |block| {
                const w: Vec = weights[w_base + block * lanes ..][0..lanes].*;
                acc[block] += splat * w;
            }
            inline for (0..tail) |i| tail_acc[i] += value * weights[w_base + blocks * lanes + i];
        }

        const out_base = pixel * OUT;
        inline for (0..blocks) |block| {
            const v = @select(f32, acc[block] < zero_vec, zero_vec, acc[block]);
            inline for (0..lanes) |i| output[out_base + block * lanes + i] = v[i];
        }
        inline for (0..tail) |i| output[out_base + blocks * lanes + i] = @max(tail_acc[i], 0.0);
    }
}

fn maxPool2(
    comptime H: usize,
    comptime W: usize,
    comptime C: usize,
    input: []const f32,
    output: []f32,
) void {
    const OH = H / 2;
    const OW = W / 2;
    const blocks = C / lanes;
    const tail = C % lanes;
    for (0..OH) |y| {
        for (0..OW) |x| {
            const p0 = ((y * 2) * W + x * 2) * C;
            const p1 = p0 + C;
            const p2 = p0 + W * C;
            const p3 = p2 + C;
            const out_base = (y * OW + x) * C;
            inline for (0..blocks) |block| {
                const off = block * lanes;
                const a: Vec = input[p0 + off ..][0..lanes].*;
                const b: Vec = input[p1 + off ..][0..lanes].*;
                const c: Vec = input[p2 + off ..][0..lanes].*;
                const d: Vec = input[p3 + off ..][0..lanes].*;
                const ab = @select(f32, a > b, a, b);
                const cd = @select(f32, c > d, c, d);
                const v = @select(f32, ab > cd, ab, cd);
                inline for (0..lanes) |i| output[out_base + off + i] = v[i];
            }
            inline for (0..tail) |i| {
                const channel = blocks * lanes + i;
                output[out_base + channel] = @max(@max(input[p0 + channel], input[p1 + channel]), @max(input[p2 + channel], input[p3 + channel]));
            }
        }
    }
}

fn dense(
    comptime IN: usize,
    comptime OUT: usize,
    comptime relu: bool,
    weights: *const [IN * OUT]f32,
    bias: *const [OUT]f32,
    input: []const f32,
    output: *[OUT]f32,
) void {
    const blocks = OUT / lanes;
    const tail = OUT % lanes;
    var acc: [blocks]Vec = undefined;
    inline for (0..blocks) |block| acc[block] = bias[block * lanes ..][0..lanes].*;
    var tail_acc: [tail]f32 = undefined;
    inline for (0..tail) |i| tail_acc[i] = bias[blocks * lanes + i];

    for (0..IN) |i| {
        const value = input[i];
        const splat: Vec = @splat(value);
        const w_base = i * OUT;
        inline for (0..blocks) |block| {
            const w: Vec = weights[w_base + block * lanes ..][0..lanes].*;
            acc[block] += splat * w;
        }
        inline for (0..tail) |j| tail_acc[j] += value * weights[w_base + blocks * lanes + j];
    }

    inline for (0..blocks) |block| {
        const value = if (relu) @select(f32, acc[block] < zero_vec, zero_vec, acc[block]) else acc[block];
        inline for (0..lanes) |i| output[block * lanes + i] = value[i];
    }
    inline for (0..tail) |i| output[blocks * lanes + i] = if (relu) @max(tail_acc[i], 0.0) else tail_acc[i];
}

fn softmax(scores: *[CLASS_COUNT]f32) u8 {
    var max_value = scores[0];
    var max_index: u8 = 0;
    for (scores[1..], 1..) |value, i| {
        if (value > max_value) {
            max_value = value;
            max_index = @intCast(i);
        }
    }
    var sum: f32 = 0;
    for (scores) |*value| {
        value.* = @exp(value.* - max_value);
        sum += value.*;
    }
    const inverse = 1.0 / sum;
    for (scores) |*value| value.* *= inverse;
    return max_index;
}

test "model layout constants" {
    try std.testing.expectEqual(@as(usize, 236_811), PARAMETER_COUNT);
    try std.testing.expectEqual(PARAMETER_COUNT * @sizeOf(f32), @sizeOf(FastModel));
    try std.testing.expectEqual(@as(usize, 473_654), SERIALIZED_MODEL_BYTES);
}

test "softmax is normalized and preserves argmax" {
    var values = [_]f32{ -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9 };
    try std.testing.expectEqual(@as(u8, 10), softmax(&values));
    var sum: f32 = 0;
    for (values) |value| sum += value;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum, 0.00001);
}
