const std = @import("std");

pub const SIDE: usize = 28;
pub const PIXELS: usize = SIDE * SIDE;
pub const Image = [PIXELS]f32;

pub const Transform = enum {
    affine,
    elastic,
    wave,
    perspective_like,
    morphology,
    blur,
    motion_blur,
    sharpen,
    downsample,
    photometric,
    gradient,
    gaussian_speckle_noise,
    impulse_noise,
    quantize,
    threshold,
    cutout,
    stray_line,
    augment_digits,

    pub fn parse(name: []const u8) ?Transform {
        inline for (@typeInfo(Transform).@"enum".fields) |field| {
            if (std.mem.eql(u8, name, field.name)) return @enumFromInt(field.value);
        }
        return null;
    }
};

pub const transform_names = [_][]const u8{
    "affine",
    "elastic",
    "wave",
    "perspective_like",
    "morphology",
    "blur",
    "motion_blur",
    "sharpen",
    "downsample",
    "photometric",
    "gradient",
    "gaussian_speckle_noise",
    "impulse_noise",
    "quantize",
    "threshold",
    "cutout",
    "stray_line",
    "augment_digits",
};

pub fn fromBytes(src: *const [SIDE][SIDE]u8) Image {
    var out: Image = undefined;
    for (0..SIDE) |y| {
        for (0..SIDE) |x| out[y * SIDE + x] = @as(f32, @floatFromInt(src[y][x])) / 255.0;
    }
    return out;
}

fn uniform(random: std.Random, lo: f32, hi: f32) f32 {
    return lo + random.float(f32) * (hi - lo);
}
fn chance(random: std.Random, p: f32) bool {
    return random.float(f32) < p;
}
fn clamp01(v: f32) f32 {
    return std.math.clamp(v, 0.0, 1.0);
}

fn sampleBilinear(src: *const Image, nx: f32, ny: f32) f32 {
    const fx = ((nx + 1.0) * @as(f32, SIDE) - 1.0) * 0.5;
    const fy = ((ny + 1.0) * @as(f32, SIDE) - 1.0) * 0.5;
    const x0f = @floor(fx);
    const y0f = @floor(fy);
    const tx = fx - x0f;
    const ty = fy - y0f;
    const x0: i32 = @intFromFloat(x0f);
    const y0: i32 = @intFromFloat(y0f);
    var sum: f32 = 0;
    inline for (0..2) |dy| inline for (0..2) |dx| {
        const ix = x0 + @as(i32, @intCast(dx));
        const iy = y0 + @as(i32, @intCast(dy));
        if (ix >= 0 and ix < SIDE and iy >= 0 and iy < SIDE) {
            const wx = if (dx == 0) 1.0 - tx else tx;
            const wy = if (dy == 0) 1.0 - ty else ty;
            sum += src[@as(usize, @intCast(iy)) * SIDE + @as(usize, @intCast(ix))] * wx * wy;
        }
    };
    return sum;
}

fn affine(src: *const Image, random: std.Random, degrees: f32, scale_min: f32, scale_max: f32, shear_degrees: f32, translate: f32, tx_bias: f32, ty_bias: f32) Image {
    const rad = std.math.pi / 180.0;
    const angle = uniform(random, -degrees, degrees) * rad;
    const scale_x = uniform(random, scale_min, scale_max);
    const scale_y = uniform(random, scale_min, scale_max);
    const shear = uniform(random, -shear_degrees, shear_degrees) * rad;
    const tx = tx_bias + uniform(random, -translate, translate);
    const ty = ty_bias + uniform(random, -translate, translate);
    const c = @cos(angle);
    const s = @sin(angle);
    const sh = @tan(shear);
    const a00 = c / scale_x;
    const a01 = (-s + sh * c) / scale_y;
    const a10 = s / scale_x;
    const a11 = (c + sh * s) / scale_y;
    var out: Image = undefined;
    for (0..SIDE) |y| for (0..SIDE) |x| {
        const nx = (2.0 * (@as(f32, @floatFromInt(x)) + 0.5) / @as(f32, SIDE)) - 1.0;
        const ny = (2.0 * (@as(f32, @floatFromInt(y)) + 0.5) / @as(f32, SIDE)) - 1.0;
        out[y * SIDE + x] = sampleBilinear(src, a00 * nx + a01 * ny + tx, a10 * nx + a11 * ny + ty);
    };
    return out;
}

fn cubicWeight(x_in: f32) f32 {
    const a: f32 = -0.75; // PyTorch bicubic coefficient
    const x = @abs(x_in);
    if (x <= 1.0) return (a + 2.0) * x * x * x - (a + 3.0) * x * x + 1.0;
    if (x < 2.0) return a * x * x * x - 5.0 * a * x * x + 8.0 * a * x - 4.0 * a;
    return 0.0;
}

fn bicubic5(noise: *const [2][25]f32, channel: usize, out_x: usize, out_y: usize) f32 {
    const sx = ((@as(f32, @floatFromInt(out_x)) + 0.5) * 5.0 / 28.0) - 0.5;
    const sy = ((@as(f32, @floatFromInt(out_y)) + 0.5) * 5.0 / 28.0) - 0.5;
    const bx: i32 = @intFromFloat(@floor(sx));
    const by: i32 = @intFromFloat(@floor(sy));
    var sum: f32 = 0;
    for (0..4) |jy| for (0..4) |jx| {
        const ix0 = bx + @as(i32, @intCast(jx)) - 1;
        const iy0 = by + @as(i32, @intCast(jy)) - 1;
        const ix = std.math.clamp(ix0, 0, 4);
        const iy = std.math.clamp(iy0, 0, 4);
        const wx = cubicWeight(sx - @as(f32, @floatFromInt(ix0)));
        const wy = cubicWeight(sy - @as(f32, @floatFromInt(iy0)));
        sum += noise[channel][@as(usize, @intCast(iy)) * 5 + @as(usize, @intCast(ix))] * wx * wy;
    };
    return sum;
}

fn elastic(src: *const Image, random: std.Random, max_strength: f32) Image {
    var noise: [2][25]f32 = undefined;
    for (&noise) |*ch| {
        for (ch) |*v| v.* = random.floatNorm(f32);
    }
    var flow: [2][PIXELS]f32 = undefined;
    for (0..2) |c| {
        for (0..SIDE) |y| {
            for (0..SIDE) |x| flow[c][y * SIDE + x] = bicubic5(&noise, c, x, y);
        }
    }
    // avg_pool2d(kernel=5,stride=1,padding=2), count_include_pad=true.
    var smooth: [2][PIXELS]f32 = undefined;
    for (0..2) |c| for (0..SIDE) |y| for (0..SIDE) |x| {
        var sum: f32 = 0;
        for (0..5) |ky| for (0..5) |kx| {
            const iy = @as(i32, @intCast(y)) + @as(i32, @intCast(ky)) - 2;
            const ix = @as(i32, @intCast(x)) + @as(i32, @intCast(kx)) - 2;
            if (iy >= 0 and iy < SIDE and ix >= 0 and ix < SIDE) sum += flow[c][@as(usize, @intCast(iy)) * SIDE + @as(usize, @intCast(ix))];
        };
        smooth[c][y * SIDE + x] = sum / 25.0;
    };
    const strength = random.float(f32) * max_strength;
    var out: Image = undefined;
    for (0..SIDE) |y| for (0..SIDE) |x| {
        const nx = (2.0 * (@as(f32, @floatFromInt(x)) + 0.5) / 28.0) - 1.0;
        const ny = (2.0 * (@as(f32, @floatFromInt(y)) + 0.5) / 28.0) - 1.0;
        const i = y * SIDE + x;
        out[i] = sampleBilinear(src, nx + std.math.tanh(smooth[0][i]) * strength, ny + std.math.tanh(smooth[1][i]) * strength);
    };
    return out;
}

fn wave(src: *const Image, random: std.Random, amplitude: f32) Image {
    const phase_x = random.float(f32) * 2.0 * std.math.pi;
    const phase_y = random.float(f32) * 2.0 * std.math.pi;
    const amp_x = random.float(f32) * amplitude;
    const amp_y = random.float(f32) * amplitude;
    const freq_x = uniform(random, 1.3, 2.8);
    const freq_y = uniform(random, 1.3, 2.8);
    var out: Image = undefined;
    for (0..SIDE) |y| for (0..SIDE) |x| {
        const nx = (2.0 * (@as(f32, @floatFromInt(x)) + 0.5) / 28.0) - 1.0;
        const ny = (2.0 * (@as(f32, @floatFromInt(y)) + 0.5) / 28.0) - 1.0;
        out[y * SIDE + x] = sampleBilinear(src, nx + amp_x * @sin(ny * std.math.pi * freq_x + phase_x), ny + amp_y * @sin(nx * std.math.pi * freq_y + phase_y));
    };
    return out;
}

fn perspective(src: *const Image, random: std.Random, strength: f32) Image {
    const px = uniform(random, -strength, strength);
    const py = uniform(random, -strength, strength);
    var out: Image = undefined;
    for (0..SIDE) |y| for (0..SIDE) |x| {
        const nx = (2.0 * (@as(f32, @floatFromInt(x)) + 0.5) / 28.0) - 1.0;
        const ny = (2.0 * (@as(f32, @floatFromInt(y)) + 0.5) / 28.0) - 1.0;
        const den = std.math.clamp(1.0 + px * nx + py * ny, 0.72, 1.32);
        out[y * SIDE + x] = sampleBilinear(src, nx / den, ny / den);
    };
    return out;
}

fn blur(src: *const Image) Image {
    const k = [3][3]f32{ .{ 1, 2, 1 }, .{ 2, 4, 2 }, .{ 1, 2, 1 } };
    var out: Image = undefined;
    for (0..SIDE) |y| for (0..SIDE) |x| {
        var sum: f32 = 0;
        for (0..3) |ky| for (0..3) |kx| {
            const iy = @as(i32, @intCast(y)) + @as(i32, @intCast(ky)) - 1;
            const ix = @as(i32, @intCast(x)) + @as(i32, @intCast(kx)) - 1;
            if (iy >= 0 and iy < SIDE and ix >= 0 and ix < SIDE) sum += src[@as(usize, @intCast(iy)) * SIDE + @as(usize, @intCast(ix))] * k[ky][kx];
        };
        out[y * SIDE + x] = sum / 16.0;
    };
    return out;
}

fn motionBlur(src: *const Image, random: std.Random) Image {
    const kernels = [4][3][3]f32{
        .{ .{ 0, 0, 0 }, .{ 1, 1, 1 }, .{ 0, 0, 0 } },
        .{ .{ 0, 1, 0 }, .{ 0, 1, 0 }, .{ 0, 1, 0 } },
        .{ .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, 0, 1 } },
        .{ .{ 0, 0, 1 }, .{ 0, 1, 0 }, .{ 1, 0, 0 } },
    };
    const choice = random.intRangeLessThan(usize, 0, 4);
    var out: Image = undefined;
    for (0..SIDE) |y| for (0..SIDE) |x| {
        var sum: f32 = 0;
        for (0..3) |ky| for (0..3) |kx| {
            const iy = @as(i32, @intCast(y)) + @as(i32, @intCast(ky)) - 1;
            const ix = @as(i32, @intCast(x)) + @as(i32, @intCast(kx)) - 1;
            if (iy >= 0 and iy < SIDE and ix >= 0 and ix < SIDE) sum += src[@as(usize, @intCast(iy)) * SIDE + @as(usize, @intCast(ix))] * kernels[choice][ky][kx];
        };
        out[y * SIDE + x] = sum / 3.0;
    };
    return out;
}

fn morphology(src: *const Image, random: std.Random) Image {
    const dilate = chance(random, 0.5);
    var out: Image = undefined;
    for (0..SIDE) |y| for (0..SIDE) |x| {
        var v: f32 = if (dilate) -std.math.inf(f32) else std.math.inf(f32);
        for (0..3) |ky| for (0..3) |kx| {
            const iy = @as(i32, @intCast(y)) + @as(i32, @intCast(ky)) - 1;
            const ix = @as(i32, @intCast(x)) + @as(i32, @intCast(kx)) - 1;
            if (iy >= 0 and iy < SIDE and ix >= 0 and ix < SIDE) {
                const p = src[@as(usize, @intCast(iy)) * SIDE + @as(usize, @intCast(ix))];
                v = if (dilate) @max(v, p) else @min(v, p);
            }
        };
        out[y * SIDE + x] = v;
    };
    return out;
}

fn resizeBilinear(src: []const f32, in_side: usize, out_side: usize, out: []f32) void {
    for (0..out_side) |y| for (0..out_side) |x| {
        const sx = ((@as(f32, @floatFromInt(x)) + 0.5) * @as(f32, @floatFromInt(in_side)) / @as(f32, @floatFromInt(out_side))) - 0.5;
        const sy = ((@as(f32, @floatFromInt(y)) + 0.5) * @as(f32, @floatFromInt(in_side)) / @as(f32, @floatFromInt(out_side))) - 0.5;
        const x0f = @floor(sx);
        const y0f = @floor(sy);
        const tx = sx - x0f;
        const ty = sy - y0f;
        const x0: i32 = @intFromFloat(x0f);
        const y0: i32 = @intFromFloat(y0f);
        var sum: f32 = 0;
        inline for (0..2) |dy| inline for (0..2) |dx| {
            const ix = std.math.clamp(x0 + @as(i32, @intCast(dx)), 0, @as(i32, @intCast(in_side - 1)));
            const iy = std.math.clamp(y0 + @as(i32, @intCast(dy)), 0, @as(i32, @intCast(in_side - 1)));
            const wx = if (dx == 0) 1.0 - tx else tx;
            const wy = if (dy == 0) 1.0 - ty else ty;
            sum += src[@as(usize, @intCast(iy)) * in_side + @as(usize, @intCast(ix))] * wx * wy;
        };
        out[y * out_side + x] = sum;
    };
}

fn downsample(src: *const Image, random: std.Random) Image {
    const size = 12 + 2 * random.intRangeLessThan(usize, 0, 5);
    var small: [20 * 20]f32 = undefined;
    resizeBilinear(src, 28, size, small[0 .. size * size]);
    var out: Image = undefined;
    resizeBilinear(small[0 .. size * size], size, 28, &out);
    return out;
}

fn sharpen(src: *const Image) Image {
    const b = blur(src);
    var out: Image = undefined;
    for (0..PIXELS) |i| out[i] = clamp01(src[i] + (src[i] - b[i]) * 0.9);
    return out;
}

fn photometric(src: *const Image, random: std.Random) Image {
    var mean: f32 = 0;
    for (src) |v| mean += v;
    mean /= @as(f32, PIXELS);
    const contrast = uniform(random, 0.72, 1.34);
    const brightness = uniform(random, -0.09, 0.09);
    const gamma = uniform(random, 0.72, 1.34);
    var out: Image = undefined;
    for (0..PIXELS) |i| out[i] = std.math.pow(f32, clamp01((src[i] - mean) * contrast + mean + brightness), gamma);
    return out;
}

fn gradient(src: *const Image, random: std.Random) Image {
    const gx = uniform(random, -0.045, 0.045);
    const gy = uniform(random, -0.045, 0.045);
    var out: Image = undefined;
    for (0..SIDE) |y| for (0..SIDE) |x| {
        const nx = -1.0 + 2.0 * @as(f32, @floatFromInt(x)) / 27.0;
        const ny = -1.0 + 2.0 * @as(f32, @floatFromInt(y)) / 27.0;
        out[y * SIDE + x] = src[y * SIDE + x] + gx * nx + gy * ny;
    };
    return out;
}

fn gaussianSpeckle(src: *const Image, random: std.Random) Image {
    var gaussian: [PIXELS]f32 = undefined;
    for (&gaussian) |*v| v.* = random.floatNorm(f32);
    const gscale = random.float(f32) * 0.060;
    var speckle: [PIXELS]f32 = undefined;
    for (&speckle) |*v| v.* = random.floatNorm(f32);
    const sscale = random.float(f32) * 0.050;
    var out: Image = undefined;
    for (0..PIXELS) |i| out[i] = src[i] + gaussian[i] * gscale + src[i] * speckle[i] * sscale;
    return out;
}
fn impulse(src: *const Image, random: std.Random) Image {
    var out = src.*;
    for (&out) |*v| {
        const r = random.float(f32);
        if (r < 0.0025) v.* = 0 else if (r > 0.9975) v.* = 1;
    }
    return out;
}
fn roundEvenPositive(v: f32) f32 {
    const lo = @floor(v);
    const frac = v - lo;
    if (frac < 0.5) return lo;
    if (frac > 0.5) return lo + 1.0;
    const i: u32 = @intFromFloat(lo);
    return if ((i & 1) == 0) lo else lo + 1.0;
}

fn quantize(src: *const Image, random: std.Random) Image {
    const levels = @as(f32, @floatFromInt(random.intRangeLessThan(u32, 10, 65)));
    if (!chance(random, 0.09)) return src.*;
    var out: Image = undefined;
    for (0..PIXELS) |i| out[i] = roundEvenPositive(clamp01(src[i]) * levels) / levels;
    return out;
}
fn threshold(src: *const Image, random: std.Random) Image {
    const t = uniform(random, 0.20, 0.65);
    if (!chance(random, 0.035)) return src.*;
    var out: Image = undefined;
    for (0..PIXELS) |i| out[i] = if (src[i] > t) 1 else 0;
    return out;
}
fn cutout(src: *const Image, random: std.Random, probability: f32, max_size: u32) Image {
    const h = random.intRangeAtMost(u32, 2, max_size);
    const w = random.intRangeAtMost(u32, 2, max_size);
    const y0 = random.intRangeLessThan(u32, 0, 28);
    const x0 = random.intRangeLessThan(u32, 0, 28);
    if (!chance(random, probability)) return src.*;
    var out = src.*;
    for (0..SIDE) |y| {
        for (0..SIDE) |x| {
            if (y >= y0 and y < y0 + h and x >= x0 and x < x0 + w) out[y * SIDE + x] = 0;
        }
    }
    return out;
}

fn strayLine(src: *const Image, random: std.Random, probability: f32) Image {
    const angle = random.float(f32) * std.math.pi;
    const offset = uniform(random, -0.75, 0.75);
    const width = uniform(random, 0.018, 0.073);
    const intensity = uniform(random, 0.25, 0.90);
    if (!chance(random, probability)) return src.*;
    const c = @cos(angle);
    const ss = @sin(angle);
    var out = src.*;
    for (0..SIDE) |y| {
        for (0..SIDE) |x| {
            const nx = -1.0 + 2.0 * @as(f32, @floatFromInt(x)) / 27.0;
            const ny = -1.0 + 2.0 * @as(f32, @floatFromInt(y)) / 27.0;
            const d = @abs(c * nx + ss * ny - offset);
            const line = clamp01(1.0 - d / width) * intensity;
            out[y * SIDE + x] = @max(out[y * SIDE + x], line);
        }
    }
    return out;
}

pub fn apply(input: *const Image, transform: Transform, seed: u64) Image {
    var prng = std.Random.DefaultPrng.init(seed);
    const random = prng.random();
    return switch (transform) {
        .affine => affine(input, random, 18, 0.84, 1.18, 12, 0.17, 0, 0),
        .elastic => elastic(input, random, 0.085),
        .wave => wave(input, random, 0.050),
        .perspective_like => perspective(input, random, 0.10),
        .morphology => morphology(input, random),
        .blur => blur(input),
        .motion_blur => motionBlur(input, random),
        .sharpen => sharpen(input),
        .downsample => downsample(input, random),
        .photometric => photometric(input, random),
        .gradient => gradient(input, random),
        .gaussian_speckle_noise => gaussianSpeckle(input, random),
        .impulse_noise => impulse(input, random),
        .quantize => quantize(input, random),
        .threshold => threshold(input, random),
        .cutout => cutout(input, random, 0.12, 7),
        .stray_line => strayLine(input, random, 0.06),
        .augment_digits => pipelineWithRandom(input, random),
    };
}

fn maybeApply(current: *const Image, random: std.Random, p: f32, comptime f: anytype) Image {
    return if (chance(random, p)) f(current, random) else current.*;
}
fn elasticDefault(x: *const Image, r: std.Random) Image {
    return elastic(x, r, 0.085);
}
fn waveDefault(x: *const Image, r: std.Random) Image {
    return wave(x, r, 0.050);
}
fn perspectiveDefault(x: *const Image, r: std.Random) Image {
    return perspective(x, r, 0.10);
}
fn morphologyDefault(x: *const Image, r: std.Random) Image {
    return morphology(x, r);
}
fn motionDefault(x: *const Image, r: std.Random) Image {
    return motionBlur(x, r);
}
fn downsampleDefault(x: *const Image, r: std.Random) Image {
    return downsample(x, r);
}
fn blurRandom(x: *const Image, r: std.Random) Image {
    _ = r;
    return blur(x);
}
fn sharpenRandom(x: *const Image, r: std.Random) Image {
    _ = r;
    return sharpen(x);
}

fn pipelineWithRandom(input: *const Image, random: std.Random) Image {
    const clean = input.*;
    var x = affine(input, random, 18, 0.84, 1.18, 12, 0.17, 0, 0);
    x = maybeApply(&x, random, 0.22, elasticDefault);
    x = maybeApply(&x, random, 0.09, waveDefault);
    x = maybeApply(&x, random, 0.10, perspectiveDefault);
    x = maybeApply(&x, random, 0.14, morphologyDefault);
    x = maybeApply(&x, random, 0.15, blurRandom);
    x = maybeApply(&x, random, 0.06, motionDefault);
    x = maybeApply(&x, random, 0.10, sharpenRandom);
    x = maybeApply(&x, random, 0.09, downsampleDefault);
    x = photometric(&x, random);
    x = gradient(&x, random);
    x = gaussianSpeckle(&x, random);
    x = impulse(&x, random);
    x = quantize(&x, random);
    x = threshold(&x, random);
    x = cutout(&x, random, 0.12, 7);
    x = strayLine(&x, random, 0.06);
    for (&x) |*v| v.* = clamp01(v.*);
    if (chance(random, 0.12)) return clean;
    return x;
}

pub fn augmentDigits(input: *const Image, seed: u64) Image {
    return apply(input, .augment_digits, seed);
}

pub fn seedFor(base: u64, image_index: u64, variation: u64) u64 {
    var z = base +% 0x9e3779b97f4a7c15 +% image_index *% 0xbf58476d1ce4e5b9 +% variation *% 0x94d049bb133111eb;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

test "transform names round trip" {
    try std.testing.expectEqual(@typeInfo(Transform).@"enum".fields.len, transform_names.len);
    inline for (transform_names) |name| try std.testing.expect(Transform.parse(name) != null);
}
test "augment_digits stays finite and bounded" {
    var image: Image = undefined;
    for (0..PIXELS) |i| image[i] = @as(f32, @floatFromInt(i % 29)) / 28.0;
    const out = augmentDigits(&image, 123);
    for (out) |v| {
        try std.testing.expect(std.math.isFinite(v));
        try std.testing.expect(v >= 0 and v <= 1);
    }
}
test "blur preserves constant interior" {
    var image = [_]f32{1} ** PIXELS;
    const out = blur(&image);
    try std.testing.expectApproxEqAbs(@as(f32, 1), out[14 * 28 + 14], 1e-6);
}

test "every public training transform executes" {
    var image: Image = undefined;
    for (0..PIXELS) |i| image[i] = @as(f32, @floatFromInt((i * 37) % 256)) / 255.0;
    inline for (@typeInfo(Transform).@"enum".fields) |field| {
        const transform: Transform = @enumFromInt(field.value);
        const out = apply(&image, transform, 0x1234_5678 + field.value);
        for (out) |v| try std.testing.expect(std.math.isFinite(v));
    }
}

test "quantization uses PyTorch round-to-even ties" {
    try std.testing.expectEqual(@as(f32, 0), roundEvenPositive(0.5));
    try std.testing.expectEqual(@as(f32, 2), roundEvenPositive(1.5));
    try std.testing.expectEqual(@as(f32, 2), roundEvenPositive(2.5));
    try std.testing.expectEqual(@as(f32, 4), roundEvenPositive(3.5));
}
