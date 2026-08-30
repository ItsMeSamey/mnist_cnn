const std = @import("std");
const runtime_mod = @import("fast_model.zig");
const augment = @import("augment.zig");
const Mnist = @import("read_mnist.zig");

const FastRuntime = runtime_mod.FastRuntime;
const CLASS_COUNT = runtime_mod.CLASS_COUNT;
const UNKNOWN_CLASS = runtime_mod.UNKNOWN_CLASS;

const Common = struct {
    model: []const u8 = runtime_mod.MODEL_FILENAME,
    seed: u64 = 0,
};

const EvalOptions = struct {
    common: Common = .{},
    images: []const u8 = "data/t10k-images.idx3-ubyte",
    labels: []const u8 = "data/t10k-labels.idx1-ubyte",
    variations: u32 = 0,
    results: bool = false,
};

const PredictOptions = struct {
    common: Common = .{},
    input: ?[]const u8 = null,
    transform: ?augment.Transform = null,
    variations: u32 = 0,
    results: bool = false,
};

fn usage() void {
    std.debug.print(
        "usage:\n" ++
            "  cnn predict --input image.raw [--transform NAME] [--seed N]\n" ++
            "  cnn predict --input image.raw --variations N [--seed N] [--results]\n" ++
            "  cnn eval [--images FILE] [--labels FILE] [--variations N] [--seed N] [--results]\n" ++
            "  cnn transforms\n" ++
            "common: --model FILE\n" ++
            "image.raw is exactly 784 grayscale u8 pixels.\n" ++
            "--variations uses the exact training augment_digits() path.\n" ++
            "--results emits each variation plus the final probability-averaged prediction.\n",
        .{},
    );
}

fn parseU64(s: []const u8) !u64 {
    return std.fmt.parseInt(u64, s, 10) catch error.InvalidArgument;
}
fn parseU32(s: []const u8) !u32 {
    return std.fmt.parseInt(u32, s, 10) catch error.InvalidArgument;
}

fn parsePredict(args: []const [:0]const u8) !PredictOptions {
    var out = PredictOptions{};
    var i: usize = 2;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--model")) {
            i += 1;
            if (i >= args.len) return error.MissingArgumentValue;
            out.common.model = args[i];
        } else if (std.mem.eql(u8, arg, "--input")) {
            i += 1;
            if (i >= args.len) return error.MissingArgumentValue;
            out.input = args[i];
        } else if (std.mem.eql(u8, arg, "--seed")) {
            i += 1;
            if (i >= args.len) return error.MissingArgumentValue;
            out.common.seed = try parseU64(args[i]);
        } else if (std.mem.eql(u8, arg, "--transform")) {
            i += 1;
            if (i >= args.len) return error.MissingArgumentValue;
            out.transform = augment.Transform.parse(args[i]) orelse return error.InvalidTransform;
        } else if (std.mem.eql(u8, arg, "--variations")) {
            i += 1;
            if (i >= args.len) return error.MissingArgumentValue;
            out.variations = try parseU32(args[i]);
        } else if (std.mem.eql(u8, arg, "--results")) {
            out.results = true;
        } else return error.InvalidArgument;
    }
    if (out.input == null) return error.MissingInput;
    if (out.transform != null and out.variations != 0) return error.ConflictingModes;
    return out;
}

fn parseEval(args: []const [:0]const u8) !EvalOptions {
    var out = EvalOptions{};
    var i: usize = 2;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--model")) {
            i += 1;
            if (i >= args.len) return error.MissingArgumentValue;
            out.common.model = args[i];
        } else if (std.mem.eql(u8, arg, "--images")) {
            i += 1;
            if (i >= args.len) return error.MissingArgumentValue;
            out.images = args[i];
        } else if (std.mem.eql(u8, arg, "--labels")) {
            i += 1;
            if (i >= args.len) return error.MissingArgumentValue;
            out.labels = args[i];
        } else if (std.mem.eql(u8, arg, "--seed")) {
            i += 1;
            if (i >= args.len) return error.MissingArgumentValue;
            out.common.seed = try parseU64(args[i]);
        } else if (std.mem.eql(u8, arg, "--variations")) {
            i += 1;
            if (i >= args.len) return error.MissingArgumentValue;
            out.variations = try parseU32(args[i]);
        } else if (std.mem.eql(u8, arg, "--results")) {
            out.results = true;
        } else return error.InvalidArgument;
    }
    return out;
}

fn readRawImage(io: std.Io, path: []const u8) ![28][28]u8 {
    const dir = std.Io.Dir.cwd();
    const stat = try dir.statFile(io, path, .{});
    if (stat.size != 28 * 28) return error.InvalidImageSize;
    var file = try dir.openFile(io, path, .{});
    defer file.close(io);
    var buffer: [28 * 28]u8 = undefined;
    var reader_buffer: [1024]u8 = undefined;
    var reader = file.reader(io, &reader_buffer);
    try reader.interface.readSliceAll(&buffer);
    return @bitCast(buffer);
}

fn printPrediction(writer: *std.Io.Writer, prediction: u8, probabilities: *const [CLASS_COUNT]f32) !void {
    try writer.print("{{\"prediction\":{d},\"probabilities\":[", .{prediction});
    for (probabilities, 0..) |p, i| {
        if (i != 0) try writer.writeByte(',');
        try writer.print("{d}", .{p});
    }
    try writer.writeAll("]}\n");
}

fn printEvalResult(writer: *std.Io.Writer, image_index: u64, variation: ?u64, label: u8, prediction: u8, probabilities: *const [CLASS_COUNT]f32) !void {
    try writer.print("{{\"image\":{d},", .{image_index});
    if (variation) |v| try writer.print("\"variation\":{d},", .{v});
    try writer.print("\"label\":{d},\"prediction\":{d},\"probabilities\":[", .{ label, prediction });
    for (probabilities, 0..) |p, i| {
        if (i != 0) try writer.writeByte(',');
        try writer.print("{d}", .{p});
    }
    try writer.writeAll("]}\n");
}

fn printEvalAggregate(writer: *std.Io.Writer, image_index: u64, variations: u32, label: u8, prediction: u8, probabilities: *const [CLASS_COUNT]f32) !void {
    try writer.print("{{\"image\":{d},\"aggregate\":true,\"variations\":{d},\"label\":{d},\"prediction\":{d},\"probabilities\":[", .{ image_index, variations, label, prediction });
    for (probabilities, 0..) |p, i| {
        if (i != 0) try writer.writeByte(',');
        try writer.print("{d}", .{p});
    }
    try writer.writeAll("]}\n");
}

fn argmax(probabilities: *const [CLASS_COUNT]f32) u8 {
    var best: usize = 0;
    for (probabilities[1..], 1..) |p, i| {
        if (p > probabilities[best]) best = i;
    }
    return @intCast(best);
}

fn runPredict(io: std.Io, allocator: std.mem.Allocator, opts: PredictOptions, writer: *std.Io.Writer) !void {
    const runtime = try allocator.create(FastRuntime);
    defer allocator.destroy(runtime);
    try runtime.load(io, opts.common.model);
    const bytes = try readRawImage(io, opts.input.?);
    var probabilities: [CLASS_COUNT]f32 = undefined;

    if (opts.variations == 0) {
        if (opts.transform) |t| {
            const base = augment.fromBytes(&bytes);
            const transformed = augment.apply(&base, t, opts.common.seed);
            const prediction = runtime.model.predictFloats(&runtime.workspace, &transformed, &probabilities);
            try printPrediction(writer, prediction, &probabilities);
        } else {
            const prediction = runtime.model.predictBytes(&runtime.workspace, &bytes, &probabilities);
            try printPrediction(writer, prediction, &probabilities);
        }
        return;
    }

    const base = augment.fromBytes(&bytes);
    var sums = [_]f64{0} ** CLASS_COUNT;
    const started = std.Io.Clock.awake.now(io).nanoseconds;
    for (0..opts.variations) |v| {
        const transformed = augment.augmentDigits(&base, augment.seedFor(opts.common.seed, 0, v));
        const prediction = runtime.model.predictFloats(&runtime.workspace, &transformed, &probabilities);
        for (probabilities, 0..) |p, i| sums[i] += p;
        if (opts.results) {
            try writer.print("{{\"variation\":{d},", .{v});
            try writer.print("\"prediction\":{d},\"probabilities\":[", .{prediction});
            for (probabilities, 0..) |p, i| {
                if (i != 0) try writer.writeByte(',');
                try writer.print("{d}", .{p});
            }
            try writer.writeAll("]}\n");
        }
    }
    const elapsed_ns: i96 = std.Io.Clock.awake.now(io).nanoseconds - started;
    var mean_probabilities: [CLASS_COUNT]f32 = undefined;
    const inverse_variations = 1.0 / @as(f64, @floatFromInt(opts.variations));
    for (sums, 0..) |sum, i| mean_probabilities[i] = @floatCast(sum * inverse_variations);
    const prediction = argmax(&mean_probabilities);
    try writer.print("{{\"variations\":{d},\"prediction\":{d},\"elapsed_ns\":{d},\"ns_per_variation\":{d:.2},\"mean_probabilities\":[", .{
        opts.variations, prediction, elapsed_ns, @as(f64, @floatFromInt(elapsed_ns)) / @as(f64, @floatFromInt(opts.variations)),
    });
    for (mean_probabilities, 0..) |p, i| {
        if (i != 0) try writer.writeByte(',');
        try writer.print("{d}", .{p});
    }
    try writer.writeAll("]}\n");
}

fn runEval(io: std.Io, allocator: std.mem.Allocator, opts: EvalOptions, writer: *std.Io.Writer) !void {
    const runtime = try allocator.create(FastRuntime);
    defer allocator.destroy(runtime);
    try runtime.load(io, opts.common.model);
    var mnist = try Mnist.Iterator.init(io, opts.images, opts.labels, allocator);
    defer mnist.deinit(allocator);
    var probabilities: [CLASS_COUNT]f32 = undefined;
    var correct: u64 = 0;
    var rejected: u64 = 0;
    var evaluated: u64 = 0;
    var inferences: u64 = 0;
    const started = std.Io.Clock.awake.now(io).nanoseconds;
    var image_index: u64 = 0;
    while (mnist.next()) |item| : (image_index += 1) {
        if (opts.variations == 0) {
            const prediction = runtime.model.predictBytes(&runtime.workspace, item.image, &probabilities);
            correct += @intFromBool(prediction == item.label);
            rejected += @intFromBool(prediction == UNKNOWN_CLASS);
            evaluated += 1;
            inferences += 1;
            if (opts.results) try printEvalResult(writer, image_index, null, item.label, prediction, &probabilities);
        } else {
            const base = augment.fromBytes(item.image);
            var sums = [_]f64{0} ** CLASS_COUNT;
            for (0..opts.variations) |v| {
                const transformed = augment.augmentDigits(&base, augment.seedFor(opts.common.seed, image_index, v));
                const variation_prediction = runtime.model.predictFloats(&runtime.workspace, &transformed, &probabilities);
                for (probabilities, 0..) |p, i| sums[i] += p;
                inferences += 1;
                if (opts.results) try printEvalResult(writer, image_index, v, item.label, variation_prediction, &probabilities);
            }
            var mean_probabilities: [CLASS_COUNT]f32 = undefined;
            const inverse_variations = 1.0 / @as(f64, @floatFromInt(opts.variations));
            for (sums, 0..) |sum, i| mean_probabilities[i] = @floatCast(sum * inverse_variations);
            const prediction = argmax(&mean_probabilities);
            correct += @intFromBool(prediction == item.label);
            rejected += @intFromBool(prediction == UNKNOWN_CLASS);
            evaluated += 1;
            if (opts.results) try printEvalAggregate(writer, image_index, opts.variations, item.label, prediction, &mean_probabilities);
        }
    }
    const elapsed_ns: i96 = std.Io.Clock.awake.now(io).nanoseconds - started;
    try writer.print("{{\"images\":{d},\"variations_per_image\":{d},\"inferences\":{d},\"evaluated\":{d},\"correct\":{d},\"accuracy\":{d:.6},\"rejected\":{d},\"reject_rate\":{d:.6},\"elapsed_ns\":{d},\"ns_per_eval\":{d:.2},\"ns_per_inference\":{d:.2}}}\n", .{
        mnist.count,
        opts.variations,
        inferences,
        evaluated,
        correct,
        @as(f64, @floatFromInt(correct)) / @as(f64, @floatFromInt(evaluated)),
        rejected,
        @as(f64, @floatFromInt(rejected)) / @as(f64, @floatFromInt(evaluated)),
        elapsed_ns,
        @as(f64, @floatFromInt(elapsed_ns)) / @as(f64, @floatFromInt(evaluated)),
        @as(f64, @floatFromInt(elapsed_ns)) / @as(f64, @floatFromInt(inferences)),
    });
}

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    var stdout_buffer: [16 * 1024]u8 = undefined;
    var stdout_writer = std.Io.File.stdout().writer(init.io, &stdout_buffer);
    const writer = &stdout_writer.interface;
    defer writer.flush() catch {};

    if (args.len < 2) {
        usage();
        return error.MissingMode;
    }
    if (std.mem.eql(u8, args[1], "transforms")) {
        for (augment.transform_names) |name| try writer.print("{s}\n", .{name});
        return;
    }
    if (std.mem.eql(u8, args[1], "predict")) return runPredict(init.io, init.gpa, try parsePredict(args), writer);
    if (std.mem.eql(u8, args[1], "eval")) return runEval(init.io, init.gpa, try parseEval(args), writer);
    usage();
    return error.InvalidMode;
}

test "cli transform parser only accepts training transforms" {
    for (augment.transform_names) |name| try std.testing.expect(augment.Transform.parse(name) != null);
    try std.testing.expect(augment.Transform.parse("rotate90") == null);
    try std.testing.expect(augment.Transform.parse("invert") == null);
}
