const std = @import("std");
const runtime_mod = @import("fast_model.zig");
const Mnist = @import("read_mnist.zig");

const FastRuntime = runtime_mod.FastRuntime;
const CLASS_COUNT = runtime_mod.CLASS_COUNT;
const UNKNOWN_CLASS = runtime_mod.UNKNOWN_CLASS;

const Options = struct {
    model: []const u8 = runtime_mod.MODEL_FILENAME,
    images: []const u8 = "datasets/t10k-images.idx3-ubyte",
    labels: []const u8 = "datasets/t10k-labels.idx1-ubyte",
};

fn parseArgs(args: []const [:0]const u8) !Options {
    var out = Options{};
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--model")) {
            i += 1;
            if (i >= args.len) return error.MissingArgumentValue;
            out.model = args[i];
        } else if (std.mem.eql(u8, arg, "--images")) {
            i += 1;
            if (i >= args.len) return error.MissingArgumentValue;
            out.images = args[i];
        } else if (std.mem.eql(u8, arg, "--labels")) {
            i += 1;
            if (i >= args.len) return error.MissingArgumentValue;
            out.labels = args[i];
        } else {
            return error.InvalidArgument;
        }
    }
    return out;
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const options = try parseArgs(args);

    const runtime = try init.gpa.create(FastRuntime);
    defer init.gpa.destroy(runtime);
    try runtime.load(io, options.model);

    var mnist = try Mnist.Iterator.init(io, options.images, options.labels, init.gpa);
    defer mnist.deinit(init.gpa);

    var matrix = [_][CLASS_COUNT]u32{[_]u32{0} ** CLASS_COUNT} ** 10;
    var probabilities: [CLASS_COUNT]f32 = undefined;
    var correct: u32 = 0;
    var rejected: u32 = 0;
    while (mnist.next()) |item| {
        const prediction = runtime.model.predictBytes(&runtime.workspace, item.image, &probabilities);
        matrix[item.label][prediction] += 1;
        if (prediction == item.label) correct += 1;
        if (prediction == UNKNOWN_CLASS) rejected += 1;
    }

    for (matrix, 0..) |row, digit| {
        std.debug.print("{d}: ", .{digit});
        for (row) |value| std.debug.print("{d} ", .{value});
        std.debug.print("\n", .{});
    }
    const total: f64 = @floatFromInt(mnist.count);
    std.debug.print("correct={d}/{d} accuracy={d:.4}%\n", .{ correct, mnist.count, @as(f64, @floatFromInt(correct)) * 100.0 / total });
    std.debug.print("false_reject={d}/{d} rate={d:.4}%\n", .{ rejected, mnist.count, @as(f64, @floatFromInt(rejected)) * 100.0 / total });
}
