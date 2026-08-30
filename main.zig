const std = @import("std");
const cnn = @import("model.zig").cnn;
const FastModel = @import("fast_model.zig").FastModel;
const FastRuntime = @import("fast_model.zig").FastRuntime;
const MNIST = @import("read_minst.zig");
const Logger = @import("nn/logger.zig");

const MNISTIterator = MNIST.GetMinstIterator(28, 28);
const Mode = enum { evaluate, retrain, continue_run };

comptime {
    if (!std.mem.eql(u8, cnn.cnn_filename, FastModel.model_filename))
        @compileError("fast runtime model filename does not match training model");
    if (@sizeOf(cnn.Tester) != FastModel.serialized_model_bytes)
        @compileError("fast runtime serialized model size does not match training model");
}

fn parseMode(args: []const [:0]const u8) !Mode {
    var mode: Mode = .evaluate;
    for (args[1..]) |arg| {
        if (std.mem.eql(u8, arg, "--train")) {
            mode = .retrain;
        } else if (std.mem.eql(u8, arg, "--continue")) {
            mode = .continue_run;
        } else if (std.mem.eql(u8, arg, "--test")) {
            mode = .evaluate;
        } else {
            return error.InvalidArgument;
        }
    }
    return mode;
}

fn trainModel(io: std.Io, allocator: std.mem.Allocator, mode: Mode, runtime: *FastRuntime) !void {
    const trainer = try allocator.create(cnn.Trainer);
    defer allocator.destroy(trainer);

    if (mode == .continue_run) {
        if (!try cnn.Tester.exists(io)) return error.ModelNotFound;
        const tester = try allocator.create(cnn.Tester);
        defer allocator.destroy(tester);
        try cnn.Tester.loadInto(io, tester);
        tester.toTrainerInto(trainer);
    } else {
        var init_prng = std.Random.DefaultPrng.init(0x3b69_2d7f_4a51_88c1);
        trainer.reset(init_prng.random());
    }

    var mnist = try MNISTIterator.init(io, "datasets/train-images.idx3-ubyte", "datasets/train-labels.idx1-ubyte", allocator);
    defer mnist.free(allocator);
    var prng = std.Random.DefaultPrng.init(0x8f6d_53b1_17a9_c2e5);

    inline for (0..8) |_phase| {
        const phase = 7 - _phase;
        const random = mnist.randomIterator(prng.random(), mnist.count * 3);
        const mutated = MNIST.getMutatorWrapped(random, .{
            .mutation_chance = 1,
            .keep_original = true,
            .always_all = false,
        });
        const equalized = MNIST.getEqualizerWrapped(mutated);
        trainer.train(equalized, .{
            .batch_size = @intCast(@max(1, @as(u64, mnist.count) / (10 * (phase + 1) * (phase + 1)))),
            .learning_rate = 1,
        }, true);
    }

    const tester = try allocator.create(cnn.Tester);
    defer allocator.destroy(tester);
    trainer.toTesterInto(tester);
    try tester.save(io);
    runtime.model.initFrom(tester);
    runtime.prepare();
}

fn testFast(model: *const FastModel, workspace: *FastModel.Workspace, iterator_ro: anytype) [10][10]u32 {
    var results = [_][10]u32{[_]u32{0} ** 10} ** 10;
    var iterator = iterator_ro;
    var scores: [10]f32 = undefined;
    while (iterator.next()) |next| {
        const guess = model.predictBytes(workspace, next.image, &scores);
        results[next.label][guess] += 1;
    }
    return results;
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const mode = try parseMode(args);

    const runtime = try init.gpa.create(FastRuntime);
    defer init.gpa.destroy(runtime);

    switch (mode) {
        .retrain, .continue_run => try trainModel(io, init.gpa, mode, runtime),
        .evaluate => {
            if (!try cnn.Tester.exists(io)) return error.ModelNotFound;
            try runtime.load(io);
        },
    }

    var mnist_test = try MNISTIterator.init(io, "datasets/t10k-images.idx3-ubyte", "datasets/t10k-labels.idx1-ubyte", init.gpa);
    defer mnist_test.free(init.gpa);
    const results = testFast(&runtime.model, &runtime.workspace, mnist_test);
    try Logger.printTestResults(results.len, results);
}
