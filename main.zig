const std = @import("std");
const CNN = @import("nn/cnn.zig").CNN;
const meta = @import("nn/meta.zig");
const Layer = @import("nn/layers.zig");
const Logger = @import("nn/logger.zig");
const Loss = @import("nn/functions_loss.zig");
const Activation = @import("nn/functions_activate.zig");
const Reset = @import("nn/functions_reset.zig");
const MNIST = @import("read_minst.zig");

const resetter = Reset.getNudger(.{
  .min = -0.1,
  .max = 0.1,
  .epsilon = 1e-4,

  .biases_min = -0.1,
  .biases_max = 0.1,
  .biases_epsilon = 1e-4,
});

// const resetter = Reset.getFuncApplier(struct {
//   fn change (typeenum: enum{weight, bias}, r: std.Random, float_val: anytype) @TypeOf(float_val) {
//     _ = typeenum;
//     if (@abs(float_val) >= 0.01) return float_val;
//     const f = r.float(@TypeOf(float_val)) * 100 - 50;
//     return if (@abs(f) < 0.01) 0.1 * std.math.sign(f) else f;
//   }
// }.change);

const ConvoLayer = Layer.mergeArray([_]Layer.LayerType{
  Layer.getConvolver(4, 4, 1, 1, .{.get_activator = Activation.getPReLU(0.125), .reset = resetter}),
  Layer.getConvolver(2, 2, 2, 2, .{.get_activator = Activation.getPReLU(0.125), .reset = resetter}),
  Layer.getFlattener(),
  Layer.getDense(7*7, .{.get_activator = Activation.getPReLU(0.125), .reset = resetter}),
  Layer.getDense(10, .{.get_activator = Activation.getPReLU(0.125), .reset = resetter}),
});

pub const cnn = CNN(f64, 28, 28, Loss.MeanSquaredError, [_]Layer.LayerType{
  Layer.getLRFnWrapped(Layer.mergeAny(.{
    ConvoLayer,
    ConvoLayer,
    ConvoLayer,
    ConvoLayer,
    ConvoLayer,
    ConvoLayer,
    ConvoLayer,
    ConvoLayer,
    ConvoLayer,
    ConvoLayer,
  }), struct {
    pub fn f(F: type, L: type) type {
      return struct {
        pub fn mutate(_: *@This(), learning_rate: F) F {
          _ = L; return learning_rate;
          // return learning_rate / @as(F, @floatFromInt(L.Layers.len));
        }
    };
    }
  }.f),

  Layer.getDense(100, .{.get_activator = Activation.getPReLU(0.125), .reset = resetter}),
  Layer.getDense(100, .{.get_activator = Activation.getPReLU(0.125), .reset = resetter}),
  Layer.getDense(50, .{.get_activator = Activation.getPReLU(0.125), .reset = resetter}),
  Layer.getDense(50, .{.get_activator = Activation.getPReLU(0.125), .reset = resetter}),
  Layer.getDense(10, .{.get_activator = Activation.NormalizeSquared, .reset = resetter}),
});

const MNISTIterator = MNIST.GetMinstIterator(28, 28);

pub fn getTester(allocator: std.mem.Allocator) !cnn.Tester {
  var trainer: cnn.Trainer = undefined;

  if (try cnn.Tester.exists()) {
    try Logger.writer.print("Cnn model found, (r)etrain / (c)ontinue / (u)nsettle / (t)est > ", .{});
    try Logger.buffered.flush();

    const stdin = std.io.getStdIn().reader();
    const answer = try stdin.readByte();
    if (answer != 'r' and answer != 'c' and answer != 'u') {
      if (answer != 't') {
        try Logger.writer.print("Invalid answer, exiting...\n", .{});
        try Logger.buffered.flush();
        return std.posix.exit(1);
      }
      return try cnn.Tester.load();
    } else if (answer == 'c') {
      try Logger.writer.print("Continuing training...\n", .{});
      const tester = try cnn.Tester.load();
      trainer = tester.toTrainer();
    } else if (answer == 'u') {
      try Logger.writer.print("Unsettingting...\n", .{});
      const tester = try cnn.Tester.load();
      trainer = tester.toTrainer();
      trainer.reset(rng.random());
    } else {
      trainer.reset(rng.random());
    }
  } else {
    trainer.reset(rng.random());
  }
  Logger.writer.print("Training Started ...\n", .{}) catch {};
  Logger.buffered.flush() catch {};

  var mnist_iterator = try MNISTIterator.init("./datasets/train-images.idx3-ubyte", "./datasets/train-labels.idx1-ubyte", allocator);
  defer mnist_iterator.free(allocator);

  const verbose = true;

  // inline for (0..8) |i| {
  //   const equalized = MNIST.getEqualizerWrapped(mnist_iterator);
  //   trainer.train(equalized, .{
  //     .batch_size = @intCast(mnist_iterator.count/(10*(i+1)*(i+1))),
  //     .learning_rate = 1 / @exp2(@as(f64, @floatFromInt(i))),
  //   }, verbose);
  // }

  inline for (0..8) |_i| {
    const i = 7-_i;
    const random = mnist_iterator.randomIterator(rng.random(), @intCast(mnist_iterator.count*3));
    // const mutator_prev = MNIST.getMutatorWrapped(random, .{.mutation_chance = 1});
    const mutator = MNIST.getMutatorWrapped(random, .{.mutation_chance = 1, .always_all = false});
    const equalized = MNIST.getEqualizerWrapped(mutator);
    trainer.train(equalized, .{
      .batch_size = @intCast(mnist_iterator.count/(10*(i+1)*(i+1))),
      .learning_rate = 1,
    }, verbose);
  }

  // inline for (0..8) |i| {
  //   const random = mnist_iterator.randomIterator(rng.random(), @intCast(mnist_iterator.count*2));
  //   const equalized = MNIST.getEqualizerWrapped(random);
  //   trainer.train(equalized, .{
  //     .batch_size = @intCast(mnist_iterator.count/(10*(i+1)*(i+1))),
  //     .learning_rate = 1 / @exp2(@as(f64, @floatFromInt(i))),
  //   }, verbose);
  // }

  const tester = trainer.toTester();
  try tester.save();
  return tester;
}

var rng = std.Random.DefaultPrng.init(0);
var gpa: std.heap.GeneralPurposeAllocator(.{}) = .{};

pub fn main() !void {
  try std.fs.cwd().writeFile(.{
    .sub_path = std.fmt.comptimePrint("model_{x}.json", .{cnn.cnn_hash}),
    .data = meta.printLayout(cnn.Tester, .{}),
  });
  try Logger.writer.print("Hash: {x}\n", .{cnn.cnn_hash});

  const allocator = gpa.allocator();
  const tester = try getTester(allocator);

  Logger.writer.print("Testing...\n", .{}) catch {};
  Logger.buffered.flush() catch {};

  var mnist_test_iterator = try MNISTIterator.init("./datasets/t10k-images.idx3-ubyte", "./datasets/t10k-labels.idx1-ubyte", allocator);
  defer mnist_test_iterator.free(allocator);

  const results = tester.@"test"(mnist_test_iterator, false);
  Logger.writer.print(">>Final Accuracy results\n", .{}) catch {};
  Logger.printTestResults(results.len, results, Logger.writer) catch {};
  Logger.buffered.flush() catch {};

  // const hybrid_accuracy = tester.hybridTest(rng.random(), mnist_test_iterator, false);
  // Logger.writer.print(">>Hybrid Accuracy: {d:.2}%\n", .{hybrid_accuracy*100}) catch {};
  // Logger.buffered.flush() catch {};
}

