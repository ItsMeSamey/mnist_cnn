const std = @import("std");
const CNN = @import("nn/cnn.zig").CNN;
const meta = @import("nn/meta.zig");
const Layer = @import("nn/layers.zig");
const Logger = @import("nn/logger.zig");
const Loss = @import("nn/functions_loss.zig");
const Activation = @import("nn/functions_activate.zig");
const MNIST = @import("read_minst.zig");

const ConvoLayer = Layer.mergeArray([_]Layer.LayerType{
  Layer.getConvolver(4, 4, 1, 1, Activation.getPReLU(0.125)),
  Layer.getConvolver(2, 2, 2, 2, Activation.getPReLU(0.125)),
  Layer.getFlattener(),
  Layer.getDense(7*7, Activation.getPReLU(0.125)),
  Layer.getDense(10, Activation.getPReLU(0.125)),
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
          return learning_rate / @as(F, @floatFromInt(L.Layers.len));
        }
    };
    }
  }.f),

  Layer.getDense(100, Activation.getPReLU(0.125)),
  Layer.getDense(100, Activation.getPReLU(0.125)),
  Layer.getDense(50, Activation.getPReLU(0.125)),
  Layer.getDense(50, Activation.getPReLU(0.125)),
  Layer.getDense(10, Activation.NormalizeSquared),
});

const MNISTIterator = MNIST.GetMinstIterator(28, 28);

pub fn getTester(allocator: std.mem.Allocator) !cnn.Tester {
  var trainer: cnn.Trainer = undefined;

  if (try cnn.Tester.exists()) {
    try Logger.writer.print("Cnn model found, (r)etrain / (c)ontinue / (t)est > ", .{});
    try Logger.buffered.flush();

    const stdin = std.io.getStdIn().reader();
    const answer = try stdin.readByte();
    if (answer != 'r' and answer != 'c') {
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
  inline for (0..8) |i| {
    const equalized = MNIST.getEqualizerWrapped(mnist_iterator);
    trainer.train(equalized, .{
      .batch_size = @intCast(mnist_iterator.count/(10*(i+1)*(i+1))),
      .learning_rate = 1 / @exp2(@as(f64, @floatFromInt(i))),
    }, verbose);
  }

  inline for (0..8) |_i| {
    const i = 7-_i;
    const random = mnist_iterator.randomIterator(rng.random(), @intCast(mnist_iterator.count*2*(i+1)));
    const mutator = MNIST.getMutatorWrapped(random, .{.mutation_chance = 1});
    const equalized = MNIST.getEqualizerWrapped(mutator);
    trainer.train(equalized, .{
      .batch_size = @intCast(mnist_iterator.count/(10*(i+1)*(i+1))),
      .learning_rate = 1 / @exp2(@as(f64, @floatFromInt(_i))),
    }, verbose);
  }

  inline for (0..8) |i| {
    const random = mnist_iterator.randomIterator(rng.random(), @intCast(mnist_iterator.count*2*(i+1)));
    const equalized = MNIST.getEqualizerWrapped(random);
    trainer.train(equalized, .{
      .batch_size = @intCast(mnist_iterator.count/(10*(i+1)*(i+1))),
      .learning_rate = 1 / @exp2(@as(f64, @floatFromInt(i))),
    }, verbose);
  }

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

  const accuracy = tester.@"test"(mnist_test_iterator, false);
  Logger.writer.print(">>Final Accuracy: {d:.2}%\n", .{accuracy*100}) catch {};
  Logger.buffered.flush() catch {};

  const hybrid_accuracy = tester.hybridTest(rng.random(), mnist_test_iterator, false);
  Logger.writer.print(">>Hybrid Accuracy: {d:.2}%\n", .{hybrid_accuracy*100}) catch {};
  Logger.buffered.flush() catch {};
}

