const std = @import("std");
const CNN = @import("cnn.zig").CNN;
const meta = @import("meta.zig");
const Layer = @import("layers.zig");
const logger = @import("logger.zig");
const MNIST = @import("read_minst.zig");
const Loss = @import("functions_loss.zig");
const Activation = @import("functions_activate.zig");

pub const cnn = CNN(f64, 28, 28, Loss.MeanSquaredError, [_]Layer.LayerType{
  Layer.getLRFnWrapped(Layer.mergeAny(.{
    Layer.mergeArray([_]Layer.LayerType{
      Layer.getConvolver(4, 4, 1, 1, Activation.getPReLU(0.125)),
      Layer.getConvolver(2, 2, 2, 2, Activation.getPReLU(0.125)),
      Layer.getFlattener(),
      Layer.getDense(7*7, Activation.getPReLU(0.125)),
      Layer.getDense(10, Activation.getPReLU(0.125)),
    }),
    Layer.mergeArray([_]Layer.LayerType{
      Layer.getConvolver(4, 4, 1, 1, Activation.getPReLU(0.125)),
      Layer.getConvolver(2, 2, 2, 2, Activation.getPReLU(0.125)),
      Layer.getFlattener(),
      Layer.getDense(7*7, Activation.getPReLU(0.125)),
      Layer.getDense(10, Activation.getPReLU(0.125)),
    }),
    Layer.mergeArray([_]Layer.LayerType{
      Layer.getConvolver(4, 4, 1, 1, Activation.getPReLU(0.125)),
      Layer.getConvolver(2, 2, 2, 2, Activation.getPReLU(0.125)),
      Layer.getFlattener(),
      Layer.getDense(7*7, Activation.getPReLU(0.125)),
      Layer.getDense(10, Activation.getPReLU(0.125)),
    }),
    Layer.mergeArray([_]Layer.LayerType{
      Layer.getConvolver(4, 4, 1, 1, Activation.getPReLU(0.125)),
      Layer.getConvolver(2, 2, 2, 2, Activation.getPReLU(0.125)),
      Layer.getFlattener(),
      Layer.getDense(7*7, Activation.getPReLU(0.125)),
      Layer.getDense(10, Activation.getPReLU(0.125)),
    }),
    Layer.mergeArray([_]Layer.LayerType{
      Layer.getConvolver(4, 4, 1, 1, Activation.getPReLU(0.125)),
      Layer.getConvolver(2, 2, 2, 2, Activation.getPReLU(0.125)),
      Layer.getFlattener(),
      Layer.getDense(7*7, Activation.getPReLU(0.125)),
      Layer.getDense(10, Activation.getPReLU(0.125)),
    }),
    Layer.mergeArray([_]Layer.LayerType{
      Layer.getConvolver(4, 4, 1, 1, Activation.getPReLU(0.125)),
      Layer.getConvolver(2, 2, 2, 2, Activation.getPReLU(0.125)),
      Layer.getFlattener(),
      Layer.getDense(7*7, Activation.getPReLU(0.125)),
      Layer.getDense(10, Activation.getPReLU(0.125)),
    }),
    Layer.mergeArray([_]Layer.LayerType{
      Layer.getConvolver(4, 4, 1, 1, Activation.getPReLU(0.125)),
      Layer.getConvolver(2, 2, 2, 2, Activation.getPReLU(0.125)),
      Layer.getFlattener(),
      Layer.getDense(7*7, Activation.getPReLU(0.125)),
      Layer.getDense(10, Activation.getPReLU(0.125)),
    }),
    Layer.mergeArray([_]Layer.LayerType{
      Layer.getConvolver(4, 4, 1, 1, Activation.getPReLU(0.125)),
      Layer.getConvolver(2, 2, 2, 2, Activation.getPReLU(0.125)),
      Layer.getFlattener(),
      Layer.getDense(7*7, Activation.getPReLU(0.125)),
      Layer.getDense(10, Activation.getPReLU(0.125)),
    }),
    Layer.mergeArray([_]Layer.LayerType{
      Layer.getConvolver(4, 4, 1, 1, Activation.getPReLU(0.125)),
      Layer.getConvolver(2, 2, 2, 2, Activation.getPReLU(0.125)),
      Layer.getFlattener(),
      Layer.getDense(7*7, Activation.getPReLU(0.125)),
      Layer.getDense(10, Activation.getPReLU(0.125)),
    }),
    Layer.mergeArray([_]Layer.LayerType{
      Layer.getConvolver(4, 4, 1, 1, Activation.getPReLU(0.125)),
      Layer.getConvolver(2, 2, 2, 2, Activation.getPReLU(0.125)),
      Layer.getFlattener(),
      Layer.getDense(7*7, Activation.getPReLU(0.125)),
      Layer.getDense(10, Activation.getPReLU(0.125)),
    }),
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
    try logger.writer.print("Cnn model found, (r)etrain / (c)ontinue / (t)est > ", .{});
    try logger.buffered.flush();

    const stdin = std.io.getStdIn().reader();
    const answer = try stdin.readByte();
    if (answer != 'r' and answer != 'c') {
      if (answer != 't') {
        try logger.writer.print("Invalid answer, exiting...\n", .{});
        try logger.buffered.flush();
        return std.posix.exit(1);
      }
      return try cnn.Tester.load();
    }
    if (answer == 'c') {
      try logger.writer.print("Continuing training...\n", .{});
      try logger.buffered.flush();
      const tester = try cnn.Tester.load();
      trainer = tester.toTrainer();
    }
  }
  logger.writer.print("Training Started ...\n", .{}) catch {};
  logger.buffered.flush() catch {};

  trainer.reset(rng.random());

  var mnist_iterator = try MNISTIterator.init("./datasets/train-images.idx3-ubyte", "./datasets/train-labels.idx1-ubyte", allocator);
  defer mnist_iterator.free(allocator);

  inline for (0..8) |_i| {
    const i = 7-_i;
    const random = mnist_iterator.randomIterator(rng.random(), @intCast(mnist_iterator.count*2*(i+1)));
    const mutator = MNIST.getMutatorWrapped(random, .{.mutation_chance = 1});
    const equalized = MNIST.getEqualizerWrapped(mutator);
    trainer.train(equalized, .{
      .batch_size = @intCast(mnist_iterator.count/(10*(i+1)*(i+1))),
      .learning_rate = 1 / @exp2(@as(f64, @floatFromInt(_i))),
    }, true);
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
  try logger.writer.print("Hash: {x}\n", .{cnn.cnn_hash});

  const allocator = gpa.allocator();
  const tester = try getTester(allocator);

  logger.writer.print("Testing...\n", .{}) catch {};
  logger.buffered.flush() catch {};

  var mnist_test_iterator = try MNISTIterator.init("./datasets/t10k-images.idx3-ubyte", "./datasets/t10k-labels.idx1-ubyte", allocator);
  defer mnist_test_iterator.free(allocator);

  const accuracy = tester.@"test"(mnist_test_iterator, false);
  logger.writer.print(">>Final Accuracy: {d:.3}%\n", .{accuracy*100}) catch {};
  logger.buffered.flush() catch {};
}

