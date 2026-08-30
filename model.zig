const std = @import("std");
const CNN = @import("nn/cnn.zig").CNN;
const Layer = @import("nn/layers.zig");
const Loss = @import("nn/functions_loss.zig");
const Activation = @import("nn/functions_activate.zig");
const Reset = @import("nn/functions_reset.zig");

const resetter = Reset.getSimpleResetter(.{
    .min = -0.1,
    .max = 0.1,
    .epsilon = 1e-4,
    .biases_min = -0.1,
    .biases_max = 0.1,
    .biases_epsilon = 1e-4,
});

const Branch = Layer.mergeArray([_]Layer.LayerType{
    Layer.getConvolver(4, 4, 1, 1, .{ .get_activator = Activation.getPReLU(0.125), .reset = resetter }),
    Layer.getConvolver(2, 2, 2, 2, .{ .get_activator = Activation.getPReLU(0.125), .reset = resetter }),
    Layer.getFlattener(),
    Layer.getDense(7 * 7, .{ .get_activator = Activation.getPReLU(0.125), .reset = resetter }),
    Layer.getDense(10, .{ .get_activator = Activation.getPReLU(0.125), .reset = resetter }),
});

pub const cnn = CNN(f64, 28, 28, Loss.MeanSquaredError, [_]Layer.LayerType{
    Layer.getLRFnWrapped(Layer.mergeAny(.{
        Branch, Branch, Branch, Branch, Branch,
        Branch, Branch, Branch, Branch, Branch,
    }), struct {
        pub fn f(F: type, L: type) type {
            return struct {
                pub fn mutate(_: *@This(), learning_rate: F) F {
                    _ = L;
                    return learning_rate;
                }
            };
        }
    }.f),
    Layer.getDense(100, .{ .get_activator = Activation.getPReLU(0.125), .reset = resetter }),
    Layer.getDense(100, .{ .get_activator = Activation.getPReLU(0.125), .reset = resetter }),
    Layer.getDense(50, .{ .get_activator = Activation.getPReLU(0.125), .reset = resetter }),
    Layer.getDense(50, .{ .get_activator = Activation.getPReLU(0.125), .reset = resetter }),
    Layer.getDense(10, .{ .get_activator = Activation.NormalizeSquared, .reset = resetter }),
});
