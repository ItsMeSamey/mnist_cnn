const std = @import("std");
const LayerTypeEnum = @import("layers.zig").LayerTypeEnum;

const SimpleResetterOptions = struct {
    min: comptime_float = -1.0,
    max: comptime_float = 1.0,
    epsilon: comptime_float = 1e-4,
    biases_min: comptime_float = -1.0,
    biases_max: comptime_float = 1.0,
    biases_epsilon: comptime_float = 1e-4,
};

pub fn getSimpleResetter(options: SimpleResetterOptions) (fn (comptime layer_type: LayerTypeEnum, rng: std.Random, self: anytype) void) {
    return struct {
        fn randomNonZero(comptime F: type, rng: std.Random, min: comptime_float, max: comptime_float, epsilon: comptime_float) F {
            const value = rng.float(F) * @as(F, max - min) + @as(F, min);
            if (@abs(value) >= @as(F, epsilon)) return value;
            return if (value < 0) -@as(F, epsilon) else @as(F, epsilon);
        }

        pub fn reset(comptime layer_type: LayerTypeEnum, rng: std.Random, self: anytype) void {
            switch (layer_type) {
                .convolution => {
                    const F = @TypeOf(self.bias);
                    for (&self.filter) |*row| {
                        for (row) |*weight| weight.* = randomNonZero(F, rng, options.min, options.max, options.epsilon);
                    }
                    self.bias = randomNonZero(F, rng, options.biases_min, options.biases_max, options.biases_epsilon);
                },
                .dense => {
                    const F = std.meta.Child(@TypeOf(self.biases));
                    for (&self.weights) |*row| {
                        for (row) |*weight| weight.* = randomNonZero(F, rng, options.min, options.max, options.epsilon);
                    }
                    for (&self.biases) |*bias| bias.* = randomNonZero(F, rng, options.biases_min, options.biases_max, options.biases_epsilon);
                },
            }
        }
    }.reset;
}
