const std = @import("std");
const cnn = @import("layers.zig");
const layers = @import("layers.zig");
const LayerTypeEnum = layers.LayerTypeEnum;

const SimpleResetterOptions = struct {
  min: comptime_float = -1.0,
  max: comptime_float = 1.0,
  epsilon: comptime_float = 1e-4,

  biases_min: comptime_float = -1.0,
  biases_max: comptime_float = 1.0,
  biases_epsilon: comptime_float = 1e-4,
};

pub fn getSimpleResetter(options: SimpleResetterOptions) (
  fn (comptime layer_type: LayerTypeEnum, rng: std.Random, self: anytype) void
) {
  return struct {
    fn getFloat(comptime F: type, rng: std.Random) F {
      const retval = rng.float(F) * (options.max - options.min) + options.min;
      return if (@abs(retval) < options.epsilon) options.epsilon * std.math.sign(retval) else retval;
    }

    fn getBiasFloat(comptime F: type, rng: std.Random) F {
      const retval = rng.float(F) * (options.biases_max - options.biases_min) + options.biases_min;
      return if (@abs(retval) < options.biases_epsilon) options.biases_epsilon * std.math.sign(retval) else retval;
    }

    pub fn reset(comptime layer_type: LayerTypeEnum, rng: std.Random, self: anytype) void {
      @setEvalBranchQuota(1000_000);
      const F = switch (layer_type) {
        .convolution => @TypeOf(self.bias),
        .dense => std.meta.Child(@TypeOf(self.biases)),
      };

      switch (layer_type) {
        .convolution => {
          for (0..self.filter.len) |i| {
            for (0..self.filter[0].len) |j| {
              self.filter[i][j] = getFloat(F, rng);
            }
          }

          self.bias = getBiasFloat(F, rng);
        },
        .dense => {
          for (0..self.weights.len) |i| {
            for (0..self.weights[0].len) |j| {
              self.weights[i][j] = getFloat(F, rng);
            }
          }

          for (0..self.biases.len) |i| {
            self.biases[i] = getBiasFloat(F, rng);
          }
        },
      }
    }
  }.reset;
}

// func should have the flollowing signature: `fn (typeenum: enum{weight, bias}, rng: std.Random, float_val: anytype) @TypeOf(float_val)`
pub fn getFuncApplier(func: anytype) (
  fn (comptime layer_type: LayerTypeEnum, rng: std.Random, self: anytype) void
) {
  return struct {
    pub fn reset(comptime layer_type: LayerTypeEnum, rng: std.Random, self: anytype) void {
      @setEvalBranchQuota(1000_000);
      switch (layer_type) {
        .convolution => {
          for (0..self.filter.len) |i| {
            for (0..self.filter[0].len) |j| {
              self.filter[i][j] = func(.weights, rng, self.filter[i][j]);
            }
          }
          self.bias = func(.bias, rng, self.bias);
        },
        .dense => {
          for (0..self.weights.len) |i| {
            for (0..self.weights[0].len) |j| {
              self.weights[i][j] = func(.weights, rng, self.weights[i][j]);
            }
          }
          for (0..self.biases.len) |i| {
            self.biases[i] = func(.bias, rng, self.biases[i]);
          }
        },
      }
    }
  }.reset;
}

// Reset weights that are less than half the average
pub fn getNudger(options: SimpleResetterOptions) (
  fn (comptime layer_type: LayerTypeEnum, rng: std.Random, self: anytype) void
) {
  return struct {
    fn nudge(comptime F: type, rng: std.Random, val: F) F {
      const retval = val + rng.float(F) * (options.max - options.min) + options.min;
      return if (@abs(retval) < options.epsilon) options.epsilon * std.math.sign(retval) else retval;
    }

    fn nudgeBias(comptime F: type, rng: std.Random, val: F) F {
      const retval = val + rng.float(F) * (options.biases_max - options.biases_min) + options.biases_min;
      return if (@abs(retval) < options.biases_epsilon) options.biases_epsilon * std.math.sign(retval) else retval;
    }

    pub fn reset(comptime layer_type: LayerTypeEnum, rng: std.Random, self: anytype) void {
      @setEvalBranchQuota(1000_000);
      const F = switch (layer_type) {
        .convolution => @TypeOf(self.bias),
        .dense => std.meta.Child(@TypeOf(self.biases)),
      };

      switch (layer_type) {
        .convolution => {
          for (0..self.filter.len) |i| {
            for (0..self.filter[0].len) |j| {
              self.filter[i][j] += nudge(F, rng, self.filter[i][j]);
            }
          }

          self.bias += nudgeBias(F, rng, self.bias);
        },
        .dense => {
          for (0..self.weights.len) |i| {
            for (0..self.weights[0].len) |j| {
              self.weights[i][j] += nudge(F, rng, self.weights[i][j]);
            }
          }

          for (0..self.biases.len) |i| {
            self.biases[i] += nudgeBias(F, rng, self.biases[i]);
          }
        },
      }
    }
  }.reset;
}

// Reset weights that are less than half the average
pub fn getUnsettler(options: SimpleResetterOptions) (
  fn (comptime layer_type: LayerTypeEnum, rng: std.Random, self: anytype) void
) {
  return struct {
    fn getFloat(comptime F: type, rng: std.Random) F {
      const retval = rng.float(F) * (options.max - options.min) + options.min;
      return if (@abs(retval) < options.epsilon) options.epsilon * std.math.sign(retval) else retval;
    }

    fn getBiasFloat(comptime F: type, rng: std.Random) F {
      const retval = rng.float(F) * (options.biases_max - options.biases_min) + options.biases_min;
      return if (@abs(retval) < options.biases_epsilon) options.biases_epsilon * std.math.sign(retval) else retval;
    }

    pub fn reset(comptime layer_type: LayerTypeEnum, rng: std.Random, self: anytype) void {
      @setEvalBranchQuota(1000_000);
      const F = switch (layer_type) {
        .convolution => @TypeOf(self.bias),
        .dense => std.meta.Child(@TypeOf(self.biases)),
      };

      switch (layer_type) {
        .convolution => {
          var avgabs: F = 0;
          const prod: F = @as(F, @floatFromInt(self.filter.len * self.filter[0].len)) * 2;
          for (0..self.filter.len) |i| {
            for (0..self.filter[0].len) |j| {
              avgabs += @abs(self.filter[i][j]) / prod;
            }
          }

          for (0..self.filter.len) |i| {
            for (0..self.filter[0].len) |j| {
              if (@abs(self.filter[i][j]) < avgabs) {
                self.filter[i][j] = getFloat(F, rng);
              }
            }
          }

          self.bias = getBiasFloat(F, rng);
        },
        .dense => {
          var avgabs_weights: F = 0;
          const prod_weights: F = @as(F, @floatFromInt(self.weights.len * self.weights[0].len)) * 2;
          for (0..self.weights.len) |i| {
            for (0..self.weights[0].len) |j| {
              avgabs_weights += @abs(self.weights[i][j]) / prod_weights;
            }
          }

          for (0..self.weights.len) |i| {
            for (0..self.weights[0].len) |j| {
              if (@abs(self.weights[i][j]) < avgabs_weights) {
                self.weights[i][j] = getFloat(F, rng);
              }
            }
          }

          var avgabs_biases: F = 0;
          const prod_biases: F = @as(F, @floatFromInt(self.biases.len)) * 2;
          for (0..self.biases.len) |i| {
            avgabs_biases += @abs(self.biases[i]) / prod_biases;
          }
          for (0..self.biases.len) |i| {
            if (@abs(self.biases[i]) < avgabs_biases) {
              self.biases[i] = getBiasFloat(F, rng);
            }
          }
        },
      }
    }
  }.reset;
}

