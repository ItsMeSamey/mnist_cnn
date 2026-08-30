const std = @import("std");

pub fn getPReLU(alpha: comptime_float) fn (LEN: comptime_int, F: type) type {
    std.debug.assert(alpha != 1);
    return struct {
        pub fn PReLU(LEN: comptime_int, F: type) type {
            return struct {
                pub fn forward(input: *const [LEN]F, output: *[LEN]F) void {
                    inline for (0..LEN) |i| {
                        output[i] = if (input[i] < 0) input[i] * @as(F, alpha) else input[i];
                    }
                }

                pub fn backward(
                    derivative: *const [LEN]F,
                    cache_in: if (alpha < 0) *const [LEN]F else void,
                    cache_out: *const [LEN]F,
                    output: *[LEN]F,
                ) void {
                    inline for (0..LEN) |i| {
                        if (alpha < 0) {
                            output[i] = if (cache_in[i] < 0) @as(F, alpha) * derivative[i] else derivative[i];
                        } else {
                            output[i] = if (cache_out[i] < 0) @as(F, alpha) * derivative[i] else derivative[i];
                        }
                    }
                }
            };
        }
    }.PReLU;
}

pub fn NormalizeSquared(LEN: comptime_int, F: type) type {
    return struct {
        pub fn forward(input: *const [LEN]F, output: *[LEN]F) void {
            var sum: F = 0;
            inline for (0..LEN) |i| {
                output[i] = input[i] * input[i];
                sum += output[i];
            }
            inline for (0..LEN) |i| output[i] /= sum;
        }

        pub fn backward(derivative: *const [LEN]F, cache_in: *const [LEN]F, cache_out: *const [LEN]F, output: *[LEN]F) void {
            inline for (0..LEN) |i| {
                output[i] = 2 * (cache_out[i] / cache_in[i]) * (1 - cache_out[i]) * derivative[i];
            }
        }
    };
}
