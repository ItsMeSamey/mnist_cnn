pub fn MeanSquaredError(LEN: comptime_int, F: type) type {
    return struct {
        pub fn forward(predictions: *const [LEN]F, target: u8) F {
            var sum: F = 0;
            inline for (0..LEN) |i| {
                const error_value = predictions[i] - if (i == target) @as(F, 1) else @as(F, 0);
                sum += error_value * error_value;
            }
            return sum / @as(F, @floatFromInt(LEN));
        }

        pub fn backward(predictions: *const [LEN]F, target: u8, output: *[LEN]F) void {
            inline for (0..LEN) |i| {
                output[i] = 2 * (predictions[i] - if (i == target) @as(F, 1) else @as(F, 0));
            }
        }
    };
}
