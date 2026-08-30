const std = @import("std");
const meta = @import("meta.zig");
const Layers = @import("layers.zig");

const getMaximalIndex = meta.getMaximalIndex;

pub fn CNN(
    F: type,
    height: comptime_int,
    width: comptime_int,
    loss_gen: fn (LEN: comptime_int, F: type) type,
    layers: anytype,
) type {
    @setEvalBranchQuota(1_000_000);
    const mergedTrainer = Layers.mergeAny(layers)(F, true, height, width);
    const mergedTester = Layers.mergeAny(layers)(F, false, height, width);
    std.debug.assert(mergedTrainer.height == 1);
    std.debug.assert(mergedTester.height == 1 and mergedTester.width == mergedTrainer.width);

    return struct {
        pub const OutputWidth = mergedTrainer.width;
        const LossFn = loss_gen(OutputWidth, F);
        pub const Gradient = mergedTrainer.layer.Gradient;

        pub const Trainer = struct {
            layer: mergedTrainer.layer,

            pub fn toTesterInto(self: *const @This(), retval: *Tester) void {
                meta.copyData(retval, self);
            }

            pub inline fn forward(self: *@This(), input: *[height][width]F, output: *[1][OutputWidth]F) void {
                self.layer.forward(@ptrCast(input), @ptrCast(output));
            }

            pub fn backward(self: *@This(), input: *[height][width]F, output: *[1][OutputWidth]F, target: u8, gradient: *Gradient) void {
                var derivative: [OutputWidth]F = undefined;
                LossFn.backward(&output[0], target, &derivative);
                self.layer.backward(@ptrCast(input), @ptrCast(output), undefined, @ptrCast(&derivative), gradient, false);
            }

            pub fn reset(self: *@This(), rng: std.Random) void {
                self.layer.reset(rng);
            }

            pub const Options = struct {
                batch_size: u32,
                learning_rate: F,
            };

            pub fn train(self: *@This(), iterator_readonly: anytype, options: Options, comptime verbose: bool) void {
                var iterator = iterator_readonly;
                var input_buf: [height][width]F = undefined;
                var output_buf: [1][OutputWidth]F = undefined;
                var gradients: Gradient = undefined;
                var step: usize = 0;

                while (iterator.hasNext()) {
                    step += 1;
                    gradients.reset();
                    var n: u32 = 0;
                    var gross_loss: F = 0;

                    while (n < options.batch_size) : (n += 1) {
                        const next = iterator.next() orelse break;
                        normalizeInput(next.image, &input_buf);
                        self.forward(&input_buf, &output_buf);
                        self.backward(&input_buf, &output_buf, next.label, &gradients);
                        if (verbose) gross_loss += LossFn.forward(&output_buf[0], next.label);
                    }
                    if (n == 0) break;
                    self.layer.applyGradient(&gradients, options.learning_rate / @as(F, @floatFromInt(n)));

                    if (verbose and (step == 1 or step % 32 == 0 or !iterator.hasNext())) {
                        std.debug.print("batch={d} samples={d} mean_loss={d:.5}\n", .{
                            step,
                            n,
                            gross_loss / @as(F, @floatFromInt(n)),
                        });
                    }
                }
            }
        };

        pub const Tester = struct {
            layer: mergedTester.layer,

            pub fn save(self: *const @This(), io: std.Io) !void {
                try std.Io.Dir.cwd().writeFile(io, .{
                    .sub_path = cnn_filename,
                    .data = std.mem.asBytes(self),
                });
            }

            pub fn exists(io: std.Io) !bool {
                std.Io.Dir.cwd().access(io, cnn_filename, .{}) catch |err| return switch (err) {
                    error.FileNotFound => false,
                    else => err,
                };
                return true;
            }

            pub fn loadInto(io: std.Io, retval: *@This()) !void {
                const bytes = std.mem.asBytes(retval);
                const stat = try std.Io.Dir.cwd().statFile(io, cnn_filename, .{});
                if (stat.size != bytes.len) return error.InvalidFile;
                const read = try std.Io.Dir.cwd().readFile(io, cnn_filename, bytes);
                if (read.len != bytes.len) return error.ReadFileTooShort;
            }

            pub fn toTrainerInto(self: *const @This(), retval: *Trainer) void {
                meta.copyData(retval, self);
            }

            pub inline fn forward(self: *const @This(), input: *[height][width]F, output: *[1][OutputWidth]F) void {
                self.layer.forward(@ptrCast(input), @ptrCast(output));
            }

            pub fn predictBytes(self: *const @This(), input: *const [height][width]u8, output: *[OutputWidth]F) u8 {
                var input_buf: [height][width]F = undefined;
                normalizeInput(input, &input_buf);
                self.forward(&input_buf, @ptrCast(output));
                return @intCast(getMaximalIndex(output));
            }

            pub fn @"test"(self: *const @This(), iterator_ro: anytype, comptime verbose: bool) [OutputWidth][OutputWidth]u32 {
                var results = [_][OutputWidth]u32{[_]u32{0} ** OutputWidth} ** OutputWidth;
                var iterator = iterator_ro;
                var output: [OutputWidth]F = undefined;
                var n: usize = 0;
                while (iterator.next()) |next| {
                    n += 1;
                    const guess = self.predictBytes(next.image, &output);
                    results[next.label][guess] += 1;
                    if (verbose and n % 1000 == 0) std.debug.print("tested {d}\n", .{n});
                }
                return results;
            }
        };

        fn normalizeInput(input: *const [height][width]u8, output: *[height][width]F) void {
            const scale: F = 1.0 / 255.0;
            for (0..height) |y| {
                for (0..width) |x| output[y][x] = @as(F, @floatFromInt(input[y][x])) * scale;
            }
        }

        pub const cnn_hash = meta.typeLayoutHash(mergedTester.layer);
        pub const cnn_filename = std.fmt.comptimePrint("model_{x}.cnn", .{cnn_hash});
    };
}
