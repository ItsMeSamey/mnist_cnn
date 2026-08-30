const std = @import("std");

pub fn printTestResults(comptime W: comptime_int, results: [W][W]u32) !void {
    var total: u32 = 0;
    var correct: u32 = 0;
    for (0..W) |actual| {
        for (0..W) |predicted| {
            total += results[actual][predicted];
            if (actual == predicted) correct += results[actual][predicted];
        }
    }
    if (total == 0) return error.NoTestResults;

    std.debug.print("samples={d} accuracy={d:.3}%\n", .{
        total,
        100.0 * @as(f64, @floatFromInt(correct)) / @as(f64, @floatFromInt(total)),
    });
    std.debug.print("       predicted\nactual ", .{});
    for (0..W) |i| std.debug.print(" {d:>5}", .{i});
    std.debug.print("\n", .{});
    for (0..W) |actual| {
        std.debug.print("{d:>6} ", .{actual});
        for (0..W) |predicted| std.debug.print(" {d:>5}", .{results[actual][predicted]});
        std.debug.print("\n", .{});
    }
}
