const std = @import("std");
const builtin = @import("builtin");

const debug = false;
const allowed = .{
  .ok = true, // hack to make this always a struct
  // .@"cnn.zig" = true,
  // .@"layers.zig" = true,
  // .@"functions.zig" = true,
  // .@"read_minst.zig" = true,
};

fn isAllowed(comptime src: *const std.builtin.SourceLocation) bool {
  inline for (@typeInfo(@TypeOf(allowed)).@"struct".fields) |field| {
    if (comptime !std.mem.eql(u8, field.name, src.file)) continue;
    const val = @field(allowed, field.name);
    if (@TypeOf(val) == bool) return val;

    inline for (@typeInfo(@TypeOf(val)).@"struct".fields) |field2| {
      if (comptime !std.mem.eql(u8, field2.name, src.fn_name)) continue;
      return @field(val, field2.name);
    }
  }
  return false;
}

var gpa: if (debug) std.heap.GeneralPurposeAllocator(.{}) else void = .{};
var donemap: if (debug) std.AutoHashMap(usize, void) else void = undefined;
pub fn init() void {
  if (debug) {
    donemap = @TypeOf(donemap).init(gpa.allocator());
  }
}

const stdout = std.io.getStdOut().writer();
pub var buffered = std.io.bufferedWriter(stdout);
pub const writer = buffered.writer().any();

fn printSrc(src: *const std.builtin.SourceLocation) void {
  writer.print("{s}:{d}:{d} -> {s}", .{ src.file, src.line, src.column, src.fn_name }) catch {};
}

pub fn log(comptime src: *const std.builtin.SourceLocation, comptime format: []const u8, args: anytype) void {
  if (debug) {
    if (!isAllowed(src)) {
      const gp = donemap.getOrPut(@intFromPtr(src)) catch return;
      if (gp.found_existing) return;
      writer.print("!! ", .{}) catch {};
      printSrc(src);
      writer.print("\n", .{}) catch {};
    } else {
      writer.print(">> ", .{}) catch {};
      printSrc(src);
      writer.print("\n", .{}) catch {};
      writer.print(format, args) catch {};
    }
  } else {
    if (!isAllowed(src)) return;
    writer.print(format, args) catch {};
  }
  buffered.flush() catch {};
}


pub fn lognoflush(comptime src: *const std.builtin.SourceLocation, comptime format: []const u8, args: anytype) void {
  if (!isAllowed(src)) return;
  writer.print(format, args) catch {};
  flushlog(src);
}

pub fn flushlog(comptime src: *const std.builtin.SourceLocation) void {
  if (!isAllowed(src)) return;
  buffered.flush() catch {};
}

pub fn printImage(img: anytype) void {
  const ascii_chars = [_]u8{
    ' ', '.', ',', '\'', ':', '`', 't', '-', '_', '!', 'i', 'l', '|', ';',
    'f', 'j', 'r', 'c', 's', '(', ')', '{', '}', '[', ']', '<', '>', '/', '\\', '1',
    '+', '=', '~', '*', 'n', 'u', 'v', 'x', 'y', 'z', '2', '3', '4', '5', '6', '7',
    'a', 'e', 'o', 'w', 'k', 'h', 'p', 'q', 'd', 'b', '9', '0',
    'A', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
    'P', 'R', 'Q', 'D', 'B',
    'H', 'K', 'L',
    '#',
    '@', '%', '&', '$'
  };
  const num_chars = ascii_chars.len;
  if (img.len == 0 or img[0].len == 0) return;

  comptime var T = @TypeOf(img);
  if (comptime @typeInfo(T) == .pointer) T = std.meta.Child(T);
  T = std.meta.Child(std.meta.Child(T));
  var min_val: T = img[0][0];
  var max_val: T = img[0][0];

  for (img) |row| {
    for (row) |item| {
      if (item < min_val) {
        min_val = item;
      } else if (item > max_val) {
        max_val = item;
      }
    }
  }

  const print = if (builtin.is_test) std.debug.print else struct {
    pub fn print(comptime fmt: []const u8, args: anytype) void {
      log(&@src(), fmt, args);
    }
  }.print;

  const diff = max_val - min_val;
  const factor = @as(f32, @floatFromInt(ascii_chars.len - 1)) / @as(f32, if (@typeInfo(T) == .float) @floatCast(diff) else @floatFromInt(diff));
  if (min_val == max_val) {
    for (img) |row| {
      for (row) |_| {
        print("{c}", .{ascii_chars[num_chars/2]});
      }
      print("\n", .{});
    }
    return;
  }

  for (img) |row| {
    for (row) |item| {
      const index_float = factor * @as(f32, if (@typeInfo(T) == .float) @floatCast(item - min_val) else @floatFromInt(item - min_val));
      print("{c}", .{ascii_chars[@intFromFloat(@round(index_float))]});
    }
    print("\n", .{});
  }
}

pub fn printTestResults(comptime W: comptime_int, results: [W][W]u32, writer_: std.io.AnyWriter) !void {
  var total_samples: u32 = 0;
  for (results) |row| {
    for (row) |count| {
      total_samples += count;
    }
  }

  if (total_samples == 0) return error.NoTestResults;

  try writer_.print("Total Samples: {}\n\n", .{total_samples});

  try writer_.print("Confusion Matrix (Actual vs Predicted):\n", .{});
  try writer_.print("     ", .{});
  for (0..W) |j| try writer_.print("{d:>5}", .{j});
  try writer_.print("\n", .{});
  try writer_.print("    ", .{});
  for (0..W) |_| try writer_.print("------", .{});
  try writer_.print("\n", .{});
  for (0..W) |i| {
    try writer_.print(" {d:>5}|", .{i});
    for (0..W) |j| try writer_.print("{d:>5}", .{results[i][j]});
    try writer_.print("\n", .{});
  }
  try writer_.print("\n", .{});


  var tps: [W]u32 = undefined;
  var fns: [W]u32 = undefined;
  var fps: [W]u32 = undefined;
  var tns: [W]u32 = undefined;

  var per_class_precision: [W]f64 = undefined;
  var per_class_recall: [W]f64 = undefined;
  var per_class_f1: [W]f64 = undefined;
  var per_class_fpr: [W]f64 = undefined;

  var macro_precision_sum: f64 = 0;
  var macro_recall_sum: f64 = 0;
  var macro_f1_sum: f64 = 0;
  var macro_fpr_sum: f64 = 0;

  var total_tp: u32 = 0;
  var total_fp: u32 = 0;
  var total_fn: u32 = 0;

  for (0..W) |i| {
    tps[i] = results[i][i];

    var fn_sum: u32 = 0;
    for (0..W) |j| {
      if (i != j) {
        fn_sum += results[i][j];
      }
    }
    fns[i] = fn_sum;

    var fp_sum: u32 = 0;
    for (0..W) |k| {
      if (i != k) {
        fp_sum += results[k][i];
      }
    }
    fps[i] = fp_sum;

    tns[i] = total_samples - tps[i] - fns[i] - fps[i];

    per_class_precision[i] = if (tps[i] + fps[i] > 0) @as(f64, @floatFromInt(tps[i])) / @as(f64, @floatFromInt(tps[i] + fps[i])) else 0.0;
    per_class_recall[i] = if (tps[i] + fns[i] > 0) @as(f64, @floatFromInt(tps[i])) / @as(f64, @floatFromInt(tps[i] + fns[i])) else 0.0;
    per_class_fpr[i] = if (fps[i] + tns[i] > 0) @as(f64, @floatFromInt(fps[i])) / @as(f64, @floatFromInt(fps[i] + tns[i])) else 0.0;

    const p_plus_r = per_class_precision[i] + per_class_recall[i];
      per_class_f1[i] = if (p_plus_r > 0) 2.0 * (per_class_precision[i] * per_class_recall[i]) / p_plus_r else 0.0;

    macro_precision_sum += per_class_precision[i];
    macro_recall_sum += per_class_recall[i];
    macro_f1_sum += per_class_f1[i];
    macro_fpr_sum += per_class_fpr[i];

    total_tp += tps[i];
    total_fp += fps[i];
    total_fn += fns[i];
  }

  const overall_accuracy = @as(f64, @floatFromInt(total_tp)) / @as(f64, @floatFromInt(total_samples));

  const macro_precision = macro_precision_sum / @as(f64, @floatFromInt(W));
  const macro_recall = macro_recall_sum / @as(f64, @floatFromInt(W));
  const macro_f1 = macro_f1_sum / @as(f64, @floatFromInt(W));
  const macro_fpr = macro_fpr_sum / @as(f64, @floatFromInt(W));

  try writer_.print("Overall Metrics:\n", .{});
  try writer_.print("  Accuracy: {d:.2}%\n", .{overall_accuracy * 100.0});
  try writer_.print("  Macro Avg Precision: {d:.2}%\n", .{macro_precision * 100.0});
  try writer_.print("  Macro Avg Recall (TPR): {d:.2}%\n", .{macro_recall * 100.0});
  try writer_.print("  Macro Avg F1-Score: {d:.2}%\n", .{macro_f1 * 100.0});
  try writer_.print("  Macro Avg FPR: {d:.2}%\n", .{macro_fpr * 100.0});
  try writer_.print("\n", .{});

  try writer_.print("Per-Class Metrics:\n", .{});
  try writer_.print(" Class |   TP  |   FN  |   FP  |   TN  |  Precision% |   Recall%  |  F1-Score% |   FPR%  \n", .{});
  try writer_.print("-------|-------|-------|-------|-------|-------------|------------|------------|---------\n", .{});
  for (0..W) |i| {
    try writer_.print("  {d:<4} | {d:>5} | {d:>5} | {d:>5} | {d:>5} | {d:>11.2} | {d:>10.2} | {d:>10.2} | {d:>7.2}\n", .{
      i,
      tps[i],
      fns[i],
      fps[i],
      tns[i],
      per_class_precision[i] * 100.0,
      per_class_recall[i] * 100.0,
      per_class_f1[i] * 100.0,
      per_class_fpr[i] * 100.0,
    });
  }
  try writer_.print("\n", .{});
}


