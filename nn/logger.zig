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
pub const writer = buffered.writer();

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

