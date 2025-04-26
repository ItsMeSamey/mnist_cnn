const std = @import("std");
const builtin = @import("builtin");
const logger = @import("logger.zig");

pub fn GetNextResult(comptime ROWS: u32, comptime COLS: u32) type {
  return struct {
    image: * [ROWS][COLS]u8,
    label: u8,
  };
}

/// This function generates a struct that can be used to load minst dataset 
pub fn GetMinstIterator(comptime ROWS: u32, comptime COLS: u32) type {
  const alignment = @alignOf([ROWS][COLS]u8);

  const NextResult = GetNextResult(ROWS, COLS);

  const RandomIterator = struct {
    rng: std.Random,
    data: [*] align(alignment) u8,
    labels: [*]u8,
    count: u32,
    initial_count: u32,
    remaining: u32,

    pub const R = ROWS;
    pub const C = COLS;

    pub fn next(self: *@This()) ?NextResult {
      if (self.remaining == 0) return null;
      self.remaining -= 1;
      const index = self.rng.intRangeLessThan(u32, 0, self.count);

      return .{
        .image = @ptrCast(self.data[index * (ROWS * COLS) ..][0..ROWS * COLS].ptr),
        .label = self.labels[index],
      };
    }

    pub fn hasNext(self: *@This()) bool {
      return self.remaining != 0;
    }

    pub fn reset(self: *@This()) void {
      self.remaining = self.initial_count;
    }

    pub fn getRng(self: *@This()) std.Random {
      return self.rng;
    }
  };

  return struct {
    // The data in this dataset
    data: [*] align(alignment) u8,
    // Labels in this dataset
    labels: [*]u8,
    // how many images are present in this dataset
    count: u32,
    // What index are we at
    index: u32,

    pub const R = ROWS;
    pub const C = COLS;

    pub const InitError = error {
      InvalidImagesFile, InvalidLabelsFile,
      InvalidImagesFileMagic, IncompatibleImagesFile,
      InvalidLabelsFileMagic, IncompatibleLabelsFile,
      IncompatibleFiles,
    } || std.fs.File.OpenError || std.fs.File.StatError || std.fs.File.ReadError || std.mem.Allocator.Error || error{
      EndOfStream,
    };
      
    pub fn init(images: [:0]const u8, labels: [:0]const u8, allocator: std.mem.Allocator) InitError!@This() {
      var images_file = try std.fs.cwd().openFileZ(images, .{});
      defer images_file.close();
      var labels_file = try std.fs.cwd().openFileZ(labels, .{});
      defer labels_file.close();

      const images_stats = try images_file.stat();
      if (images_stats.size < 16) return InitError.InvalidImagesFile;
      const labels_stats = try labels_file.stat();
      if (labels_stats.size < 8) return InitError.InvalidLabelsFile;

      const images_header = try images_file.reader().readStructEndian(packed struct {
        magic: u32,
        num_images: u32,
        rows: u32,
        cols: u32,
      }, std.builtin.Endian.big);
      if (images_header.magic != 2051) return InitError.InvalidImagesFileMagic;
      if (images_header.rows != ROWS or images_header.cols != COLS) return InitError.IncompatibleImagesFile;

      const labels_header = try labels_file.reader().readStructEndian(packed struct {
        magic: u32,
        num_labels: u32,
      }, std.builtin.Endian.big);
      if (labels_header.magic != 2049) return InitError.InvalidLabelsFileMagic;
      if (labels_stats.size != labels_header.num_labels + 8) return InitError.IncompatibleLabelsFile;

      if (images_header.num_images != labels_header.num_labels) return InitError.IncompatibleFiles;

      const allocation = try allocator.alignedAlloc(u8, alignment, images_stats.size - 16 + labels_stats.size - 8);
      errdefer allocator.free(allocation);

      const image_file_read_count = try images_file.readAll(allocation[0..images_stats.size - 16]);
      std.debug.assert(image_file_read_count == images_stats.size - 16);
      const labels_file_read_count = try labels_file.readAll(allocation[images_stats.size - 16..]);
      std.debug.assert(labels_file_read_count == labels_stats.size - 8);

      return .{
        .data = allocation[0..images_stats.size - 16].ptr,
        .labels = allocation[images_stats.size - 16..].ptr,
        .count = images_header.num_images,
        .index = 0,
      };
    }

    pub fn free(self: *const @This(), allocator: std.mem.Allocator) void {
      allocator.free(self.data[0..self.count * ROWS * COLS + self.count]);
    }

    pub fn next(self: *@This()) ?NextResult {
      if (self.index >= self.count) return null;
      defer self.index += 1;
      return .{
        .image = @ptrCast(self.data[self.index * (ROWS * COLS) ..][0..ROWS * COLS].ptr),
        .label = self.labels[self.index],
      };
    }

    pub fn hasNext(self: *@This()) bool {
      return self.index < self.count;
    }

    pub fn reset(self: *@This()) void {
      self.index = 0;
    }

    pub fn shuffle(self: *@This(), rng: std.Random) void {
      rng.shuffle([ROWS][COLS]u8, );

      var i: u32 = 0;
      while (i < self.count - 1) : (i += 1) {
        const j = rng.intRangeLessThan(u32, i, self.count);
        const darr = @as([*][ROWS][COLS]u8, @ptrCast(self.data));
        std.mem.swap([ROWS][COLS]u8, &darr[i], &darr[j]);
        std.mem.swap(u8, &self.labels[i], &self.labels[j]);
      }
    }

    pub fn randomIterator(self: *const @This(), rng: std.Random, count: u32) RandomIterator {
      return .{
        .rng = rng,
        .data = self.data,
        .labels = self.labels,
        .count = self.count,
        .initial_count = count,
        .remaining = count,
      };
    }
  };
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
      logger.log(&@src(), fmt, args);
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

test "GetMinstIterator" {
  const allocator = std.testing.allocator;
  const MNIST = GetMinstIterator(28, 28);
  var mnist_train = try MNIST.init("./datasets/train-images.idx3-ubyte", "./datasets/train-labels.idx1-ubyte", allocator);
  defer mnist_train.free(allocator);
  printImage(mnist_train.next().?.image);

  var mnist_test = try MNIST.init("./datasets/t10k-images.idx3-ubyte", "./datasets/t10k-labels.idx1-ubyte", allocator);
  defer mnist_test.free(allocator);
  printImage(mnist_test.next().?.image);
}

const GetImageMutator = @import("image_operations.zig").GetImageMutator;

pub const MutatorWrapperOptions = struct {
  mutation_chance: f32 = 0.5,
  keep_original: bool = true,
};
pub fn GetMutatorWrapper(Iterator: type, options: MutatorWrapperOptions) type {
  if (options.mutation_chance == 0) return Iterator;
  return struct {
    iterator: Iterator,
    mutator: GetImageMutator(Iterator.R, Iterator.C) = .{},
    last_label: u8 = undefined,

    pub const R = Iterator.R;
    pub const C = Iterator.C;

    pub fn getRng(self: *@This()) std.Random {
      return self.iterator.getRng();
    }

    const NextResult = GetNextResult(R, C);

    pub fn next(self: *@This()) ?NextResult {
      if (self.mutator.image_count != 0) {
        self.mutator.image_count -= 1;
        return .{
          .image = &self.mutator.images[self.mutator.image_count],
          .label = self.last_label,
        };
      }

      const result = self.iterator.next() orelse return null;
      if (options.mutation_chance >= 1 or if (options.mutation_chance == 0.5) self.getRng().boolean() else self.getRng().float(f32) < options.mutation_chance) {
        self.last_label = result.label;
        self.mutator.randomlyMutate(result.image.*, self.getRng());
        if (!options.keep_original and self.mutator.image_count != 0) {
          self.mutator.image_count -= 1;
          return .{
            .image = &self.mutator.images[self.mutator.image_count],
            .label = self.last_label,
          };
        }
      }
      return result;
    }

    pub fn hasNext(self: *@This()) bool {
      return self.iterator.hasNext() or self.mutator.image_count != 0;
    }

    pub fn reset(self: *@This()) void {
      self.iterator.reset();
      self.mutator.image_count = 0;
    }
  };
}

pub fn getMutatorWrapped(iterator: anytype, comptime options: MutatorWrapperOptions) GetMutatorWrapper(@TypeOf(iterator), options) {
  return .{ .iterator = iterator};
}

pub fn GetEqualizerWrapper(Iterator: type) type {
  return struct {
    iterator: Iterator,
    labels_counts: [10]u32 = [_]u32{0} ** 10,
    sub_done: bool = false,
    done: bool = false,

    pub const R = Iterator.R;
    pub const C = Iterator.C;

    const NextResult = GetNextResult(R, C);

    pub fn next(self: *@This()) ?NextResult {
      if (self.done) return null;
      if (self.sub_done) {
        while (true) {
          const value = self.iterator.next() orelse {self.iterator.reset(); continue;};
          if (self.labels_counts[value.label] > 0) {
            self.labels_counts[value.label] -= 1;
            if (std.meta.eql(self.labels_counts, [_]u32{0} ** self.labels_counts.len)) self.done = true;
            return value;
          }
        }
      }

      return self.iterator.next() orelse {
        self.sub_done = true;
        var min_count: u32 = std.math.maxInt(u32);
        inline for (self.labels_counts) |count| {
          if (count < min_count) {
            min_count = count;
          }
        }
        for (0..self.labels_counts.len) |i| {
          self.labels_counts[i] -= min_count;
        }
        if (std.meta.eql(self.labels_counts, [_]u32{0} ** self.labels_counts.len)) {
          self.done = true;
          return null;
        }
        return self.next();
      };
    }

    pub fn hasNext(self: *@This()) bool {
      return !self.done;
    }

    pub fn reset(self: *@This()) void {
      self.iterator.reset();
      self.labels_counts = [_]u32{0} ** self.labels_counts.len;
      self.sub_done = false;
      self.done = false;
    }

    pub fn getRng(self: *@This()) std.Random {
      return self.iterator.getRng();
    }
  };
}

pub fn getEqualizerWrapped(iterator: anytype) GetEqualizerWrapper(@TypeOf(iterator)) {
  return .{ .iterator = iterator };
}

