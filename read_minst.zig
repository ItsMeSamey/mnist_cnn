const std = @import("std");
const logger = @import("logger.zig");


pub fn GetImageMutator(comptime ROWS: u32, comptime COLS: u32) type {

  return struct {
    images: [16][ROWS][COLS]u8 = undefined,
    image_count: u8 = 0,
    pub const MutationTypes = enum {
      TranslateX = 1 << 0, // Left / Right
      TranslateY = 1 << 1, // Up / Down
      Scale = 1 << 2, // Zoom / Shrink
      Rotate = 1 << 3, // Clockwise / Counter-Clockwise
      Sharpen = 1 << 4, // Sharpen (2 variants)
      Distort = 1 << 5, // Barrel / Pincushion
      Filter = 1 << 6, // Brightness / Contrast
      Noise = 1 << 7, // Add / Remove Noise
      Blur = 1 << 8, // Gaussian Blur / Box Blur / Motion Blur / Lens Blur
    };

    const MutationsArrayLen = std.meta.fields(MutationTypes).len;
    const MutationsIntType = std.meta.Int(.unsigned, MutationsArrayLen);

    pub fn randomlyMutate(self: *@This(), image: *[ROWS][COLS]u8, rng: std.Random) [][ROWS][COLS]u8 {
      const random_bits = rng.int(WorstCaseBitsInt);
      var array: [MutationsArrayLen]?MutationTypes = undefined;

      inline for (0..MutationsArrayLen) |i| {
        if (random_bits & (1 << i)) {
          array[i] = @enumFromInt(1 << i);
        } else {
          array[i] = null;
        }
      }

      rng.shuffle(MutationType, &array);

      inline for (array) |mutation_type| {
        self.applyMutation(image, mutation_type, rng);
      }
      return self.images[0..self.image_count];
    }

    fn setImage(self: *@This(), image: *[ROWS][COLS]u8) void {
      self.images[self.image_count] = image;
      self.image_count += 1;
    }

    fn applyMutation(self: *@This(), image: *[ROWS][COLS]u8, mutation_type: MutationTypes, rng: std.Random) void {
      switch (mutation_type) {
        .TranslateX => {
        },
        .TranslateY => {
        },
        .Scale => {
        },
        .Rotate => {
        },
        .Sharpen => {
          switch (mutation_type.data) {
            0 => { // Sharpen v1
              automaticallyApplyConvolution(rng, image, [3][3]f32{
                .{ 0, -1,  0},
                .{-1,  4, -1},
                .{ 0, -1,  0},
              });
            },
            1 => { // Sharpen v2
              automaticallyApplyConvolution(rng, image, [3][3]f32{
                .{-1, -1, -1},
                .{-1,  4, -1},
                .{-1, -1, -1},
              });
            },
          }
        },
        .Distort => {
        },
        .Filter => {
        },
        .Noise => {
          if (rng.boolean()) {
            self.setImage(addNoiseGaussian(rng, image, rng.float(f32) * 256/4));
          } else {
            self.setImage(addNoiseSaltAndPepper(rng, image, rng.float(f32) * 1/4));
          }
        },
        .Blur => {
          switch (rng.int(u2)) {
            0 => { // Gaussian Blur
              self.applySapetableConvolution(image, rng, [3]f32{1/4, 2/4, 1/4}, [3]f32{1/4, 2/4, 1/4}, .repeat);
            },
            1 => { // Box Blur
              self.applySapetableConvolution(image, rng, [3]f32{1/3, 1/3, 1/3}, [3]f32{1/3, 1/3, 1/3}, .repeat);
            },
            2 => { // Motion Blur
              switch (rng.enumValue(EdgeBehaviour)) {
                inline .repeat, .zero, .max => |eb| {
                  switch (rng.int(u2)) {
                    0 => { // Horizontal
                      self.setImage(applyRowConvolution(image, [4]f32{1/4, 1/4, 1/4, 1/4}, eb));
                    },
                    1 => { // Vertical
                      self.setImage(applyColumnConvolution(image, [4]f32{1/4, 1/4, 1/4, 1/4}, eb));
                    },
                  }
                }
              }
            },
            3 => { // Lens Blur
              automaticallyApplyConvolution(rng, image, [4][4]f32{
                .{0,    1/12, 1/12,    0},
                .{1/12, 1/12, 1/12, 1/12},
                .{1/12, 1/12, 1/12, 1/12},
                .{0,    1/12, 1/12,    0}
              });
            },
          }
        },
      }
    }

    const EdgeBehaviour = enum{repeat, zero, max};

    // Helper function for 2D convolution
    // Does not apply any normalization, clamps the result instead
    fn applyConvolution(image: [ROWS][COLS]u8, kernel: anytype, comptime edge_behaviour: EdgeBehaviour) [ROWS][COLS]u8 {
      const kernel_rows = kernel.len;
      const kernel_cols = kernel[0].len;
      const row_offset = kernel_rows / 2;
      const col_offset = kernel_cols / 2;

      var output_image: [ROWS][COLS]u8 = undefined;

      inline for (0..ROWS) |r| {
        inline for (0..COLS) |c| {
          var sum: f32 = 0.0;
          inline for (0..kernel_rows) |kr| {
            inline for (0..kernel_cols) |kc| {
              if (r + kr < row_offset or c + kc < col_offset or r + kr >= ROWS + row_offset or c + kc >= COLS + col_offset) {
                switch (edge_behaviour) {
                  .repeat => {
                    sum += @as(f32, image[if (r + kr < row_offset) 0 else ROWS - 1][if (c + kc < col_offset) 0 else COLS - 1]) * kernel[kr][kc];
                  },
                  .zero => {
                    // Skip
                  },
                  .max => {
                    sum += 255.0 * kernel[kr][kc];
                  },
                }
              } else {
                sum += @as(f32, image[r + kr - row_offset][c + kc - col_offset]) * kernel[kr][kc];
              }
            }
          }
          output_image[r][c] = @intCast(u8, @max(0, @min(255, @round(sum))));
        }
      }
      return output_image;
    }

    // Helper function for 2D convolution
    // Sets the images automatically
    fn automaticallyApplyConvolution(self: *@This(), rng: std.Random, image: [ROWS][COLS]u8, kernel: anytype) void {
      switch (rng.enumValue(EdgeBehaviour)) {
        inline .repeat, .zero, .max => |eb| setImage(self.setImage(applyConvolution(image, kernel, eb))),
      }
    }

    // Helper function for row-wise 1D convolution (for separable kernels)
    // Takes the image by value and returns a new image.
    fn applyRowConvolution(image: [ROWS][COLS]u8, kernel_r: anytype, comptime edge_behaviour: EdgeBehaviour) [ROWS][COLS]u8 {
      const kernel_len = kernel_r.len;
      const col_offset = kernel_len / 2;

      var output_image: [ROWS][COLS]u8 = undefined;

      inline for (0..ROWS) |r| {
        inline for (0..COLS) |c| {
          var sum: f32 = 0.0;
          inline for (0..kernel_len) |kc| {
            const image_c: i32 = @intCast(i32, c) + @intCast(i32, kc) - @intCast(i32, col_offset);
            if (c + kc < col_offset or c + kc >= COLS + col_offset) {
              switch (edge_behaviour) {
                .repeat => {
                  sum += @as(f32, image[r][if (c + kc < col_offset) 0 else COLS - 1]) * kernel_r[kc];
                },
                .zero => {
                  // Skip
                },
                .max => {
                  sum += 255.0 * kernel_r[kc];
                },
              }
            } else {
              sum += @as(f32, image[r][c + kc - col_offset]) * kernel_r[kc];
            }
          }
          output_image[r][c] = @intCast(u8, @max(0, @min(255, @round(sum))));
        }
      }
      return output_image;
    }

    // Helper function for column-wise 1D convolution (for separable kernels)
    // Takes the image by value and returns a new image.
    fn applyColumnConvolution(image: [ROWS][COLS]u8, kernel_c: anytype, comptime edge_behaviour: EdgeBehaviour) [ROWS][COLS]u8 {
      const kernel_len = kernel_c.len;
      const row_offset = kernel_len / 2;

      var output_image: [ROWS][COLS]u8 = undefined;

      inline for (0..ROWS) |r| {
        inline for (0..COLS) |c| {
          var sum: f32 = 0.0;
          inline for (0..kernel_len) |kr| {
            if (r + kr < row_offset or r + kr >= ROWS + row_offset) {
              switch (edge_behaviour) {
                .repeat => {
                  sum += @as(f32, image[if (r + kr < row_offset) 0 else ROWS - 1][c]) * kernel_c[kr];
                },
                .zero => {
                  // Skip
                },
                .max => {
                  sum += 255.0 * kernel_c[kr];
                },
              }
            } else {
              sum += @as(f32, image[r + kr - row_offset][c]) * kernel_c[kr];
            }
          }
          output_image[r][c] = @intCast(u8, @max(0, @min(255, @round(sum))));
        }
      }
      return output_image;
    }

    // Helper function for 1D convolution
    // Sets the images automatically
    fn applySapetableConvolution(
      self: *@This(),
      rng: std.Random,
      image: [ROWS][COLS]u8,
      kernel_r: anytype, kernel_c: anytype,
    ) void {
      switch (rng.enumValue(EdgeBehaviour)) {
        inline .repeat, .zero, .max => |eb1| {
          switch (rng.enumValue(EdgeBehaviour)) {
            inline .repeat, .zero, .max => |eb2| {
              if (rng.boolean()) {
                setImage(applyColumnConvolution(image, kernel_c, eb1));
                setImage(applyRowConvolution(self.images[self.image_count - 1], kernel_r, eb2));
              } else {
                setImage(applyRowConvolution(image, kernel_r, eb1));
                setImage(applyColumnConvolution(self.images[self.image_count - 1], kernel_c, eb2));
              }
            }
          }
        }
      }
    }

    // A helper function for adding gaussian noise to an image.
    // Takes the image by value and returns a new image with Gaussian noise added.
    fn addNoiseGaussian(rng: std.Random, image: [ROWS][COLS]u8, std_dev: f32) [ROWS][COLS]u8 {
      var output_image: [ROWS][COLS]u8 = undefined;

      inline for (0..ROWS) |r| {
        inline for (0..COLS) |c| {
          const noised_value = @as(f32, image[r][c]) + rng.floatNorm(f32) * std_dev;
          output_image[r][c] = @intCast(u8, @max(0.0, @min(255.0, noised_value)));
        }
      }
      return output_image;
    }

    // A helper function for adding salt-and-pepper noise to an image.
    // Takes the image by value and returns a new image with salt-and-pepper noise added.
    fn addNoiseSaltAndPepper(rng: std.Random, image: [ROWS][COLS]u8, probability: f32) [ROWS][COLS]u8 {
      var output_image: [ROWS][COLS]u8 = undefined;

      inline for (0..ROWS) |r| {
        inline for (0..COLS) |c| {
          if (rng.float(f32) < probability) {
            if (rng.boolean()) {
              output_image[r][c] = 0;
            } else {
              output_image[r][c] = 255;
            }
          } else {
            output_image[r][c] = image[r][c];
          }
        }
      }
      return output_image;
    }

    // Helper function for geometric transformations (example - needs full implementation)
    // This function would take the original image and a mapping function.
    fn applyGeometricTransform(image: *[ROWS][COLS]u8, mapping_func: anytype) void {
      var output_image: [ROWS][COLS]u8 = undefined; // Or allocate dynamically

      for (0..ROWS) |r| {
        for (0..COLS) |c| {
          // Calculate the corresponding position in the input image
          const input_coords = mapping_func(r, c);
          const input_r: f32 = input_coords.r;
          const input_c: f32 = input_coords.c;

          // Check if the mapped coordinates are within the bounds of the original image
          if (input_r >= 0 and input_r < ROWS and input_c >= 0 and input_c < COLS) {
            // Use interpolation (e.g., bilinear) to get the pixel value
            output_image[r][c] = interpolate(image, input_r, input_c);
          } else {
            // Handle pixels outside bounds (e.g., set to a background color)
            output_image[r][c] = 0; // Black background
          }
        }
      }
      // Copy output_image back to the original image
      // image.* = output_image;
    }

    // Helper function for interpolation (example - needs full implementation)
    // This would perform bilinear interpolation for fractional pixel coordinates.
    fn interpolate(image: *[ROWS][COLS]u8, r: f32, c: f32) u8 {
      const r1 = @intCast(usize, @floor(r));
      const r2 = @intCast(usize, @ceil(r));
      const c1 = @intCast(usize, @floor(c));
      const c2 = @intCast(usize, @ceil(c));

      // Ensure coordinates are within bounds for interpolation
      const R1 = @max(0, @min(ROWS - 1, r1));
      const R2 = @max(0, @min(ROWS - 1, r2));
      const C1 = @max(0, @min(COLS - 1, c1));
      const C2 = @max(0, @min(COLS - 1, c2));


      const p11 = @as(f32, image[R1][C1]);
      const p12 = @as(f32, image[R1][C2]);
      const p21 = @as(f32, image[R2][C1]);
      const p22 = @as(f32, image[R2][C2]);

      const dr = r - @floor(r);
      const dc = c - @floor(c);

      const interpolated_value = (1 - dr) * ((1 - dc) * p11 + dc * p12) + dr * ((1 - dc) * p21 + dc * p22);

      return @intCast(u8, @round(interpolated_value));
    }
  };
}

/// This function generates a struct that can be used to load minst dataset 
pub fn GetMinstIterator(comptime ROWS: u32, comptime COLS: u32) type {
  const alignment = @alignOf([ROWS][COLS]u8);
  return struct {
    // The data in this dataset
    data: [*] align(alignment) u8,
    // Labels in this dataset
    labels: [*]u8,
    // how many images are present in this dataset
    count: u32,
    // What index are we at
    index: u32,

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

    const NextResult = struct{
      image: * [ROWS][COLS]u8,
      label: u8,
    };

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

    const RandomIterator = struct {
      rng: std.Random,
      data: [*] align(alignment) u8,
      labels: [*]u8,
      count: u32,
      remaining: u32,

      pub fn next(self: *@This()) ?NextResult {
        if (self.remaining == 0) return null;
        self.remaining -= 1;
        const index = self.rng.intRangeLessThan(u32, 0, self.count*2);
        if (index < self.count) {
          return .{
            .image = @ptrCast(self.data[index * (ROWS * COLS) ..][0..ROWS * COLS].ptr),
            .label = self.labels[index],
          };
        } else {
          return self.mutate(.{
            .image = @ptrCast(self.data[index - self.count * (ROWS * COLS) ..][0..ROWS * COLS].ptr),
            .label = self.labels[index - self.count],
          });
        }
      }

      pub fn hasNext(self: *@This(), result: NextResult) NextResult {
        var retval = result;
        switch (self.rng.intRangeLessThan(u32, 0, 2)) {
        return self.remaining != 0;
      }

      fn mutate(self: *@This(),) void {}
    };

    pub fn randomIterator(self: *@This(), rng: std.Random, count: u32) RandomIterator {
      return .{
        .rng = rng,
        .data = self.data,
        .labels = self.labels,
        .count = self.count,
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

  const diff = max_val - min_val;
  const factor = @as(f32, @floatFromInt(ascii_chars.len - 1)) / @as(f32, if (@typeInfo(T) == .float) @floatCast(diff) else @floatFromInt(diff));
  if (min_val == max_val) {
    for (img) |row| {
      for (row) |_| {
        logger.log(&@src(), "{c}", .{ascii_chars[num_chars/2]});
      }
      logger.log(&@src(), "\n", .{});
    }
    return;
  }

  for (img) |row| {
    for (row) |item| {
      const index_float = factor * @as(f32, if (@typeInfo(T) == .float) @floatCast(item - min_val) else @floatFromInt(item - min_val));
      logger.log(&@src(), "{c}", .{ascii_chars[@intFromFloat(@round(index_float))]});
    }
    logger.log(&@src(), "\n", .{});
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

