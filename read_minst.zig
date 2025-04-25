const std = @import("std");
const logger = @import("logger.zig");


pub fn GetImageMutator(comptime ROWS: u32, comptime COLS: u32) type {
  return struct {
    images: [16][ROWS][COLS]u8 = undefined,
    image_count: u8 = 0,
    pub const MutationTypes = enum(u9) {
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

    pub fn randomlyMutate(self: *@This(), image: [ROWS][COLS]u8, rng: std.Random) void {
      const random_bits = rng.int(MutationsIntType);
      var array: [MutationsArrayLen]?MutationTypes = undefined;

      inline for (0..MutationsArrayLen) |i| {
        if (random_bits & (1 << i)) {
          array[i] = @enumFromInt(1 << i);
        } else {
          array[i] = null;
        }
      }

      rng.shuffle(MutationTypes, &array);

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
          self.setImage(applyTranslateX(image, rng.intRangeAtMost(i32, -@as(i32, COLS)/4, @as(i32, COLS)/4)));
        },
        .TranslateY => {
          self.setImage(applyTranslateY(image, rng.intRangeAtMost(i32, -@as(i32, ROWS)/4, @as(i32, ROWS)/4)));
        },
        .Scale => {
          self.setImage(applyScale(image, rng.float(f32) + 0.5, rng.float(f32), rng.float(f32)));
        },
        .Rotate => {
          self.setImage(applyRotate(image, (rng.float(f32) - 0.5) * std.math.pi / 2, rng.float(f32)/2 + 1/2, rng.float(f32)/2 + 1/2));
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
          const strength = rng.float(f32) - 0.5;
          if (std.math.abs(strength) < 0.01) strength = std.math.sign(strength) * 0.01;
          self.setImage(applyBarrelPincushionDistort(image, strength));
        },
        .Filter => {
          self.setImage(switch (rng.intRangeLessThan(u2, 0, 3)) {
            0 => adjustBrightness(image, rng.intRangeAtMost(u8, 0, 256 / 4), if (rng.boolean()) .positive else .negative), // Brightness
            1 => adjustContrast(image, rng.float(f32) * 255, rng.float(f32) * 2 + 0.1), // Contrast
            2 => adjustGamma(image, rng.float(f32) * 1.8 + 0.1), // Gamma
          });
        },
        .Noise => {
          self.setImage(switch (rng.int(u1)) {
            0 => addNoiseGaussian(rng, image, rng.float(f32) * 256/4),
            1 => addNoiseSaltAndPepper(rng, image, rng.float(f32) * 1/4),
          });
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
                  self.setImage(switch (rng.int(u1)) {
                    0 => applyRowConvolution(image, [4]f32{1/4, 1/4, 1/4, 1/4}, eb), // Horizontal
                    1 => applyColumnConvolution(image, [4]f32{1/4, 1/4, 1/4, 1/4}, eb), // Vertical
                  });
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

    // A helper function to translate an image horizontally.
    // Areas outside the translated image within the output frame will be filled with black.
    fn applyTranslateX(image: [ROWS][COLS]u8, delta_x: i32) [ROWS][COLS]u8 {
      var output_image: [ROWS][COLS]u8 = undefined;

      inline for (0..ROWS) |r_out| {
        inline for (0..COLS) |c_out| {
          const r_in = @as(f32, r_out);
          const c_in = @as(f32, c_out) - delta_x;

          if (r_in >= 0.0 and r_in < @as(f32, ROWS) and c_in >= 0.0 and c_in < @as(f32, COLS)) {
            output_image[r_out][c_out] = image[r_in][c_in];
          } else {
            output_image[r_out][c_out] = 0; // Black
          }
        }
      }
      return output_image;
    }

    // A helper function to translate an image vertically.
    // Areas outside the translated image within the output frame will be filled with black.
    fn applyTranslateY(image: [ROWS][COLS]u8, delta_y: i32) [ROWS][COLS]u8 {
      var output_image: [ROWS][COLS]u8 = undefined;
      inline for (0..ROWS) |r_out| {
        inline for (0..COLS) |c_out| {
          const r_in = @as(f32, r_out) - delta_y;
          const c_in = @as(f32, c_out);

          if (r_in >= 0.0 and r_in < @as(f32, ROWS) and c_in >= 0.0 and c_in < @as(f32, COLS)) {
            output_image[r_out][c_out] = image[r_in][c_in];
          } else {
            output_image[r_out][c_out] = 0; // Black
          }
        }
      }
      return output_image;
    }

    // A helper function to scale (resize) an image.
    // This is a geometric transformation that requires resampling.
    fn applyScale(image: [ROWS][COLS]u8, scale_factor: f32, position_x: f32, position_y: f32) [ROWS][COLS]u8 {
      std.debug.assert(0 < position_x and position_x < 1);
      std.debug.assert(0 < position_y and position_y < 1);

      const scaled_rows = @as(f32, ROWS) * scale_factor;
      const scaled_cols = @as(f32, COLS) * scale_factor;

      const max_crop_top = scaled_rows - @as(f32, ROWS);
      const max_crop_left = scaled_cols - @as(f32, COLS);

      const crop_top_scaled = position_y * max_crop_top;
      const crop_left_scaled = position_x * max_crop_left;

      var output_image: [ROWS][COLS]u8 = undefined;

      inline for (0..ROWS) |r_out| {
        inline for (0..COLS) |c_out| {
          const r_scaled = @as(f32, r_out) + crop_top_scaled;
          const c_scaled = @as(f32, c_out) + crop_left_scaled;
          const r_in = r_scaled / scale_factor;
          const c_in = c_scaled / scale_factor;

          if (r_in >= 0 and r_in < @as(f32, ROWS) and c_in >= 0 and c_in < @as(f32, COLS)) {
            output_image[r_out][c_out] = interpolateBilinear(image, r_in, c_in);
          } else {
            output_image[r_out][c_out] = 0;
          }
        }
      }
      return output_image;
    }

    // A helper function to rotate an image around a specified pivot.
    // Areas outside the rotated image within the output frame will be filled with black.
    fn applyRotate(image: [ROWS][COLS]u8, angle_radians: f32, pivot_x: f32, pivot_y: f32) [ROWS][COLS]u8 {
      var output_image: [ROWS][COLS]u8 = undefined;

      const cos_a = std.math.cos(angle_radians);
      const sin_a = std.math.sin(angle_radians);

      inline for (0..ROWS) |r_out| {
        inline for (0..COLS) |c_out| {
          const r_out_translated = @as(f32, r_out) - pivot_y;
          const c_out_translated = @as(f32, c_out) - pivot_x;

          const r_in_translated = r_out_translated * cos_a + c_out_translated * sin_a;
          const c_in_translated = -r_out_translated * sin_a + c_out_translated * cos_a;

          const r_in = r_in_translated + pivot_y;
          const c_in = c_in_translated + pivot_x;

          if (r_in >= 0.0 and r_in < @as(f32, ROWS) and c_in >= 0.0 and c_in < @as(f32, COLS)) {
            output_image[r_out][c_out] = interpolateBilinear(image, r_in, c_in);
          } else {
            output_image[r_out][c_out] = 0;
          }
        }
      }
      return output_image;
    }

    // A helper function to apply barrel distortion to an image.
    // Areas outside the distorted image within the output frame will be filled with black.
    // positive strength values increase barrel distortion.
    // negative strength values increase pincushion distortion.
    // 0 is no distortion.
    fn applyBarrelPincushionDistort(image: [ROWS][COLS]u8, strength: f32) [ROWS][COLS]u8 {
      if (strength == 0) return image;
      var output_image: [ROWS][COLS]u8 = undefined;

      const center_x = @as(f32, COLS) / 2;
      const center_y = @as(f32, ROWS) / 2;
      const max_radius = std.math.sqrt(center_x * center_x + center_y * center_y);

      inline for (0..ROWS) |r_out| {
        inline for (0..COLS) |c_out| {
          const x_out = @as(f32, c_out) - center_x;
          const y_out = @as(f32, r_out) - center_y;
          const dist = std.math.sqrt(x_out * x_out + y_out * y_out);
          const distortion_factor = strength * std.math.pow(dist / max_radius, 2.0);

          // This is an approximation; more accurate inverse models exist.
          const r_in_distorted = dist * (1.0 + distortion_factor);

          // Calculate the angle of the pixel relative to the center
          const angle = if (dist == 0.0) 0.0 else std.math.atan2(y_out, x_out);

          // Cartesian coordinates in the original image relative to the center
          const x_in = r_in_distorted * std.math.cos(angle);
          const y_in = r_in_distorted * std.math.sin(angle);

          // Translate back to the original image coordinate system
          const c_in = x_in + center_x;
          const r_in = y_in + center_y;

          if (r_in >= 0.0 and r_in < @as(f32, ROWS) and c_in >= 0.0 and c_in < @as(f32, COLS)) {
            output_image[r_out][c_out] = interpolateBilinear(image, r_in, c_in);
          } else {
            output_image[r_out][c_out] = 0; // Black
          }
        }
      }
      return output_image;
    }

    // Helper function for bilinear interpolation.
    // Estimates the pixel value at fractional coordinates in the input image.
    // Handles boundary conditions by clamping to the nearest valid pixel.
    fn interpolateBilinear(image: [ROWS][COLS]u8, r: f32, c: f32) u8 {
      const r_: usize = @intFromFloat(r);
      const c_: usize = @intFromFloat(c);

      // Get the fractional parts of the coordinates
      const dr = r - @trunc(r);
      const dc = c - @trunc(c);

      const R1: usize = @min(ROWS - 1, r_);
      const R2: usize = @min(ROWS - 1, r_ + 1);
      const C1: usize = @min(COLS - 1, c_);
      const C2: usize = @min(COLS - 1, c_ + 1);

      const p11 = @as(f32, image[R1][C1]);
      const p12 = @as(f32, image[R1][C2]);
      const p21 = @as(f32, image[R2][C1]);
      const p22 = @as(f32, image[R2][C2]);

      // Perform bilinear interpolation
      // Interpolate horizontally first
      const interpolated_top = (1.0 - dc) * p11 + dc * p12;
      const interpolated_bottom = (1.0 - dc) * p21 + dc * p22;

      // Then interpolate vertically
      const interpolated_value = (1.0 - dr) * interpolated_top + dr * interpolated_bottom;

      return @intFromFloat(std.math.clamp(interpolated_value, 0, 255));
    }

    // A helper function to adjust the brightness of an image.
    // This is a per-pixel operation.
    fn adjustBrightness(image: [ROWS][COLS]u8, delta: u8, direction: enum{positive, negative}) void {
      inline for (0..ROWS) |r| {
        inline for (0..COLS) |c| {
          image[r][c] = switch (direction) {
            .positive => image[r][c] +| delta,
            .negative => image[r][c] -| delta,
          };
        }
      }
    }

    // A helper function to adjust the contrast of an image.
    // This is a per-pixel operation, often centered around the middle gray value (128 for u8).
    fn adjustContrast(image: [ROWS][COLS]u8, pivot: f32, factor: f32) void {
      inline for (0..ROWS) |r| {
        inline for (0..COLS) |c| {
          const adjusted_pixel = (@as(f32, image[r][c]) - pivot) * factor + pivot;
          image[r][c] = @intFromFloat(std.math.clamp(adjusted_pixel, 0, 255));
        }
      }
    }

    // A helper function to adjust the gamma level of an image.
    // This is a non-linear per-pixel operation.
    // Values < 1 lighten the image, values > 1 darken the image. Should be > 0.
    fn adjustGamma(image: anytype, gamma: f32) void {
      var gamma_lookup_table: [256]u8 = undefined;
      inline for (0..256) |i| {
        const corrected_value = std.math.pow(@as(f32, i) / 255, gamma);
        gamma_lookup_table[i] = @intFromFloat(std.math.clamp(corrected_value * 255, 0, 255));
      }

      // Iterate through each pixel of the image and apply the gamma correction
      inline for (0..ROWS) |r| {
        inline for (0..COLS) |c| {
          image[r][c] = gamma_lookup_table[image[r][c]];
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
          output_image[r][c] = @intFromFloat(std.math.clamp(noised_value, 0, 255));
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
          output_image[r][c] = @intFromFloat(std.math.clamp(sum, 0, 255));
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
          output_image[r][c] = @intFromFloat(std.math.clamp(sum, 0, 255));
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
        output_image[r][c] = @intFromFloat(std.math.clamp(sum, 0, 255));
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

      pub fn hasNext(self: *@This()) bool {
        return self.remaining != 0;
      }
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

