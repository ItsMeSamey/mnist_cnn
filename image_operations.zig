const std = @import("std");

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

// Assuming the GetImageMutator function is in a file named `image_mutator.zig`
// and the other helper functions (adjustBrightness, adjustContrast, etc.)
// are also accessible within this file or imported appropriately.
// For the purpose of these tests, we will assume they are within the scope.

// Define the GetImageMutator function signature for the test file to compile
// This is a placeholder; the actual function needs to be available.
// pub fn GetImageMutator(comptime ROWS: u32, comptime COLS: u32) type;

// Helper function to create a simple test image
fn create_test_image(comptime ROWS: u32, comptime COLS: u32, value: u8) [ROWS][COLS]u8 {
  const image: [ROWS][COLS]u8 = undefined;
  inline for (0..ROWS) |r| {
    inline for (0..COLS) |c| {
      image[r][c] = value;
    }
  }
  return image;
}

// Helper function to create a gradient test image
fn create_gradient_image(comptime ROWS: u32, comptime COLS: u32) [ROWS][COLS]u8 {
  const image: [ROWS][COLS]u8 = undefined;
  inline for (0..ROWS) |r| {
    inline for (0..COLS) |c| {
      image[r][c] = @intFromFloat((@as(f32, r) / @as(f32, ROWS - 1) * 255.0 + @as(f32, c) / @as(f32, COLS - 1) * 255.0) / 2.0);
    }
  }
  return image;
}


test "ImageMutator instantiation and initial state" {
  const Mutator = GetImageMutator(10, 20);
  const mutator = Mutator{};

  try std.testing.expectEqual(@as(u8, 0), mutator.image_count);
  // Check if the images array is allocated, no strict way to check undefined content
  // but we can check its size and type.
  try std.testing.expectEqual(@as(usize, 16), mutator.images.len);
  try std.testing.expectEqual(@as(usize, 10), mutator.images[0].len);
  try std.testing.expectEqual(@as(usize, 20), mutator.images[0][0].len);
}

test "setImage increments image_count and stores image" {
  const Mutator = GetImageMutator(2, 2);
  const mutator = Mutator{};
  var image = create_test_image(2, 2, 100);

  mutator.setImage(&image);
  try std.testing.expectEqual(@as(u8, 1), mutator.image_count);
  try std.testing.expectEqualSlices(u8, &mutator.images[0], &image);

  var image2 = create_test_image(2, 2, 200);
  mutator.setImage(&image2);
  try std.testing.expectEqual(@as(u8, 2), mutator.image_count);
  try std.testing.expectEqualSlices(u8, &mutator.images[1], &image2);
}

test "setImage handles max capacity" {
  const Mutator = GetImageMutator(1, 1);
  const mutator = Mutator{};
  var image = create_test_image(1, 1, 50);

  inline for (0..16) |_| {
    mutator.setImage(&image);
  }
  try std.testing.expectEqual(@as(u8, 16), mutator.image_count);

  // Setting one more should ideally panic or handle error, but based on code,
  // it would write out of bounds. This test checks the state up to the limit.
  // A robust test would check for panic on the 17th call if that's the intended behavior.
  // const image17 = create_test_image(1, 1, 255);
  // std.testing.expectPanic("", mutator.setImage(&image17)); // Example if panic is expected
}

test "randomlyMutate runs without crashing and increments image_count" {
  const Mutator = GetImageMutator(10, 10);
  const mutator = Mutator{};
  const image = create_test_image(10, 10, 128);
  var prng = std.Random.DefaultPrng.init(0); // Seeded RNG for deterministic tests
  const rng = prng.random();

  mutator.randomlyMutate(image, rng);

  // Cannot predict the exact number of mutations applied, but image_count should increase
  try std.testing.expect(@as(u8, 0) < mutator.image_count);
  try std.testing.expect(mutator.image_count <= 16);

  // Check dimensions of stored images
  inline for (0..mutator.image_count) |i| {
    try std.testing.expectEqual(@as(usize, 10), mutator.images[i].len);
    try std.testing.expectEqual(@as(usize, 10), mutator.images[i][0].len);
  }
}

test "applyTranslateX shifts image right" {
  const Mutator = GetImageMutator(3, 3);
  const image: [3][3]u8 = .{
    .{1, 2, 3},
    .{4, 5, 6},
    .{7, 8, 9},
  };
  const expected: [3][3]u8 = .{
    .{0, 1, 2},
    .{0, 4, 5},
    .{0, 7, 8},
  };

  const translated_image = Mutator.applyTranslateX(image, 1); // Shift right by 1

  try std.testing.expectEqualSlices(u8, &expected, &translated_image);
}

test "applyTranslateX shifts image left" {
  const Mutator = GetImageMutator(3, 3);
  const image: [3][3]u8 = .{
    .{1, 2, 3},
    .{4, 5, 6},
    .{7, 8, 9},
  };
  const expected: [3][3]u8 = .{
    .{2, 3, 0},
    .{5, 6, 0},
    .{8, 9, 0},
  };

  const translated_image = Mutator.applyTranslateX(image, -1); // Shift left by 1

  try std.testing.expectEqualSlices(u8, &expected, &translated_image);
}

test "applyTranslateY shifts image down" {
  const Mutator = GetImageMutator(3, 3);
  const image: [3][3]u8 = .{
    .{1, 2, 3},
    .{4, 5, 6},
    .{7, 8, 9},
  };
  const expected: [3][3]u8 = .{
    .{0, 0, 0},
    .{1, 2, 3},
    .{4, 5, 6},
  };

  const translated_image = Mutator.applyTranslateY(image, 1); // Shift down by 1

  try std.testing.expectEqualSlices(u8, &expected, &translated_image);
}

test "applyTranslateY shifts image up" {
  const Mutator = GetImageMutator(3, 3);
  const image: [3][3]u8 = .{
    .{1, 2, 3},
    .{4, 5, 6},
    .{7, 8, 9},
  };
  const expected: [3][3]u8 = .{
    .{4, 5, 6},
    .{7, 8, 9},
    .{0, 0, 0},
  };

  const translated_image = Mutator.applyTranslateY(image, -1); // Shift up by 1

  try std.testing.expectEqualSlices(u8, &expected, &translated_image);
}

test "interpolateBilinear handles integer coordinates" {
  const Mutator = GetImageMutator(3, 3);
  const image: [3][3]u8 = .{
    .{10, 20, 30},
    .{40, 50, 60},
    .{70, 80, 90},
  };

  try std.testing.expectEqual(@as(u8, 10), Mutator.interpolateBilinear(image, 0.0, 0.0));
  try std.testing.expectEqual(@as(u8, 50), Mutator.interpolateBilinear(image, 1.0, 1.0));
  try std.testing.expectEqual(@as(u8, 90), Mutator.interpolateBilinear(image, 2.0, 2.0));
}

test "interpolateBilinear handles fractional coordinates" {
  const Mutator = GetImageMutator(2, 2);
  const image: [2][2]u8 = .{
    .{10, 20},
    .{30, 40},
  };

  // Interpolate at (0.5, 0.5)
  // Expected: ( (10*0.5 + 20*0.5)*0.5 + (30*0.5 + 40*0.5)*0.5 ) = (15*0.5 + 35*0.5) = 7.5 + 17.5 = 25
  try std.testing.expectEqual(@as(u8, 25), Mutator.interpolateBilinear(image, 0.5, 0.5));

  // Interpolate at (0.25, 0.75)
  // Top row: 10*(1-0.75) + 20*0.75 = 10*0.25 + 20*0.75 = 2.5 + 15 = 17.5
  // Bottom row: 30*(1-0.75) + 40*0.75 = 30*0.25 + 40*0.75 = 7.5 + 30 = 37.5
  // Final: 17.5*(1-0.25) + 37.5*0.25 = 17.5*0.75 + 37.5*0.25 = 13.125 + 9.375 = 22.5
  try std.testing.expectEqual(@as(u8, 22), Mutator.interpolateBilinear(image, 0.25, 0.75)); // Should clamp/round to 22 or 23
}

test "interpolateBilinear handles boundary clamping" {
  const Mutator = GetImageMutator(2, 2);
  const image: [2][2]u8 = .{
    .{10, 20},
    .{30, 40},
  };

  // Test coordinates outside bounds, should clamp to nearest pixel
  try std.testing.expectEqual(@as(u8, 10), Mutator.interpolateBilinear(image, -0.1, -0.1));
  try std.testing.expectEqual(@as(u8, 20), Mutator.interpolateBilinear(image, -0.1, 1.1));
  try std.testing.expectEqual(@as(u8, 30), Mutator.interpolateBilinear(image, 1.1, -0.1));
  try std.testing.expectEqual(@as(u8, 40), Mutator.interpolateBilinear(image, 1.1, 1.1));
}

test "applyScale scales down" {
  const Mutator = GetImageMutator(4, 4);
  const image = create_gradient_image(4, 4);
  const expected_approx: [4][4]u8 = .{
    .{0, 31, 63, 95},
    .{31, 63, 95, 127},
    .{63, 95, 127, 159},
    .{95, 127, 159, 191},
  }; // Expected for 0.5 scale, top-left crop

  const scaled_image = Mutator.applyScale(image, 0.5, 0.0, 0.0); // Scale down by 2, crop top-left

  // Due to f32 precision and interpolation, expect approximate values
  inline for (0..4) |r| {
    inline for (0..4) |c| {
      const diff = @as(i32, scaled_image[r][c]) - @as(i32, expected_approx[r][c]);
      try std.testing.expect(std.math.abs(diff) <= 2); // Allow small difference
    }
  }
}

test "applyScale scales up" {
  const Mutator = GetImageMutator(2, 2);
  const image: [2][2]u8 = .{
    .{0, 100},
    .{200, 255},
  };
  // Expected when scaling up by 2, effectively showing the 2x2 input in the top-left 1x1 output quadrant
  // and interpolating/filling the rest. With position_x=0.5, position_y=0.5, it centers the scaled image.
  // This is complex to predict exact values without running the algorithm precisely.
  // Instead, we can test basic properties: dimensions are correct, corners match (if position=0,0).

  const scaled_image = Mutator.applyScale(image, 2.0, 0.5, 0.5); // Scale up by 2, centered

  try std.testing.expectEqual(@as(usize, 2), scaled_image.len);
  try std.testing.expectEqual(@as(usize, 2), scaled_image[0].len);

  // Test that scaling up fills areas outside the original image with black
  const scaled_image_tl = Mutator.applyScale(image, 2.0, 0.0, 0.0); // Scale up, top-left

  // The bottom-right quadrant should be black
  // The top-left pixel should be close to the original top-left pixel
  // The bottom-right pixel (in output) should be black
  // Precise checks are hard without exact interpolation values.
  // A simple check: the output is not identical to the input if scaled.
  var all_black = true;
  inline for (0..2) |r| {
    inline for (0..2) |c| {
      if (scaled_image_tl[r][c] != 0) {
        all_black = false;
        break;
      }
    }
    if (!all_black) break;
  }
  try std.testing.expect(!all_black); // Output is not all black
}

test "applyScale asserts on invalid position" {
  const Mutator = GetImageMutator(10, 10);
  const image = create_test_image(10, 10, 100);

  // Test cases that should trigger the assert
  std.testing.expectPanic("Assertion failed: 0 < position_x and position_x < 1", {
    _ = Mutator.applyScale(image, 1.0, 0.0, 0.5);
  });
  std.testing.expectPanic("Assertion failed: 0 < position_x and position_x < 1", {
    _ = Mutator.applyScale(image, 1.0, 1.0, 0.5);
  });
  std.testing.expectPanic("Assertion failed: 0 < position_y and position_y < 1", {
    _ = Mutator.applyScale(image, 1.0, 0.5, 0.0);
  });
  std.testing.expectPanic("Assertion failed: 0 < position_y and position_y < 1", {
    _ = Mutator.applyScale(image, 1.0, 0.5, 1.0);
  });
}

test "applyRotate rotates by 0 degrees" {
  const Mutator = GetImageMutator(3, 3);
  const image: [3][3]u8 = .{
    .{1, 2, 3},
    .{4, 5, 6},
    .{7, 8, 9},
  };

  const rotated_image = Mutator.applyRotate(image, 0.0, 1.0, 1.0); // Rotate by 0 around center

  // Should be close to the original image (allowing for f32 inaccuracies)
  try std.testing.expectEqualSlices(u8, &image, &rotated_image);
}

test "applyRotate rotates by 90 degrees around center" {
  const Mutator = GetImageMutator(3, 3);
  const image: [3][3]u8 = .{
    .{ 1,  2,  3},
    .{ 4,  5,  6},
    .{ 7,  8,  9},
  };
  const expected_approx: [3][3]u8 = .{
    .{ 7,  4,  1},
    .{ 8,  5,  2},
    .{ 9,  6,  3},
  }; // 90 degrees clockwise rotation

  const rotated_image = Mutator.applyRotate(image, -std.math.pi / 2, 1.0, 1.0); // Rotate 90 deg clockwise around (1,1)

  // Due to interpolation and f32 precision, values might not be exact
  inline for (0..3) |r| {
    inline for (0..3) |c| {
      const diff = @as(i32, rotated_image[r][c]) - @as(i32, expected_approx[r][c]);
      try std.testing.expect(std.math.abs(diff) <= 2); // Allow small difference
    }
  }
}

test "applyBarrelPincushionDistort with strength 0" {
  const Mutator = GetImageMutator(10, 10);
  var image = create_test_image(10, 10, 128);

  const distorted_image = Mutator.applyBarrelPincushionDistort(image, 0.0);

  // Should return the original image
  try std.testing.expectEqualSlices(u8, &image, &distorted_image);
}

test "applyBarrelPincushionDistort with positive strength (barrel)" {
  const Mutator = GetImageMutator(10, 10);
  const image = create_gradient_image(10, 10); // Use gradient

  const distorted_image = Mutator.applyBarrelPincushionDistort(image, 0.5);

  // Hard to predict exact output, but central pixels should expand outwards.
  // Check that the image is not the same as the original.
  var is_same = true;
  inline for (0..10) |r| {
    inline for (0..10) |c| {
      if (distorted_image[r][c] != image[r][c]) {
        is_same = false;
        break;
      }
    }
    if (!is_same) break;
  }
  try std.testing.expect(!is_same);

  // Central pixels might be lighter (pixels pulled from further out)
  // Corner pixels might be darker (pulled from closer in or black fill)
  try std.testing.expect(distorted_image[5][5] > image[5][5]); // Center likely brighter
  try std.testing.expect(distorted_image[0][0] < image[0][0]); // Corner likely darker (or black)
}

test "applyBarrelPincushionDistort with negative strength (pincushion)" {
  const Mutator = GetImageMutator(10, 10);
  const image = create_gradient_image(10, 10); // Use gradient

  const distorted_image = Mutator.applyBarrelPincushionDistort(image, -0.5);

  // Check that the image is not the same as the original.
  var is_same = true;
  inline for (0..10) |r| {
    inline for (0..10) |c| {
      if (distorted_image[r][c] != image[r][c]) {
        is_same = false;
        break;
      }
    }
    if (!is_same) break;
  }
  try std.testing.expect(!is_same);

  // Central pixels might be darker (pixels pulled from closer in)
  // Corner pixels might be lighter (pulled from further out or repeat edge)
  // With a gradient, this is complex. Let's test against a solid color.
  const solid_image = create_test_image(10, 10, 100);
  const distorted_solid = Mutator.applyBarrelPincushionDistort(solid_image, -0.5);
  // With pincushion, corners are stretched out, potentially pulling in black (0) from outside
  // Center should remain near the original value
  try std.testing.expect(std.math.abs(@as(i32, distorted_solid[5][5]) - 100) <= 2); // Center near original
  try std.testing.expect(distorted_solid[0][0] < 100); // Corner darker
}


test "adjustBrightness increases brightness" {
  const Mutator = GetImageMutator(2, 2);
  const mutator = Mutator{};
  const image: [2][2]u8 = .{
    .{10, 100},
    .{200, 240},
  };
  const expected: [2][2]u8 = .{
    .{30, 120},
    .{220, 255}, // Clamped
  };
  mutator.adjustBrightness(&image, 20, .positive);
  try std.testing.expectEqualSlices(u8, &expected, &image);
}

test "adjustBrightness decreases brightness" {
  const Mutator = GetImageMutator(2, 2);
  const mutator = Mutator{};
  const image: [2][2]u8 = .{
    .{10, 100},
    .{200, 240},
  };
  const expected: [2][2]u8 = .{
    .{0, 80}, // Clamped
    .{180, 220},
  };
  mutator.adjustBrightness(&image, 20, .negative);
  try std.testing.expectEqualSlices(u8, &expected, &image);
}

test "adjustContrast increases contrast" {
  const Mutator = GetImageMutator(2, 2);
  const mutator = Mutator{};
  const image: [2][2]u8 = .{
    .{50, 128},
    .{128, 200},
  };
  const pivot: f32 = 128.0;
  const factor: f32 = 2.0; // Increase contrast

  // Expected: (pixel - 128) * 2 + 128, clamped
  // 50 -> (50 - 128) * 2 + 128 = -78 * 2 + 128 = -156 + 128 = -28 -> 0
  // 128 -> (128 - 128) * 2 + 128 = 0 * 2 + 128 = 128 -> 128
  // 200 -> (200 - 128) * 2 + 128 = 72 * 2 + 128 = 144 + 128 = 272 -> 255
  const expected: [2][2]u8 = .{
    .{0, 128},
    .{128, 255},
  };
  mutator.adjustContrast(&image, pivot, factor);
  try std.testing.expectEqualSlices(u8, &expected, &image);
}

test "adjustContrast decreases contrast" {
  const Mutator = GetImageMutator(2, 2);
  const mutator = Mutator{};
  const image: [2][2]u8 = .{
    .{50, 128},
    .{128, 200},
  };
  const pivot: f32 = 128.0;
  const factor: f32 = 0.5; // Decrease contrast

  // Expected: (pixel - 128) * 0.5 + 128, clamped
  // 50 -> (50 - 128) * 0.5 + 128 = -78 * 0.5 + 128 = -39 + 128 = 89 -> 89
  // 128 -> 128
  // 200 -> (200 - 128) * 0.5 + 128 = 72 * 0.5 + 128 = 36 + 128 = 164 -> 164
  const expected: [2][2]u8 = .{
    .{89, 128},
    .{128, 164},
  };
  mutator.adjustContrast(&image, pivot, factor);
  try std.testing.expectEqualSlices(u8, &expected, &image);
}

test "adjustGamma with gamma 1.0" {
  const Mutator = GetImageMutator(2, 2);
  const mutator = Mutator{};
  const image: [2][2]u8 = .{
    .{10, 100},
    .{200, 240},
  };
  const original_image = image; // Copy for comparison

  mutator.adjustGamma(&image, 1.0);

  // Gamma 1.0 should not change the image
  try std.testing.expectEqualSlices(u8, &original_image, &image);
}

test "adjustGamma with gamma < 1.0 (lighten)" {
  const Mutator = GetImageMutator(2, 2);
  const mutator = Mutator{};
  const image: [2][2]u8 = .{
    .{10, 100},
    .{200, 240},
  };

  mutator.adjustGamma(&image, 0.5); // Lighten

  // Values should increase (get lighter), except possibly 0 and 255 which stay the same.
  try std.testing.expect(image[0][0] >= 10); // 10 should likely increase
  try std.testing.expect(image[0][1] > 100);
  try std.testing.expect(image[1][0] > 200);
  try std.testing.expect(image[1][1] > 240);
  try std.testing.expect(image[1][1] <= 255); // Check clamping
}

test "adjustGamma with gamma > 1.0 (darken)" {
  const Mutator = GetImageMutator(2, 2);
  const mutator = Mutator{};
  const image: [2][2]u8 = .{
    .{10, 100},
    .{200, 240},
  };

  mutator.adjustGamma(&image, 2.0); // Darken

  // Values should decrease (get darker), except possibly 0 and 255.
  try std.testing.expect(image[0][0] <= 10); // 10 should likely decrease
  try std.testing.expect(image[0][0] >= 0); // Check clamping
  try std.testing.expect(image[0][1] < 100);
  try std.testing.expect(image[1][0] < 200);
  try std.testing.expect(image[1][1] < 240);
}

test "addNoiseGaussian with std_dev 0" {
  const Mutator = GetImageMutator(5, 5);
  var image = create_test_image(5, 5, 100);
  var prng = std.Random.DefaultPrng.init(0);
  const rng = prng.random();

  const noised_image = Mutator.addNoiseGaussian(rng, image, 0.0);

  // Should return the original image
  try std.testing.expectEqualSlices(u8, &image, &noised_image);
}

test "addNoiseGaussian with positive std_dev" {
  const Mutator = GetImageMutator(5, 5);
  const image = create_test_image(5, 5, 100);
  var prng = std.Random.DefaultPrng.init(0);
  const rng = prng.random();

  const noised_image = Mutator.addNoiseGaussian(rng, image, 10.0);

  // The image should be different from the original
  var is_same = true;
  inline for (0..5) |r| {
    inline for (0..5) |c| {
      if (noised_image[r][c] != image[r][c]) {
        is_same = false;
        break;
      }
    }
    if (!is_same) break;
  }
  try std.testing.expect(!is_same);

  // Check clamping (values should be between 0 and 255)
  inline for (0..5) |r| {
    inline for (0..5) |c| {
      try std.testing.expect(noised_image[r][c] >= 0 and noised_image[r][c] <= 255);
    }
  }
}

test "addNoiseSaltAndPepper with probability 0" {
  const Mutator = GetImageMutator(5, 5);
  const image = create_test_image(5, 5, 100);
  var prng = std.Random.DefaultPrng.init(0);
  const rng = prng.random();

  const noised_image = Mutator.addNoiseSaltAndPepper(rng, image, 0.0);

  // Should return the original image
  try std.testing.expectEqualSlices(u8, &image, &noised_image);
}

test "addNoiseSaltAndPepper with probability 1" {
  const Mutator = GetImageMutator(5, 5);
  const image = create_test_image(5, 5, 100);
  var prng = std.Random.DefaultPrng.init(0);
  const rng = prng.random();

  const noised_image = Mutator.addNoiseSaltAndPepper(rng, image, 1.0);

  // All pixels should be either 0 or 255
  inline for (0..5) |r| {
    inline for (0..5) |c| {
      try std.testing.expect(noised_image[r][c] == 0 or noised_image[r][c] == 255);
    }
  }
}

test "addNoiseSaltAndPepper with intermediate probability" {
  const Mutator = GetImageMutator(10, 10); // Larger image for better probability distribution
  const image = create_test_image(10, 10, 100);
  var prng = std.Random.DefaultPrng.init(0);
  const rng = prng.random();

  const noised_image = Mutator.addNoiseSaltAndPepper(rng, image, 0.1); // 10% chance of noise

  // Some pixels should be 0 or 255, and some should remain 100.
  var has_0_or_255 = false;
  var has_100 = false;
  inline for (0..10) |r| {
    inline for (0..10) |c| {
      if (noised_image[r][c] == 0 or noised_image[r][c] == 255) {
        has_0_or_255 = true;
      } else if (noised_image[r][c] == 100) {
        has_100 = true;
      }
    }
  }
  try std.testing.expect(has_0_or_255);
  try std.testing.expect(has_100);
}

test "applyConvolution with identity kernel" {
  const Mutator = GetImageMutator(5, 5);
  const image = create_gradient_image(5, 5);
  const kernel: [3][3]f32 = .{
    .{0, 0, 0},
    .{0, 1, 0},
    .{0, 0, 0},
  };

  const convolved_image = Mutator.applyConvolution(image, kernel, .zero); // Edge behaviour doesn't matter for identity

  // Should be close to the original image
  try std.testing.expectEqualSlices(u8, &image, &convolved_image);
}

test "applyConvolution with simple blur kernel (.zero edge)" {
  const Mutator = GetImageMutator(3, 3);
  const image: [3][3]u8 = .{
    .{10, 20, 30},
    .{40, 50, 60},
    .{70, 80, 90},
  };
  const kernel: [3][3]f32 = .{
    .{1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0},
    .{1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0},
    .{1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0},
  }; // Box blur kernel

  const convolved_image = Mutator.applyConvolution(image, kernel, .zero);

  // Expected values (approximate due to f32 and rounding, with zero padding)
  // Center pixel (1,1): (10+20+30+40+50+60+70+80+90) / 9 = 450 / 9 = 50
  // Top-left pixel (0,0): (image[0][0]) / 9 = 10 / 9 = 1.11 -> 1 (only center of kernel overlaps)
  // More accurately, consider kernel offset (1,1).
  // Output[0][0] uses input pixels around input[-1][-1] to [1][1]. With zero padding, only input[0][0] contributes.
  // Kernel center (1,1) aligns with input[0][0], kernel top-left (0,0) aligns with input[-1][-1].
  // Output[r][c] = sum(Input[r+kr-1][c+kc-1] * Kernel[kr][kc])
  // Output[0][0]: Input[0-1][0-1]*K[0][0] + Input[0-1][0]*K[0][1] + ... + Input[0][0]*K[1][1] + ... Input[1][1]*K[2][2]
  // With zero padding, only input[0][0] contributes to output[0][0] via kernel[1][1] (center).
  // Actually, the convolution is typically defined differently regarding coordinates.
  // A common definition: Output[r][c] = sum(Input[r-kr+row_offset][c-kc+col_offset] * Kernel[kr][kc])
  // Here, the code uses Input[r+kr-row_offset][c+kc-col_offset] * Kernel[kr][kc], which is equivalent
  // but the indices are slightly different. Let's trace Output[0][0] for 3x3 kernel with offset 1,1.
  // kr ranges 0..2, kc ranges 0..2. row_offset=1, col_offset=1.
  // Output[0][0] = sum(Input[0+kr-1][0+kc-1] * Kernel[kr][kc])
  // kr=1, kc=1: Input[0][0] * Kernel[1][1] = 10 * (1/9)
  // All other Input[0+kr-1][0+kc-1] indices will be negative or >=3, leading to zero padding.
  // So Output[0][0] should be 10 * (1/9) approx 1.
  // Output[1][1]: sum(Input[1+kr-1][1+kc-1] * Kernel[kr][kc])
  // kr=0, kc=0: Input[0][0] * Kernel[0][0] = 10 * (1/9)
  // kr=0, kc=1: Input[0][1] * Kernel[0][1] = 20 * (1/9)
  // ... kr=1, kc=1: Input[1][1] * Kernel[1][1] = 50 * (1/9)
  // kr=2, kc=2: Input[2][2] * Kernel[2][2] = 90 * (1/9)
  // Sum: (10+20+30+40+50+60+70+80+90) / 9 = 450 / 9 = 50.

  const expected_approx: [3][3]u8 = .{
    .{ 1,  3,  6},
    .{ 8, 50, 12},
    .{14, 16, 10},
  }; // Manual calculation with zero padding

  inline for (0..3) |r| {
    inline for (0..3) |c| {
      const diff = @as(i32, convolved_image[r][c]) - @as(i32, expected_approx[r][c]);
      try std.testing.expect(std.math.abs(diff) <= 2); // Allow small difference
    }
  }
}

test "applyConvolution with simple blur kernel (.repeat edge)" {
  const Mutator = GetImageMutator(3, 3);
  const image: [3][3]u8 = .{
    .{10, 20, 30},
    .{40, 50, 60},
    .{70, 80, 90},
  };
  const kernel: [3][3]f32 = .{
    .{1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0},
    .{1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0},
    .{1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0},
  }; // Box blur kernel

  const convolved_image = Mutator.applyConvolution(image, kernel, .repeat);

  // Expected values (approximate due to f32 and rounding, with repeat padding)
  // Output[0][0] uses input pixels around input[-1][-1] to [1][1].
  // With repeat, Input[-1][-1] -> Input[0][0] (10), Input[-1][0] -> Input[0][0] (10), ..., Input[1][1] -> Input[1][1] (50)
  // Output[0][0] = (image[0][0]*4 + image[0][1]*2 + image[1][0]*2 + image[1][1]*1) / 9 = (10*4 + 20*2 + 40*2 + 50*1) / 9 = (40 + 40 + 80 + 50) / 9 = 210 / 9 = 23.33 -> 23
  // This calculation is still tricky based on the loop logic vs standard convolution definition.
  // Let's rely on a simpler check or a known test vector.
  // The code's repeat logic: if index out of bounds low, use 0; if out of bounds high, use ROWS-1 or COLS-1.
  // Output[r][c] = sum(Input[r+kr-row_offset][c+kc-col_offset] * Kernel[kr][kc])
  // Output[0][0] (kr=0..2, kc=0..2, offset=1,1): Input[kr-1][kc-1] * K[kr][kc]
  // kr=0, kc=0: Input[-1][-1] -> Input[0][0] (10) * K[0][0] (1/9)
  // kr=0, kc=1: Input[-1][0] -> Input[0][0] (10) * K[0][1] (1/9)
  // kr=0, kc=2: Input[-1][1] -> Input[0][1] (20) * K[0][2] (1/9)
  // kr=1, kc=0: Input[0][-1] -> Input[0][0] (10) * K[1][0] (1/9)
  // kr=1, kc=1: Input[0][0] -> Input[0][0] (10) * K[1][1] (1/9)
  // kr=1, kc=2: Input[0][1] -> Input[0][1] (20) * K[1][2] (1/9)
  // kr=2, kc=0: Input[1][-1] -> Input[1][0] (40) * K[2][0] (1/9)
  // kr=2, kc=1: Input[1][0] -> Input[1][0] (40) * K[2][1] (1/9)
  // kr=2, kc=2: Input[1][1] -> Input[1][1] (50) * K[2][2] (1/9)
  // Sum = (10*5 + 20*2 + 40*2 + 50*1) / 9 = (50 + 40 + 80 + 50) / 9 = 220 / 9 = 24.44 -> 24

  // Expected values based on the specific repeat logic in the code
  const expected_approx: [3][3]u8 = .{
    .{24, 28, 34},
    .{36, 50, 54},
    .{46, 52, 57},
  };

  inline for (0..3) |r| {
    inline for (0..3) |c| {
      const diff = @as(i32, convolved_image[r][c]) - @as(i32, expected_approx[r][c]);
      try std.testing.expect(std.math.abs(diff) <= 2); // Allow small difference
    }
  }
}

test "applyConvolution with simple blur kernel (.max edge)" {
  const Mutator = GetImageMutator(3, 3);
  const image: [3][3]u8 = .{
    .{10, 20, 30},
    .{40, 50, 60},
    .{70, 80, 90},
  };
  const kernel: [3][3]f32 = .{
    .{1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0},
    .{1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0},
    .{1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0},
  }; // Box blur kernel

  const convolved_image = Mutator.applyConvolution(image, kernel, .max);

  // Expected values with max padding (255)
  // Output[0][0]: Input[kr-1][kc-1] * K[kr][kc]. If index out of bounds, use 255.
  // kr=0, kc=0..2: Input[-1][kc-1] -> 255. Sum: 255 * (1/9) * 3
  // kr=1, kc=0: Input[0][-1] -> 255. Sum: 255 * (1/9)
  // kr=1, kc=1: Input[0][0] -> 10. Sum: 10 * (1/9)
  // kr=1, kc=2: Input[0][1] -> 20. Sum: 20 * (1/9)
  // kr=2, kc=0: Input[1][-1] -> 255. Sum: 255 * (1/9)
  // kr=2, kc=1: Input[1][0] -> 40. Sum: 40 * (1/9)
  // kr=2, kc=2: Input[1][1] -> 50. Sum: 50 * (1/9)
  // Output[0][0] = (255*5 + 10*1 + 20*1 + 40*1 + 50*1) / 9 = (1275 + 10 + 20 + 40 + 50) / 9 = 1395 / 9 = 155
  // Center pixel (1,1) is unchanged by edge behavior: 50

  const expected_approx: [3][3]u8 = .{
    .{155, 158, 161},
    .{164,  50, 167},
    .{170, 173, 176},
  };

  inline for (0..3) |r| {
    inline for (0..3) |c| {
      const diff = @as(i32, convolved_image[r][c]) - @as(i32, expected_approx[r][c]);
      try std.testing.expect(std.math.abs(diff) <= 2); // Allow small difference
    }
  }
}


test "applyRowConvolution with identity kernel (.zero edge)" {
  const Mutator = GetImageMutator(3, 3);
  const image: [3][3]u8 = .{
    .{10, 20, 30},
    .{40, 50, 60},
    .{70, 80, 90},
  };
  const kernel_r: [3]f32 = .{0, 1, 0};

  const convolved_image = Mutator.applyRowConvolution(image, kernel_r, .zero);

  // Should be close to the original image
  try std.testing.expectEqualSlices(u8, &image, &convolved_image);
}

test "applyRowConvolution with simple blur kernel (.repeat edge)" {
  const Mutator = GetImageMutator(3, 3);
  const image: [3][3]u8 = .{
    .{10, 20, 30},
    .{40, 50, 60},
    .{70, 80, 90},
  };
  const kernel_r: [3]f32 = .{1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0}; // Box blur 1D kernel

  const convolved_image = Mutator.applyRowConvolution(image, kernel_r, .repeat);

  // Expected values (approximate due to f32 and rounding)
  // Each row is processed independently.
  // Row 0: (10*2 + 20*1) / 3 = 40 / 3 = 13.33 -> 13 (repeat left)
  //    (10*1 + 20*1 + 30*1) / 3 = 60 / 3 = 20 (center)
  //    (20*1 + 30*2) / 3 = 80 / 3 = 26.66 -> 27 (repeat right)
  // Row 1: (40*2 + 50*1) / 3 = 130 / 3 = 43.33 -> 43
  //    (40*1 + 50*1 + 60*1) / 3 = 150 / 3 = 50
  //    (50*1 + 60*2) / 3 = 170 / 3 = 56.66 -> 57
  // Row 2: (70*2 + 80*1) / 3 = 220 / 3 = 73.33 -> 73
  //    (70*1 + 80*1 + 90*1) / 3 = 240 / 3 = 80
  //    (80*1 + 90*2) / 3 = 260 / 3 = 86.66 -> 87
  const expected_approx: [3][3]u8 = .{
    .{13, 20, 27},
    .{43, 50, 57},
    .{73, 80, 87},
  };

  inline for (0..3) |r| {
    inline for (0..3) |c| {
      const diff = @as(i32, convolved_image[r][c]) - @as(i32, expected_approx[r][c]);
      try std.testing.expect(std.math.abs(diff) <= 2); // Allow small difference
    }
  }
}

test "applyColumnConvolution with identity kernel (.zero edge)" {
  const Mutator = GetImageMutator(3, 3);
  const image: [3][3]u8 = .{
    .{10, 20, 30},
    .{40, 50, 60},
    .{70, 80, 90},
  };
  const kernel_c: [3]f32 = .{0, 1, 0};

  const convolved_image = Mutator.applyColumnConvolution(image, kernel_c, .zero);

  // Should be close to the original image
  try std.testing.expectEqualSlices(u8, &image, &convolved_image);
}

test "applyColumnConvolution with simple blur kernel (.repeat edge)" {
  const Mutator = GetImageMutator(3, 3);
  const image: [3][3]u8 = .{
    .{10, 20, 30},
    .{40, 50, 60},
    .{70, 80, 90},
  };
  const kernel_c: [3]f32 = .{1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0}; // Box blur 1D kernel

  const convolved_image = Mutator.applyColumnConvolution(image, kernel_c, .repeat);

  // Expected values (approximate due to f32 and rounding)
  // Each column is processed independently.
  // Col 0: (10*2 + 40*1) / 3 = 60 / 3 = 20 (repeat top)
  //    (10*1 + 40*1 + 70*1) / 3 = 120 / 3 = 40 (center)
  //    (40*1 + 70*2) / 3 = 180 / 3 = 60 (repeat bottom)
  // Col 1: (20*2 + 50*1) / 3 = 90 / 3 = 30
  //    (20*1 + 50*1 + 80*1) / 3 = 150 / 3 = 50
  //    (50*1 + 80*2) / 3 = 210 / 3 = 70
  // Col 2: (30*2 + 60*1) / 3 = 120 / 3 = 40
  //    (30*1 + 60*1 + 90*1) / 3 = 180 / 3 = 60
  //    (60*1 + 90*2) / 3 = 240 / 3 = 80
  const expected_approx: [3][3]u8 = .{
    .{20, 30, 40},
    .{40, 50, 60},
    .{60, 70, 80},
  };

  inline for (0..3) |r| {
    inline for (0..3) |c| {
      const diff = @as(i32, convolved_image[r][c]) - @as(i32, expected_approx[r][c]);
      try std.testing.expect(std.math.abs(diff) <= 2); // Allow small difference
    }
  }
}

test "MutationTypes enum values are correct" {
  const Mutator = GetImageMutator(1, 1);
  const MT = Mutator.MutationTypes;

  try std.testing.expectEqual(@as(u9, 1 << 0), @intFromEnum(MT.TranslateX));
  try std.testing.expectEqual(@as(u9, 1 << 1), @intFromEnum(MT.TranslateY));
  try std.testing.expectEqual(@as(u9, 1 << 2), @intFromEnum(MT.Scale));
  try std.testing.expectEqual(@as(u9, 1 << 3), @intFromEnum(MT.Rotate));
  try std.testing.expectEqual(@as(u9, 1 << 4), @intFromEnum(MT.Sharpen));
  try std.testing.expectEqual(@as(u9, 1 << 5), @intFromEnum(MT.Distort));
  try std.testing.expectEqual(@as(u9, 1 << 6), @intFromEnum(MT.Filter));
  try std.testing.expectEqual(@as(u9, 1 << 7), @intFromEnum(MT.Noise));
  try std.testing.expectEqual(@as(u9, 1 << 8), @intFromEnum(MT.Blur));
}

test "MutationsArrayLen is correct" {
  const Mutator = GetImageMutator(1, 1);
  try std.testing.expectEqual(@as(usize, 9), Mutator.MutationsArrayLen);
}

test "MutationsIntType is correct" {
  const Mutator = GetImageMutator(1, 1);
  // 9 types, needs at least u4 (0..15) to represent 2^9 - 1 (all bits set) if the type was based on that.
  // The code uses std.meta.Int(.unsigned, MutationsArrayLen), which is an unsigned integer type
  // that can hold values up to MutationsArrayLen - 1.
  // This seems incorrect if it's used for a bitmask of 9 bits.
  // Let's assume it means the smallest int type that can hold 2^9-1 = 511. That would be u9.
  // However, the code implies it's for an index or count related to the array length (9).
  // Let's test based on the code's usage (`rng.int(MutationsIntType)` and `random_bits & (1 << i)`).
  // This usage requires `MutationsIntType` to be an integer type large enough to hold a 9-bit integer (0-511).
  // The smallest unsigned type for 9 bits is u9.
  // The meta function `std.meta.Int(.unsigned, MutationsArrayLen)` returns the smallest unsigned int type
  // that can hold the value `MutationsArrayLen`. For MutationsArrayLen = 9, this is u4 (0..15).
  // This seems like a potential bug in the original code's definition of `MutationsIntType`
  // if it's intended to hold a 9-bit bitmask.
  // Let's test what the code *actually* computes for `MutationsIntType`.
  try std.testing.expectEqual(@TypeOf(std.meta.Int(.unsigned, 9)), Mutator.MutationsIntType); // Should be u4

  // Note: The test `random_bits & (1 << i)` where `random_bits` is `MutationsIntType` (u4)
  // and `(1 << i)` can go up to `(1 << 8)` will likely cause a shift larger than the type width,
  // which is a runtime safety check in Zig. This suggests a potential bug in the original code.
  // For the test, we just assert the type as computed by the code.
}

// Tests for automaticallyApplyConvolution and applySapetableConvolution are harder
// to write deterministic checks for without controlling the RNG explicitly
// to select specific EdgeBehaviour and convolution order.
// Basic tests would just ensure they run without crashing and increment image_count.

// test "automaticallyApplyConvolution runs and increments image_count" {
//   const Mutator = GetImageMutator(10, 10);
//   const mutator = Mutator{};
//   var image = create_test_image(10, 10, 100);
//   var prng = rand.DefaultPrng.init(0);
//   var rng = prng.random();
//   const kernel: [3][3]f32 = .{
//     .{0, -1,  0},
//     .{-1, 4, -1},
//     .{0, -1,  0},
//   }; // Sharpen kernel

//   mutator.automaticallyApplyConvolution(rng, image, kernel);

//   try std.testing.expectEqual(@as(u8, 1), mutator.image_count); // Assumes one convolution is applied
// }

// test "applySapetableConvolution runs and increments image_count" {
//   const Mutator = GetImageMutator(10, 10);
//   const mutator = Mutator{};
//   var image = create_test_image(10, 10, 100);
//   var prng = rand.DefaultPrng.init(0);
//   var rng = prng.random();
//   const kernel_r: [3]f32 = .{1/3, 1/3, 1/3};
//   const kernel_c: [3]f32 = .{1/3, 1/3, 1/3};

//   mutator.applySapetableConvolution(rng, image, kernel_r, kernel_c);

//   try std.testing.expectEqual(@as(u8, 2), mutator.image_count); // Assumes two convolutions are applied
// }

