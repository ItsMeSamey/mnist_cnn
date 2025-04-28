const std = @import("std");

pub fn GetImageMutator(comptime ROWS: u32, comptime COLS: u32) type {
  return struct {
    images: [16][ROWS][COLS]u8 = undefined,
    image_count: u8 = 0,
    pub const MutationTypes = enum(u8) {
      TranslateX = 0, // Left / Right
      TranslateY = 1, // Up / Down
      Scale = 2, // Zoom / Shrink
      Rotate = 3, // Clockwise / Counter-Clockwise
      Sharpen = 4, // Sharpen (2 variants)
      Distort = 5, // Barrel / Pincushion
      Filter = 6, // Brightness / Contrast
      Noise = 7, // Add / Remove Noise
      Blur = 8, // Gaussian Blur / Box Blur / Motion Blur / Lens Blur
      BigSharpen = 9, // Sharpen (2 variants) but with a larger kernel
      BigBlur = 10, // Gaussian Blur / Box Blur but with a larger kernel
      ScaleXY = 11, // Zoom / Shrink with separate X and Y scale factors
    };

    const MutationsArrayLen = std.meta.fields(MutationTypes).len;
    const MutationsIntType = std.meta.Int(.unsigned, MutationsArrayLen);

    pub fn randomlyMutate(self: *@This(), image: [ROWS][COLS]u8, rng: std.Random, comptime all_mutations: bool) void {
      @setEvalBranchQuota(1000_000);
      var array: [MutationsArrayLen]?MutationTypes = undefined;

      if (all_mutations) {
        inline for (0..MutationsArrayLen) |i| {
          array[i] = @enumFromInt(1 << i);
        }
      } else {
        const random_bits = rng.int(MutationsIntType);

        inline for (0..MutationsArrayLen) |i| {
          if (random_bits & (1 << i) == 1 << i) {
            array[i] = @enumFromInt(1 << i);
          } else {
            array[i] = null;
          }
        }
      }

      rng.shuffle(?MutationTypes, &array);

      inline for (array) |mutation_type_| {
        if (mutation_type_) |mutation_type| self.applyMutation(image, mutation_type, rng);
      }
    }

    fn setImage(self: *@This(), image: [ROWS][COLS]u8) void {
      self.images[self.image_count] = image;
      self.image_count += 1;
    }

    fn applyMutation(self: *@This(), image: [ROWS][COLS]u8, mutation_type: MutationTypes, rng: std.Random) void {
      @setEvalBranchQuota(1000_000);
      switch (mutation_type) {
        .TranslateX => {
          self.setImage(applyTranslateX(image, rng.intRangeAtMost(u32, 0, COLS/4), if (rng.boolean()) .positive else .negative));
        },
        .TranslateY => {
          self.setImage(applyTranslateY(image, rng.intRangeAtMost(u32, 0, ROWS/4), if (rng.boolean()) .positive else .negative));
        },
        .Scale => {
          self.setImage(applyScale(image, rng.float(f32) * 0.6 - 0.4, rng.float(f32), rng.float(f32)));
        },
        .Rotate => {
          self.setImage(applyRotate(image, (rng.float(f32) - 0.5) * std.math.pi/2.0, rng.float(f32)/2.0 + 1.0/4.0, rng.float(f32)/2.0 + 1.0/4.0));
        },
        .Sharpen => {
          switch (rng.int(u1)) {
            0 => { // Sharpen v1
              self.automaticallyApplyConvolution(rng, image, [3][3]f32{
                .{ 0, -1,  0},
                .{-1,  5, -1},
                .{ 0, -1,  0},
              });
            },
            1 => { // Sharpen v2
              self.automaticallyApplyConvolution(rng, image, [3][3]f32{
                .{-1, -1, -1},
                .{-1,  9, -1},
                .{-1, -1, -1},
              });
            },
          }
        },
        .Distort => {
          var strength = rng.float(f32) - 0.5;
          if (@abs(strength) < 0.01) strength = std.math.sign(strength) * 0.01;
          if (strength > 0) strength *= 2.0;
          self.setImage(applyBarrelPincushionDistort(image, strength));
        },
        .Filter => {
          self.setImage(switch (rng.intRangeLessThan(u2, 0, 3)) {
            0 => adjustBrightness(image, rng.intRangeAtMost(u8, 0, 256 / 4), if (rng.boolean()) .positive else .negative), // Brightness
            1 => adjustContrast(image, rng.float(f32) * 255, rng.float(f32) * 2 + 0.1), // Contrast
            2 => adjustGamma(image, rng.float(f32) * 1.8 + 0.1), // Gamma
            else => unreachable,
          });
        },
        .Noise => {
          self.setImage(switch (rng.int(u1)) {
            0 => addNoiseGaussian(rng, image, rng.float(f32) * 64),
            1 => addNoiseSaltAndPepper(rng, image, rng.float(f32) * 0.35),
          });
        },
        .Blur => {
          switch (rng.int(u2)) {
            0 => { // Gaussian Blur
              self.applySapetableConvolution(rng, image, [3]f32{1.0/4.0, 2.0/4.0, 1.0/4.0}, [3]f32{1.0/4.0, 2.0/4.0, 1.0/4.0});
            },
            1 => { // Box Blur
              self.applySapetableConvolution(rng, image, [3]f32{1.0/3.0, 1.0/3.0, 1.0/3.0}, [3]f32{1.0/3.0, 1.0/3.0, 1.0/3.0});
            },
            2 => { // Motion Blur
              switch (rng.enumValue(EdgeBehaviour)) {
                inline .repeat, .zero, .max => |eb| {
                  self.setImage(switch (rng.int(u1)) {
                    0 => applyRowConvolution(image, [4]f32{1.0/4.0, 1.0/4.0, 1.0/4.0, 1.0/4.0}, eb), // Horizontal
                    1 => applyColumnConvolution(image, [4]f32{1.0/4.0, 1.0/4.0, 1.0/4.0, 1.0/4.0}, eb), // Vertical
                  });
                }
              }
            },
            3 => { // Lens Blur
              self.automaticallyApplyConvolution(rng, image, [4][4]f32{
                .{0,        1.0/12.0, 1.0/12.0,        0},
                .{1.0/12.0, 1.0/12.0, 1.0/12.0, 1.0/12.0},
                .{1.0/12.0, 1.0/12.0, 1.0/12.0, 1.0/12.0},
                .{0,        1.0/12.0, 1.0/12.0,        0}
              });
            },
          }
        },
        .BigSharpen => {
          switch (rng.int(u2)) {
            0 => { // Sharpen v1
              self.automaticallyApplyConvolution(rng, image, [3][3]f32{
                .{ 0,  0, -1,  0,  0},
                .{ 0,  0, -1,  0,  0},
                .{-1, -1,  9, -1, -1},
                .{ 0,  0, -1,  0,  0},
                .{ 0,  0, -1,  0,  0},
              });
            },
            1 => { // Sharpen v2
              self.automaticallyApplyConvolution(rng, image, [3][3]f32{
                .{-1, -1, -1, -1, -1},
                .{-1, -1, -1, -1, -1},
                .{-1, -1, 25, -1, -1},
                .{-1, -1, -1, -1, -1},
                .{-1, -1, -1, -1, -1},
              }, true);
            },
            2 => { // Sharpen v3
              self.automaticallyApplyConvolution(rng, image, [3][3]f32{
                .{ 0,  0, -1,  0,  0},
                .{ 0, -1, -1, -1,  0},
                .{-1, -1,  9, -1, -1},
                .{ 0, -1, -1, -1,  0},
                .{ 0,  0, -1,  0,  0},
              });
            },
            3 => { // Sharpen v4
              self.automaticallyApplyConvolution(rng, image, [3][3]f32{
                .{ 0, -1, -1, -1,  0},
                .{-1, -1, -1, -1, -1},
                .{-1, -1, 21, -1, -1},
                .{-1, -1, -1, -1, -1},
                .{ 0, -1, -1, -1,  0},
              });
            },
          }
        },
        .BigBlur => {
          switch (rng.int(u1)) {
            0 => { // Gaussian Blur 5*5
              self.applySapetableConvolution(rng, image, [5]f32{1.0/16.0, 4.0/16.0, 6.0/16.0, 4.0/16.0, 1.0/16.0}, [5]f32{1.0/16.0, 4.0/16.0, 6.0/16.0, 4.0/16.0, 1.0/16.0});
            },
            1 => { // Box Blur 5*5
              self.applySapetableConvolution(rng, image, [5]f32{1.0/5.0, 1.0/5.0, 1.0/5.0, 1.0/5.0, 1.0/5.0}, [5]f32{1.0/5.0, 1.0/5.0, 1.0/5.0, 1.0/5.0, 1.0/5.0});
            },
          }
        },
        .ScaleXY => {
          self.setImage(applyScaleXY(image, rng.float(f32) * 0.6 - 0.35, rng.float(f32) * 0.6 - 0.35, rng.float(f32), rng.float(f32)));
        },
      }
    }

    // A helper function to translate an image vertically.
    // Areas outside the translated image within the output frame will be filled with black.
    fn applyTranslateX(image: [ROWS][COLS]u8, delta_y: u32, direction: enum {positive, negative}) [ROWS][COLS]u8 {
      @setEvalBranchQuota(1000_000);
      var output_image: [ROWS][COLS]u8 = undefined;
      switch (direction) {
        inline .positive, .negative => |comptime_direction| {
          for (0..ROWS) |r_out| {
            for (0..COLS) |c_out| {
              if ((comptime_direction == .positive and c_out < delta_y) or (comptime_direction == .negative and c_out >= COLS - delta_y)) {
                output_image[r_out][c_out] = 0; // Black
              } else {
                output_image[r_out][c_out] = image[r_out][if (comptime_direction == .positive) c_out - delta_y else c_out + delta_y];
              }
            }
          }
        }
      }
      return output_image;
    }

    // A helper function to translate an image horizontally.
    // Areas outside the translated image within the output frame will be filled with black.
    fn applyTranslateY(image: [ROWS][COLS]u8, delta_x: u32, direction: enum {positive, negative}) [ROWS][COLS]u8 {
      @setEvalBranchQuota(1000_000);
      var output_image: [ROWS][COLS]u8 = undefined;
      switch (direction) {
        inline .positive, .negative => |comptime_direction| {
          for (0..ROWS) |r_out| {
            for (0..COLS) |c_out| {
              if ((comptime_direction == .positive and r_out < delta_x) or (comptime_direction == .negative and r_out >= ROWS - delta_x)) {
                output_image[r_out][c_out] = 0; // Black
              } else {
                output_image[r_out][c_out] = image[if (comptime_direction == .positive) r_out - delta_x else r_out + delta_x][c_out];
              }
            }
          }
        }
      }
      return output_image;
    }

    // A helper function to scale (resize) an image.
    // This is a geometric transformation that requires resampling.
    fn applyScale(image: [ROWS][COLS]u8, scale_factor: f32, position_x: f32, position_y: f32) [ROWS][COLS]u8 {
      return applyScaleXY(image, scale_factor, scale_factor, position_x, position_y);
    }

    // A helper function to scale (resize) an image with separate X and Y scale factors.
    // This is a geometric transformation that requires resampling.
    fn applyScaleXY(image: [ROWS][COLS]u8, scale_factor_x: f32, scale_factor_y: f32, position_x: f32, position_y: f32) [ROWS][COLS]u8 {
      @setEvalBranchQuota(1000_000);
      std.debug.assert(0 <= position_x and position_x <= 1);
      std.debug.assert(0 <= position_y and position_y <= 1);

      const scaled_rows = @as(f32, ROWS) * scale_factor_y;
      const scaled_cols = @as(f32, COLS) * scale_factor_x;

      const max_crop_top = scaled_rows - @as(f32, ROWS);
      const max_crop_left = scaled_cols - @as(f32, COLS);

      const crop_top_scaled = position_y * max_crop_top;
      const crop_left_scaled = position_x * max_crop_left;

      var output_image: [ROWS][COLS]u8 = undefined;

      for (0..ROWS) |r_out| {
        for (0..COLS) |c_out| {
          const r_scaled = @as(f32, @floatFromInt(r_out)) + crop_top_scaled;
          const c_scaled = @as(f32, @floatFromInt(c_out)) + crop_left_scaled;

          const r_in = r_scaled / scale_factor_y;
          const c_in = c_scaled / scale_factor_x;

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
    fn applyRotate(image: [ROWS][COLS]u8, angle_radians: f32, pivot_x_percent: f32, pivot_y_percent: f32) [ROWS][COLS]u8 {
      const pivot_x = @as(f32, COLS - 1) * pivot_x_percent;
      const pivot_y = @as(f32, ROWS - 1) * pivot_y_percent;
      @setEvalBranchQuota(1000_000);
      var output_image: [ROWS][COLS]u8 = undefined;

      const cos_a = @cos(angle_radians);
      const sin_a = @sin(angle_radians);

      for (0..ROWS) |r_out| {
        for (0..COLS) |c_out| {
          const r_out_translated = @as(f32, @floatFromInt(r_out)) - pivot_y;
          const c_out_translated = @as(f32, @floatFromInt(c_out)) - pivot_x;

          const r_in = r_out_translated * cos_a - c_out_translated * sin_a + pivot_y;
          const c_in = r_out_translated * sin_a + c_out_translated * cos_a + pivot_x;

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
      @setEvalBranchQuota(1000_000);
      if (strength == 0) return image;
      var output_image: [ROWS][COLS]u8 = undefined;

      const center_x = @as(f32, COLS) / 2;
      const center_y = @as(f32, ROWS) / 2;
      const max_radius = std.math.sqrt(center_x * center_x + center_y * center_y);

      for (0..ROWS) |r_out| {
        for (0..COLS) |c_out| {
          const x_out = @as(f32, @floatFromInt(c_out)) - center_x;
          const y_out = @as(f32, @floatFromInt(r_out)) - center_y;
          const dist = std.math.sqrt(x_out * x_out + y_out * y_out);
          const distortion_factor = strength * std.math.pow(f32, dist / max_radius, 2.0);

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
      @setEvalBranchQuota(1000_000);
      const clamped_r = std.math.clamp(r, 0.0, @as(f32, ROWS - 1));
      const clamped_c = std.math.clamp(c, 0.0, @as(f32, COLS - 1));

      const r_base: usize = @intFromFloat(clamped_r);
      const c_base: usize = @intFromFloat(clamped_c);

      const dr = clamped_r - @trunc(clamped_r);
      const dc = clamped_c - @trunc(clamped_c);

      const R1: usize = r_base;
      const R2: usize = @min(ROWS - 1, r_base + 1);
      const C1: usize = c_base;
      const C2: usize = @min(COLS - 1, c_base + 1);

      // Perform bilinear interpolation
      // Interpolate horizontally first
      const interpolated_top = (1.0 - dc) * @as(f32, @floatFromInt(image[R1][C1])) + dc * @as(f32, @floatFromInt(image[R1][C2]));
      const interpolated_bottom = (1.0 - dc) * @as(f32, @floatFromInt(image[R2][C1])) + dc * @as(f32, @floatFromInt(image[R2][C2]));

      // Then interpolate vertically
      const interpolated_value = (1.0 - dr) * interpolated_top + dr * interpolated_bottom;

      return @intFromFloat(@round(std.math.clamp(interpolated_value, 0.0, 255.0)));
    }

    // A helper function to adjust the brightness of an image.
    // This is a per-pixel operation.
    fn adjustBrightness(image: [ROWS][COLS]u8, delta: u8, direction: enum{positive, negative}) [ROWS][COLS]u8 {
      @setEvalBranchQuota(1000_000);
      var retval: [ROWS][COLS]u8 = undefined;

      for (0..ROWS) |r| {
        for (0..COLS) |c| {
          retval[r][c] = switch (direction) {
            .positive => image[r][c] +| delta,
            .negative => image[r][c] -| delta,
          };
        }
      }

      return retval;
    }

    // A helper function to adjust the contrast of an image.
    // This is a per-pixel operation, often centered around the middle gray value (128 for u8).
    fn adjustContrast(image: [ROWS][COLS]u8, pivot: f32, factor: f32) [ROWS][COLS]u8 {
      @setEvalBranchQuota(1000_000);
      var retval: [ROWS][COLS]u8 = undefined;

      for (0..ROWS) |r| {
        for (0..COLS) |c| {
          const adjusted_pixel = (@as(f32, @floatFromInt(image[r][c])) - pivot) * factor + pivot;
          retval[r][c] = @intFromFloat(std.math.clamp(adjusted_pixel, 0, 255));
        }
      }
      
      return retval;
    }

    // A helper function to adjust the gamma level of an image.
    // This is a non-linear per-pixel operation.
    // Values < 1 lighten the image, values > 1 darken the image. Should be > 0.
    fn adjustGamma(image: [ROWS][COLS]u8, gamma: f32) [ROWS][COLS]u8 {
      @setEvalBranchQuota(1000_000);
      var gamma_lookup_table: [256]u8 = undefined;
      inline for (0..256) |i| {
        const corrected_value = std.math.pow(f32, @as(f32, i) / 255, gamma);
        gamma_lookup_table[i] = @intFromFloat(std.math.clamp(corrected_value * 255, 0, 255));
      }

      var retval: [ROWS][COLS]u8 = undefined;

      // Iterate through each pixel of the image and apply the gamma correction
      for (0..ROWS) |r| {
        for (0..COLS) |c| {
          retval[r][c] = gamma_lookup_table[image[r][c]];
        }
      }
      
      return retval;
    }

    // A helper function for adding gaussian noise to an image.
    // Takes the image by value and returns a new image with Gaussian noise added.
    fn addNoiseGaussian(rng: std.Random, image: [ROWS][COLS]u8, std_dev: f32) [ROWS][COLS]u8 {
      @setEvalBranchQuota(1000_000);
      var output_image: [ROWS][COLS]u8 = undefined;

      for (0..ROWS) |r| {
        for (0..COLS) |c| {
          const noised_value = @as(f32, @floatFromInt(image[r][c])) + rng.floatNorm(f32) * std_dev;
          output_image[r][c] = @intFromFloat(std.math.clamp(noised_value, 0, 255));
        }
      }
      return output_image;
    }

    // A helper function for adding salt-and-pepper noise to an image.
    // Takes the image by value and returns a new image with salt-and-pepper noise added.
    fn addNoiseSaltAndPepper(rng: std.Random, image: [ROWS][COLS]u8, probability: f32) [ROWS][COLS]u8 {
      @setEvalBranchQuota(1000_000);
      var output_image: [ROWS][COLS]u8 = undefined;

      for (0..ROWS) |r| {
        for (0..COLS) |c| {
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
      @setEvalBranchQuota(1000_000);
      const kernel_rows = kernel.len;
      const kernel_cols = kernel[0].len;
      const row_offset = kernel_rows / 2;
      const col_offset = kernel_cols / 2;

      var output_image: [ROWS][COLS]u8 = undefined;

      for (0..ROWS) |r| {
        for (0..COLS) |c| {
          var sum: f32 = 0.0;
          inline for (0..kernel_rows) |kr| {
            inline for (0..kernel_cols) |kc| {
              if (r + kr < row_offset or c + kc < col_offset or r + kr >= ROWS + row_offset or c + kc >= COLS + col_offset) {
                switch (edge_behaviour) {
                  .repeat => {
                    sum += @as(f32, @floatFromInt(image[if (r + kr < row_offset) 0 else ROWS - 1][if (c + kc < col_offset) 0 else COLS - 1])) * kernel[kr][kc];
                  },
                  .zero => {
                    // Skip
                  },
                  .max => {
                    sum += 255 * kernel[kr][kc];
                  },
                }
              } else {
                sum += @as(f32, @floatFromInt(image[r + kr - row_offset][c + kc - col_offset])) * kernel[kr][kc];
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
      @setEvalBranchQuota(1000_000);
      switch (rng.enumValue(EdgeBehaviour)) {
        inline .repeat, .zero, .max => |eb| self.setImage(applyConvolution(image, kernel, eb)),
      }
    }

    // Helper function for row-wise 1D convolution (for separable kernels)
    // Takes the image by value and returns a new image.
    fn applyRowConvolution(image: [ROWS][COLS]u8, kernel_r: anytype, comptime edge_behaviour: EdgeBehaviour) [ROWS][COLS]u8 {
      @setEvalBranchQuota(1000_000);
      const kernel_len = kernel_r.len;
      const col_offset = kernel_len / 2;

      var output_image: [ROWS][COLS]u8 = undefined;

      for (0..ROWS) |r| {
        for (0..COLS) |c| {
          var sum: f32 = 0.0;
          inline for (0..kernel_len) |kc| {
            if (c + kc < col_offset or c + kc >= COLS + col_offset) {
              switch (edge_behaviour) {
                .repeat => {
                  sum += @as(f32, @floatFromInt(image[r][if (c + kc < col_offset) 0 else COLS - 1])) * kernel_r[kc];
                },
                .zero => {
                  // Skip
                },
                .max => {
                  sum += 255.0 * kernel_r[kc];
                },
              }
            } else {
              sum += @as(f32, @floatFromInt(image[r][c + kc - col_offset])) * kernel_r[kc];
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
      @setEvalBranchQuota(1000_000);
      const kernel_len = kernel_c.len;
      const row_offset = kernel_len / 2;

      var output_image: [ROWS][COLS]u8 = undefined;

      for (0..ROWS) |r| {
        for (0..COLS) |c| {
          var sum: f32 = 0.0;
          inline for (0..kernel_len) |kr| {
            if (r + kr < row_offset or r + kr >= ROWS + row_offset) {
              switch (edge_behaviour) {
                .repeat => {
                  sum += @as(f32, @floatFromInt(image[if (r + kr < row_offset) 0 else ROWS - 1][c])) * kernel_c[kr];
                },
                .zero => {
                  // Skip
                },
                .max => {
                  sum += 255 * kernel_c[kr];
                },
              }
            } else {
              sum += @as(f32, @floatFromInt(image[r + kr - row_offset][c])) * kernel_c[kr];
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
      @setEvalBranchQuota(1000_000);
      switch (rng.enumValue(EdgeBehaviour)) {
        inline .repeat, .zero, .max => |eb1| {
          switch (rng.enumValue(EdgeBehaviour)) {
            inline .repeat, .zero, .max => |eb2| {
              if (rng.boolean()) {
                self.setImage(applyColumnConvolution(image, kernel_c, eb1));
                self.setImage(applyRowConvolution(self.images[self.image_count - 1], kernel_r, eb2));
              } else {
                self.setImage(applyRowConvolution(image, kernel_r, eb1));
                self.setImage(applyColumnConvolution(self.images[self.image_count - 1], kernel_c, eb2));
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
  @setEvalBranchQuota(1000_000);
  var image: [ROWS][COLS]u8 = undefined;
  for (0..ROWS) |r| {
    for (0..COLS) |c| {
      image[r][c] = value;
    }
  }
  return image;
}

// Helper function to create a gradient test image
fn create_gradient_image(comptime ROWS: u32, comptime COLS: u32) [ROWS][COLS]u8 {
  @setEvalBranchQuota(1000_000);
  var image: [ROWS][COLS]u8 = undefined;
  for (0..ROWS) |r| {
    for (0..COLS) |c| {
      image[r][c] = @intFromFloat((@as(f32, @floatFromInt(r)) / @as(f32, ROWS - 1) * 255.0 + @as(f32, @floatFromInt(c)) / @as(f32, COLS - 1) * 255.0) / 2.0);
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

test "randomlyMutate runs without crashing and increments image_count" {
  const Mutator = GetImageMutator(10, 10);
  var mutator = Mutator{};
  const image = create_test_image(10, 10, 128);
  var prng = std.Random.DefaultPrng.init(0); // Seeded RNG for deterministic tests
  const rng = prng.random();

  mutator.randomlyMutate(image, rng);

  // Cannot predict the exact number of mutations applied, but image_count should increase
  try std.testing.expect(@as(u8, 0) < mutator.image_count);
  try std.testing.expect(mutator.image_count <= 16);

  // Check dimensions of stored images
  for (0..mutator.image_count) |i| {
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

  const translated_image = Mutator.applyTranslateX(image, 1, .positive); // Shift right by 1
  try std.testing.expectEqual(expected, translated_image);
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

  const translated_image = Mutator.applyTranslateX(image, 1, .negative); // Shift left by 1

  try std.testing.expectEqual(expected, translated_image);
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

  const translated_image = Mutator.applyTranslateY(image, 1, .positive); // Shift down by 1

  try std.testing.expectEqual(expected, translated_image);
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

  const translated_image = Mutator.applyTranslateY(image, 1, .negative); // Shift up by 1

  try std.testing.expectEqual(expected, translated_image);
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
  try std.testing.expectEqual(@as(u8, 23), Mutator.interpolateBilinear(image, 0.25, 0.75)); // Should round 23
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

  // original is .{
  //   .{ 0, 42, 85, 127 },
  //   .{ 42, 85, 127, 170 },
  //   .{ 85, 127, 170, 212 },
  //   .{ 127, 170, 212, 255 },
  // };
  // and odd positions are extracted, which is as expected
  const expected_approx: [4][4]u8 = .{
    .{0, 85, 0, 0},
    .{85, 170, 0, 0},
    .{0, 0, 0, 0},
    .{0, 0, 0, 0},
  }; // Expected for 0.5 scale, top-left crop

  const scaled_image = Mutator.applyScale(image, 0.5, 0.0, 0.0); // Scale down by 2, crop top-left

  try std.testing.expectEqual(expected_approx, scaled_image);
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

test "applyRotate rotates by 0 degrees" {
  const Mutator = GetImageMutator(3, 3);
  const image: [3][3]u8 = .{
    .{1, 2, 3},
    .{4, 5, 6},
    .{7, 8, 9},
  };

  const rotated_image = Mutator.applyRotate(image, 0.0, 1.0, 1.0); // Rotate by 0 around center

  // Should be close to the original image (allowing for f32 inaccuracies)
  try std.testing.expectEqual(image, rotated_image);
}

test "applyRotate rotates by 90 degrees around center" {
  const Mutator = GetImageMutator(3, 3);
  const image: [3][3]u8 = .{
    .{1,  2,  3},
    .{4,  5,  6},
    .{7,  8,  9},
  };
  const expected_approx: [3][3]u8 = .{
    .{7,  4,  1},
    .{8,  5,  2},
    .{9,  6,  3},
  }; // 90 degrees clockwise rotation

  const rotated_image = Mutator.applyRotate(image, std.math.pi / 2.0, 0.5, 0.5); // Rotate 90 deg clockwise around (1,1)

  try std.testing.expectEqual(expected_approx, rotated_image);
}

test "applyBarrelPincushionDistort with strength 0" {
  const Mutator = GetImageMutator(10, 10);
  const image = create_test_image(10, 10, 128);

  const distorted_image = Mutator.applyBarrelPincushionDistort(image, 0.0);

  // Should return the original image
  try std.testing.expectEqual(image, distorted_image);
}

test "applyBarrelPincushionDistort with positive strength (barrel)" {
  const Mutator = GetImageMutator(10, 10);
  const image = create_gradient_image(10, 10); // Use gradient
  const distorted_image = Mutator.applyBarrelPincushionDistort(image, 0.5);

  // Central pixels might be lighter (pixels pulled from further out)
  // Corner pixels might be darker (pulled from closer in or black fill)
  try std.testing.expectEqual(distorted_image[5][5], image[5][5]); // Center Must remain same
  try std.testing.expectEqual(distorted_image[0][0], 0);
  try std.testing.expectEqual(distorted_image[9][9], 0);
}

test "applyBarrelPincushionDistort with negative strength (pincushion)" {
  const Mutator = GetImageMutator(10, 10);
  const image = create_gradient_image(10, 10); // Use gradient

  const distorted_image = Mutator.applyBarrelPincushionDistort(image, -0.5);
  try std.testing.expectEqual(distorted_image[5][5], image[5][5]); // Center Must remain same
}

test "adjustBrightness increases brightness" {
  const Mutator = GetImageMutator(2, 2);
  const image: [2][2]u8 = .{
    .{10, 100},
    .{200, 240},
  };
  const expected: [2][2]u8 = .{
    .{30, 120},
    .{220, 255}, // Clamped
  };
  try std.testing.expectEqual(expected, Mutator.adjustBrightness(image, 20, .positive));
}

test "adjustBrightness decreases brightness" {
  const Mutator = GetImageMutator(2, 2);
  const image: [2][2]u8 = .{
    .{10, 100},
    .{200, 240},
  };
  const expected: [2][2]u8 = .{
    .{0, 80}, // Clamped
    .{180, 220},
  };
  try std.testing.expectEqual(expected, Mutator.adjustBrightness(image, 20, .negative));
}

test "adjustContrast increases contrast" {
  const Mutator = GetImageMutator(2, 2);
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
  try std.testing.expectEqual(expected, Mutator.adjustContrast(image, pivot, factor));
}

test "adjustContrast decreases contrast" {
  const Mutator = GetImageMutator(2, 2);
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
  try std.testing.expectEqual(expected, Mutator.adjustContrast(image, pivot, factor));
}

test "adjustGamma with gamma 1.0" {
  const Mutator = GetImageMutator(2, 2);
  const image: [2][2]u8 = .{
    .{10, 100},
    .{200, 240},
  };
  const original_image = image; // Copy for comparison

  // Gamma 1.0 should not change the image
  try std.testing.expectEqual(original_image, Mutator.adjustGamma(image, 1.0));
}

test "adjustGamma with gamma < 1.0 (lighten)" {
  const Mutator = GetImageMutator(2, 2);
  const image: [2][2]u8 = .{
    .{10, 100},
    .{200, 240},
  };

  const new_image = Mutator.adjustGamma(image, 0.5); // Lighten

  // Values should increase (get lighter), except possibly 0 and 255 which stay the same.
  try std.testing.expect(new_image[0][0] >= 10); // 10 should likely increase
  try std.testing.expect(new_image[0][1] > 100);
  try std.testing.expect(new_image[1][0] > 200);
  try std.testing.expect(new_image[1][1] > 240);
  try std.testing.expect(new_image[1][1] <= 255); // Check clamping
}

test "adjustGamma with gamma > 1.0 (darken)" {
  const Mutator = GetImageMutator(2, 2);
  const image: [2][2]u8 = .{
    .{10, 100},
    .{200, 240},
  };

  const new_image = Mutator.adjustGamma(image, 2.0); // Darken

  // Values should decrease (get darker), except possibly 0 and 255.
  try std.testing.expect(new_image[0][0] <= 10); // 10 should likely decrease
  try std.testing.expect(new_image[0][0] >= 0); // Check clamping
  try std.testing.expect(new_image[0][1] < 100);
  try std.testing.expect(new_image[1][0] < 200);
  try std.testing.expect(new_image[1][1] < 240);
}

test "addNoiseGaussian with std_dev 0" {
  const Mutator = GetImageMutator(5, 5);
  const image = create_test_image(5, 5, 100);
  var prng = std.Random.DefaultPrng.init(0);
  const rng = prng.random();

  const noised_image = Mutator.addNoiseGaussian(rng, image, 0.0);

  // Should return the original image
  try std.testing.expectEqual(image, noised_image);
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
  try std.testing.expectEqual(image, noised_image);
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
  try std.testing.expectEqual(image, convolved_image);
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

  const expected_approx: [3][3]u8 = .{
    .{13, 23, 17},
    .{30, 50, 36},
    .{26, 43, 31},
  }; // Manual calculation with zero padding

  try std.testing.expectEqual(expected_approx, convolved_image);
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

  // Expected values based on the specific repeat logic in the code
  const expected_approx: [3][3]u8 = .{
    .{36, 33, 47},
    .{53, 50, 66},
    .{70, 73, 81},
  };

  try std.testing.expectEqual(expected_approx, convolved_image);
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

  const expected_approx: [3][3]u8 = .{
    .{155, 108, 159},
    .{115, 50, 121},
    .{168, 128, 172},
  };

  try std.testing.expectEqual(expected_approx, convolved_image);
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
  try std.testing.expectEqual(image, convolved_image);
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

  const expected_approx: [3][3]u8 = .{
    .{13, 20, 26},
    .{43, 50, 56},
    .{73, 80, 86},
  };

  try std.testing.expectEqual(expected_approx, convolved_image);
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
  try std.testing.expectEqual(image, convolved_image);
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

  const expected_approx: [3][3]u8 = .{
    .{20, 30, 40},
    .{40, 50, 60},
    .{60, 70, 80},
  };

  try std.testing.expectEqual(expected_approx, convolved_image);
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

test "Image Mutation" {
  const read_minst = @import("read_minst.zig");
  const printImage = read_minst.printImage;
  const MNIST = read_minst.GetMinstIterator(28, 28);
  const MNISTMutator = GetImageMutator(28, 28);

  const allocator = std.testing.allocator;
  var prng = std.Random.DefaultPrng.init(0);
  const rng = prng.random();
  var mnist_test = try MNIST.init("./datasets/t10k-images.idx3-ubyte", "./datasets/t10k-labels.idx1-ubyte", allocator);
  defer mnist_test.free(allocator);
  const image = mnist_test.next().?.image.*;

  std.debug.print("Original Image\n", .{});
  printImage(image);

  std.debug.print("TranslateX +7\n", .{});
  _ = (MNISTMutator.applyTranslateX(image, 7, .positive));

  std.debug.print("TranslateX -7\n", .{});
  _ = (MNISTMutator.applyTranslateX(image, 7, .negative));

  std.debug.print("TranslateY +7\n", .{});
  _ = (MNISTMutator.applyTranslateY(image, 7, .positive));

  std.debug.print("TranslateY -7\n", .{});
  _ = (MNISTMutator.applyTranslateY(image, 7, .negative));

  std.debug.print("Scale 2 (center)\n", .{});
  _ = (MNISTMutator.applyScale(image, 2, 0.5, 0.5));

  std.debug.print("Scale 0.5 (top-left)\n", .{});
  _ = (MNISTMutator.applyScale(image, 0.5, 0, 0));

  std.debug.print("Scale 0.5 (bottom-right)\n", .{});
  _ = (MNISTMutator.applyScale(image, 0.5, 1, 1));

  std.debug.print("Scale 0.5 (center)\n", .{});
  _ = (MNISTMutator.applyScale(image, 0.5, 0.5, 0.5));

  // Note: This looks squisshed because of the printing function, rotation seems to be working correctly
  std.debug.print("Rotate +pi/2 (center)\n", .{});
  _ = (MNISTMutator.applyRotate(image, std.math.pi/2.0, 0.5, 0.5));

  std.debug.print("Rotate -pi/2 (center)\n", .{});
  _ = (MNISTMutator.applyRotate(image, -std.math.pi/2.0, 0.5, 0.5));

  std.debug.print("Sharpen v1\n", .{});
  _ = (MNISTMutator.applyConvolution(image, [3][3]f32{
    .{ 0, -1,  0},
    .{-1,  5, -1},
    .{ 0, -1,  0},
  }, .repeat));

  std.debug.print("Sharpen v2\n", .{});
  _ = (MNISTMutator.applyConvolution(image, [3][3]f32{
    .{-1, -1, -1},
    .{-1,  9, -1},
    .{-1, -1, -1},
  }, .repeat));

  std.debug.print("Distort (barrel)\n", .{});
  printImage(MNISTMutator.applyBarrelPincushionDistort(image, 1));

  std.debug.print("Distort (pincushion)\n", .{});
  printImage(MNISTMutator.applyBarrelPincushionDistort(image, -0.5));

  std.debug.print("Filter (brightness +20)\n", .{});
  _ = (MNISTMutator.adjustBrightness(image, 20, .positive));

  std.debug.print("Filter (contrast 0.5)\n", .{});
  _ = (MNISTMutator.adjustContrast(image, 128, 0.5));

  std.debug.print("Filter (contrast 2)\n", .{});
  _ = (MNISTMutator.adjustContrast(image, 128, 2));

  std.debug.print("Filter (gamma 2.0)\n", .{});
  _ = (MNISTMutator.adjustGamma(image, 2.0));

  std.debug.print("Noise (gaussian 64)\n", .{});
  _ = (MNISTMutator.addNoiseGaussian(rng, image, 64));

  std.debug.print("Noise (salt-and-pepper 0.25)\n", .{});
  _ = (MNISTMutator.addNoiseSaltAndPepper(rng, image, 0.25));

  std.debug.print("Blur (gaussian)\n", .{});
  _ = (MNISTMutator.applyRowConvolution(
    MNISTMutator.applyColumnConvolution(image, [3]f32{1.0/4.0, 2.0/4.0, 1.0/4.0}, .repeat),
    [3]f32{1.0/4.0, 2.0/4.0, 1.0/4.0},
    .repeat,
  ));

  std.debug.print("Blur (box)\n", .{});
  _ = (MNISTMutator.applyRowConvolution(
    MNISTMutator.applyColumnConvolution(image, [3]f32{1.0/3.0, 1.0/3.0, 1.0/3.0}, .repeat),
    [3]f32{1.0/3.0, 1.0/3.0, 1.0/3.0},
    .repeat,
  ));

  std.debug.print("Blur (motion-x)\n", .{});
  _ = (MNISTMutator.applyRowConvolution(image, [4]f32{1.0/4.0, 1.0/4.0, 1.0/4.0, 1.0/4.0}, .repeat));

  std.debug.print("Blur (motion-y)\n", .{});
  _ = (MNISTMutator.applyColumnConvolution(image, [4]f32{1.0/4.0, 1.0/4.0, 1.0/4.0, 1.0/4.0}, .repeat));

  std.debug.print("Blur (lens)\n", .{});
  _ = (MNISTMutator.applyConvolution(image, [4][4]f32{
    .{0,        1.0/12.0, 1.0/12.0,        0},
    .{1.0/12.0, 1.0/12.0, 1.0/12.0, 1.0/12.0},
    .{1.0/12.0, 1.0/12.0, 1.0/12.0, 1.0/12.0},
    .{0,        1.0/12.0, 1.0/12.0,        0}
  }, .repeat));
}

