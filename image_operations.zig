const std = @import("std");

pub fn GetImageMutator(comptime ROWS: u32, comptime COLS: u32) type {
    if (ROWS < 2 or COLS < 2) @compileError("image mutator requires dimensions >= 2");
    return struct {
        pub const max_images = 18;
        images: [max_images][ROWS][COLS]u8 = undefined,
        image_count: u8 = 0,

        pub const MutationType = enum(u8) {
            translate,
            rotate,
            scale,
            anisotropic_scale,
            shear,
            affine_combo,
            perspective,
            radial_distort,
            wave_distort,
            elastic_distort,
            blur,
            motion_blur,
            sharpen,
            dilate,
            erode,
            intensity,
            noise,
            cutout,
        };

        const mutation_count = @typeInfo(MutationType).@"enum".fields.len;

        pub fn randomlyMutate(self: *@This(), image: [ROWS][COLS]u8, rng: std.Random, comptime all_mutations: bool) void {
            self.image_count = 0;
            var kinds: [mutation_count]MutationType = undefined;
            inline for (0..mutation_count) |i| kinds[i] = @enumFromInt(i);
            rng.shuffle(MutationType, &kinds);

            const count: usize = if (all_mutations)
                mutation_count
            else
                rng.intRangeAtMost(usize, 3, 6);
            for (kinds[0..count]) |kind| self.applyMutation(image, kind, rng);
        }

        fn setImage(self: *@This(), image: [ROWS][COLS]u8) void {
            if (self.image_count == max_images) return;
            self.images[self.image_count] = image;
            self.image_count += 1;
        }

        fn signed(rng: std.Random, magnitude: f32) f32 {
            return (rng.float(f32) * 2.0 - 1.0) * magnitude;
        }

        fn applyMutation(self: *@This(), image: [ROWS][COLS]u8, kind: MutationType, rng: std.Random) void {
            switch (kind) {
                .translate => self.setImage(warpAffine(image, .{
                    .tx = signed(rng, @as(f32, @floatFromInt(COLS)) * 0.16),
                    .ty = signed(rng, @as(f32, @floatFromInt(ROWS)) * 0.16),
                })),
                .rotate => self.setImage(warpAffine(image, .{
                    .angle = signed(rng, 0.32),
                    .pivot_x = 0.42 + rng.float(f32) * 0.16,
                    .pivot_y = 0.42 + rng.float(f32) * 0.16,
                })),
                .scale => {
                    const s = 0.78 + rng.float(f32) * 0.48;
                    self.setImage(warpAffine(image, .{ .sx = s, .sy = s }));
                },
                .anisotropic_scale => self.setImage(warpAffine(image, .{
                    .sx = 0.78 + rng.float(f32) * 0.48,
                    .sy = 0.78 + rng.float(f32) * 0.48,
                })),
                .shear => self.setImage(warpAffine(image, .{
                    .shear_x = signed(rng, 0.25),
                    .shear_y = signed(rng, 0.16),
                })),
                .affine_combo => self.setImage(warpAffine(image, .{
                    .tx = signed(rng, @as(f32, @floatFromInt(COLS)) * 0.10),
                    .ty = signed(rng, @as(f32, @floatFromInt(ROWS)) * 0.10),
                    .angle = signed(rng, 0.22),
                    .sx = 0.86 + rng.float(f32) * 0.30,
                    .sy = 0.86 + rng.float(f32) * 0.30,
                    .shear_x = signed(rng, 0.12),
                    .shear_y = signed(rng, 0.08),
                    .pivot_x = 0.44 + rng.float(f32) * 0.12,
                    .pivot_y = 0.44 + rng.float(f32) * 0.12,
                })),
                .perspective => self.setImage(warpPerspective(image, signed(rng, 0.16), signed(rng, 0.16), signed(rng, 0.10))),
                .radial_distort => self.setImage(warpRadial(image, signed(rng, 0.42))),
                .wave_distort => self.setImage(warpWave(image, rng)),
                .elastic_distort => self.setImage(warpElastic(image, rng)),
                .blur => self.setImage(gaussianBlur(image, if (rng.boolean()) 1 else 2)),
                .motion_blur => self.setImage(motionBlur(image, rng)),
                .sharpen => self.setImage(sharpen(image, 0.55 + rng.float(f32) * 0.75)),
                .dilate => self.setImage(morphology(image, true)),
                .erode => self.setImage(morphology(image, false)),
                .intensity => self.setImage(adjustIntensity(image, rng)),
                .noise => self.setImage(addNoise(image, rng)),
                .cutout => self.setImage(cutout(image, rng)),
            }
        }

        const Affine = struct {
            tx: f32 = 0,
            ty: f32 = 0,
            angle: f32 = 0,
            sx: f32 = 1,
            sy: f32 = 1,
            shear_x: f32 = 0,
            shear_y: f32 = 0,
            pivot_x: f32 = 0.5,
            pivot_y: f32 = 0.5,
        };

        fn warpAffine(image: [ROWS][COLS]u8, p: Affine) [ROWS][COLS]u8 {
            var out = zeroImage();
            const px = p.pivot_x * @as(f32, @floatFromInt(COLS - 1));
            const py = p.pivot_y * @as(f32, @floatFromInt(ROWS - 1));
            const c = @cos(p.angle);
            const s = @sin(p.angle);

            // Forward matrix: rotation * shear * scale. Invert once, then sample source.
            const a00 = c * p.sx - s * p.shear_y * p.sx;
            const a01 = c * p.shear_x * p.sy - s * p.sy;
            const a10 = s * p.sx + c * p.shear_y * p.sx;
            const a11 = s * p.shear_x * p.sy + c * p.sy;
            const det = a00 * a11 - a01 * a10;
            if (@abs(det) < 1e-6) return image;
            const inv_det = 1.0 / det;
            const inv00 = a11 * inv_det;
            const inv01 = -a01 * inv_det;
            const inv10 = -a10 * inv_det;
            const inv11 = a00 * inv_det;

            for (0..ROWS) |y| {
                const oy = @as(f32, @floatFromInt(y)) - py - p.ty;
                for (0..COLS) |x| {
                    const ox = @as(f32, @floatFromInt(x)) - px - p.tx;
                    const sx = inv00 * ox + inv01 * oy + px;
                    const sy = inv10 * ox + inv11 * oy + py;
                    out[y][x] = sampleBilinear(image, sy, sx);
                }
            }
            return out;
        }

        fn warpPerspective(image: [ROWS][COLS]u8, px: f32, py: f32, skew: f32) [ROWS][COLS]u8 {
            var out = zeroImage();
            const cx = @as(f32, @floatFromInt(COLS - 1)) * 0.5;
            const cy = @as(f32, @floatFromInt(ROWS - 1)) * 0.5;
            const inv_cx = if (cx == 0) 0 else 1.0 / cx;
            const inv_cy = if (cy == 0) 0 else 1.0 / cy;
            for (0..ROWS) |y| {
                const yy = @as(f32, @floatFromInt(y)) - cy;
                for (0..COLS) |x| {
                    const xx = @as(f32, @floatFromInt(x)) - cx;
                    const nx = xx * inv_cx;
                    const ny = yy * inv_cy;
                    var denom = 1.0 + px * nx + py * ny;
                    if (@abs(denom) < 0.35) denom = if (denom < 0) -0.35 else 0.35;
                    const sx = (xx + skew * yy) / denom + cx;
                    const sy = yy / denom + cy;
                    out[y][x] = sampleBilinear(image, sy, sx);
                }
            }
            return out;
        }

        fn warpRadial(image: [ROWS][COLS]u8, strength: f32) [ROWS][COLS]u8 {
            var out = zeroImage();
            const cx = @as(f32, @floatFromInt(COLS - 1)) * 0.5;
            const cy = @as(f32, @floatFromInt(ROWS - 1)) * 0.5;
            const radius = @max(cx, cy);
            for (0..ROWS) |y| {
                const dy = (@as(f32, @floatFromInt(y)) - cy) / radius;
                for (0..COLS) |x| {
                    const dx = (@as(f32, @floatFromInt(x)) - cx) / radius;
                    const r2 = dx * dx + dy * dy;
                    const factor = 1.0 + strength * r2;
                    out[y][x] = sampleBilinear(image, cy + dy * factor * radius, cx + dx * factor * radius);
                }
            }
            return out;
        }

        fn warpWave(image: [ROWS][COLS]u8, rng: std.Random) [ROWS][COLS]u8 {
            var out = zeroImage();
            const amp_x = 0.4 + rng.float(f32) * 1.6;
            const amp_y = 0.4 + rng.float(f32) * 1.3;
            const freq_x = 0.14 + rng.float(f32) * 0.20;
            const freq_y = 0.14 + rng.float(f32) * 0.20;
            const phase_x = rng.float(f32) * 6.2831855;
            const phase_y = rng.float(f32) * 6.2831855;
            for (0..ROWS) |y| {
                const yf = @as(f32, @floatFromInt(y));
                for (0..COLS) |x| {
                    const xf = @as(f32, @floatFromInt(x));
                    const sx = xf + amp_x * @sin(freq_y * yf + phase_x);
                    const sy = yf + amp_y * @sin(freq_x * xf + phase_y);
                    out[y][x] = sampleBilinear(image, sy, sx);
                }
            }
            return out;
        }

        fn warpElastic(image: [ROWS][COLS]u8, rng: std.Random) [ROWS][COLS]u8 {
            const grid_size = 4;
            var dx: [grid_size][grid_size]f32 = undefined;
            var dy: [grid_size][grid_size]f32 = undefined;
            const amplitude = 0.65 + rng.float(f32) * 1.35;
            for (0..grid_size) |gy| {
                for (0..grid_size) |gx| {
                    dx[gy][gx] = signed(rng, amplitude);
                    dy[gy][gx] = signed(rng, amplitude);
                }
            }

            var out = zeroImage();
            const grid_max: f32 = @floatFromInt(grid_size - 1);
            const inv_w: f32 = 1.0 / @as(f32, @floatFromInt(COLS - 1));
            const inv_h: f32 = 1.0 / @as(f32, @floatFromInt(ROWS - 1));
            for (0..ROWS) |y| {
                const gy = @as(f32, @floatFromInt(y)) * inv_h * grid_max;
                const gy0: usize = @min(@as(usize, @intFromFloat(@floor(gy))), grid_size - 2);
                const gy1 = gy0 + 1;
                const fy = gy - @as(f32, @floatFromInt(gy0));
                for (0..COLS) |x| {
                    const gx = @as(f32, @floatFromInt(x)) * inv_w * grid_max;
                    const gx0: usize = @min(@as(usize, @intFromFloat(@floor(gx))), grid_size - 2);
                    const gx1 = gx0 + 1;
                    const fx = gx - @as(f32, @floatFromInt(gx0));

                    const x0 = dx[gy0][gx0] + (dx[gy0][gx1] - dx[gy0][gx0]) * fx;
                    const x1 = dx[gy1][gx0] + (dx[gy1][gx1] - dx[gy1][gx0]) * fx;
                    const y0 = dy[gy0][gx0] + (dy[gy0][gx1] - dy[gy0][gx0]) * fx;
                    const y1 = dy[gy1][gx0] + (dy[gy1][gx1] - dy[gy1][gx0]) * fx;
                    const sx = @as(f32, @floatFromInt(x)) + x0 + (x1 - x0) * fy;
                    const sy = @as(f32, @floatFromInt(y)) + y0 + (y1 - y0) * fy;
                    out[y][x] = sampleBilinear(image, sy, sx);
                }
            }
            return out;
        }

        fn gaussianBlur(image: [ROWS][COLS]u8, passes: u2) [ROWS][COLS]u8 {
            var current = image;
            var pass: u2 = 0;
            while (pass < passes) : (pass += 1) {
                var temp = zeroImage();
                var out = zeroImage();
                for (0..ROWS) |y| {
                    for (0..COLS) |x| {
                        const left = if (x == 0) imageAt(current, y, x) else imageAt(current, y, x - 1);
                        const center = imageAt(current, y, x);
                        const right = if (x + 1 == COLS) center else imageAt(current, y, x + 1);
                        temp[y][x] = @intCast((left + 2 * center + right + 2) / 4);
                    }
                }
                for (0..ROWS) |y| {
                    for (0..COLS) |x| {
                        const top = if (y == 0) imageAt(temp, y, x) else imageAt(temp, y - 1, x);
                        const center = imageAt(temp, y, x);
                        const bottom = if (y + 1 == ROWS) center else imageAt(temp, y + 1, x);
                        out[y][x] = @intCast((top + 2 * center + bottom + 2) / 4);
                    }
                }
                current = out;
            }
            return current;
        }

        fn motionBlur(image: [ROWS][COLS]u8, rng: std.Random) [ROWS][COLS]u8 {
            var out = zeroImage();
            const dir = rng.intRangeLessThan(u8, 0, 4);
            const radius: isize = if (rng.boolean()) 1 else 2;
            for (0..ROWS) |y| {
                for (0..COLS) |x| {
                    var sum: u32 = 0;
                    var count: u32 = 0;
                    var d: isize = -radius;
                    while (d <= radius) : (d += 1) {
                        const dx: isize = switch (dir) {
                            0 => d,
                            1 => 0,
                            2 => d,
                            else => d,
                        };
                        const dy: isize = switch (dir) {
                            0 => 0,
                            1 => d,
                            2 => d,
                            else => -d,
                        };
                        const xx = @as(isize, @intCast(x)) + dx;
                        const yy = @as(isize, @intCast(y)) + dy;
                        if (xx >= 0 and yy >= 0 and xx < COLS and yy < ROWS) {
                            sum += image[@intCast(yy)][@intCast(xx)];
                            count += 1;
                        }
                    }
                    out[y][x] = @intCast((sum + count / 2) / count);
                }
            }
            return out;
        }

        fn sharpen(image: [ROWS][COLS]u8, amount: f32) [ROWS][COLS]u8 {
            const blurred = gaussianBlur(image, 1);
            var out = image;
            for (0..ROWS) |y| for (0..COLS) |x| {
                const value = @as(f32, @floatFromInt(image[y][x]));
                const blur = @as(f32, @floatFromInt(blurred[y][x]));
                out[y][x] = toU8(value + amount * (value - blur));
            };
            return out;
        }

        fn morphology(image: [ROWS][COLS]u8, comptime dilate: bool) [ROWS][COLS]u8 {
            var out = zeroImage();
            for (0..ROWS) |y| {
                for (0..COLS) |x| {
                    var best: u8 = if (dilate) 0 else 255;
                    inline for (0..3) |ky| inline for (0..3) |kx| {
                        const yy = @as(isize, @intCast(y)) + @as(isize, @intCast(ky)) - 1;
                        const xx = @as(isize, @intCast(x)) + @as(isize, @intCast(kx)) - 1;
                        if (yy >= 0 and xx >= 0 and yy < ROWS and xx < COLS) {
                            const value = image[@intCast(yy)][@intCast(xx)];
                            best = if (dilate) @max(best, value) else @min(best, value);
                        } else if (!dilate) {
                            best = 0;
                        }
                    };
                    out[y][x] = best;
                }
            }
            return out;
        }

        fn adjustIntensity(image: [ROWS][COLS]u8, rng: std.Random) [ROWS][COLS]u8 {
            var out = image;
            const contrast = 0.72 + rng.float(f32) * 0.65;
            const gamma = 0.72 + rng.float(f32) * 0.65;
            const brightness = signed(rng, 24.0);
            const inv_gamma = 1.0 / gamma;
            for (0..ROWS) |y| for (0..COLS) |x| {
                var value = (@as(f32, @floatFromInt(image[y][x])) - 127.5) * contrast + 127.5 + brightness;
                value = @min(255.0, @max(0.0, value)) / 255.0;
                out[y][x] = toU8(255.0 * std.math.pow(f32, value, inv_gamma));
            };
            return out;
        }

        fn addNoise(image: [ROWS][COLS]u8, rng: std.Random) [ROWS][COLS]u8 {
            var out = image;
            const sigma = 5.0 + rng.float(f32) * 22.0;
            for (0..ROWS) |y| for (0..COLS) |x| {
                // Four uniforms approximate a centered normal cheaply enough for augmentation.
                const n = (rng.float(f32) + rng.float(f32) + rng.float(f32) + rng.float(f32) - 2.0) * sigma;
                out[y][x] = toU8(@as(f32, @floatFromInt(image[y][x])) + n);
            };
            return out;
        }

        fn cutout(image: [ROWS][COLS]u8, rng: std.Random) [ROWS][COLS]u8 {
            var out = image;
            const max_w = @max(@as(u32, 2), COLS / 5);
            const max_h = @max(@as(u32, 2), ROWS / 5);
            const w = rng.intRangeAtMost(u32, 2, max_w);
            const h = rng.intRangeAtMost(u32, 2, max_h);
            const x0 = rng.intRangeAtMost(u32, 0, COLS - w);
            const y0 = rng.intRangeAtMost(u32, 0, ROWS - h);
            for (y0..y0 + h) |y| @memset(out[y][x0 .. x0 + w], 0);
            return out;
        }

        fn sampleBilinear(image: [ROWS][COLS]u8, y: f32, x: f32) u8 {
            if (!(x >= 0 and y >= 0) or x > @as(f32, @floatFromInt(COLS - 1)) or y > @as(f32, @floatFromInt(ROWS - 1))) return 0;
            const x0: usize = @intFromFloat(@floor(x));
            const y0: usize = @intFromFloat(@floor(y));
            const x1 = @min(x0 + 1, COLS - 1);
            const y1 = @min(y0 + 1, ROWS - 1);
            const fx = x - @as(f32, @floatFromInt(x0));
            const fy = y - @as(f32, @floatFromInt(y0));
            const a = @as(f32, @floatFromInt(image[y0][x0]));
            const b = @as(f32, @floatFromInt(image[y0][x1]));
            const c = @as(f32, @floatFromInt(image[y1][x0]));
            const d = @as(f32, @floatFromInt(image[y1][x1]));
            return toU8((a + (b - a) * fx) + ((c + (d - c) * fx) - (a + (b - a) * fx)) * fy);
        }

        fn imageAt(image: [ROWS][COLS]u8, y: usize, x: usize) u32 {
            return image[y][x];
        }

        fn toU8(value: f32) u8 {
            return @intFromFloat(@round(@min(255.0, @max(0.0, value))));
        }

        fn zeroImage() [ROWS][COLS]u8 {
            return [_][COLS]u8{[_]u8{0} ** COLS} ** ROWS;
        }
    };
}

test "mutator emits bounded diverse transforms" {
    const Mutator = GetImageMutator(28, 28);
    var mutator: Mutator = .{};
    var image = [_][28]u8{[_]u8{0} ** 28} ** 28;
    for (8..20) |y| {
        for (10..18) |x| image[y][x] = 220;
    }
    var prng = std.Random.DefaultPrng.init(1234);
    mutator.randomlyMutate(image, prng.random(), false);
    try std.testing.expect(mutator.image_count >= 3 and mutator.image_count <= 6);
    var changed = false;
    for (0..mutator.image_count) |i| if (!std.mem.eql(u8, std.mem.asBytes(&image), std.mem.asBytes(&mutator.images[i]))) {
        changed = true;
        break;
    };
    try std.testing.expect(changed);
}

test "mutator all mode emits every transform" {
    const Mutator = GetImageMutator(28, 28);
    var mutator: Mutator = .{};
    var image = [_][28]u8{[_]u8{0} ** 28} ** 28;
    for (7..21) |y| {
        for (9..19) |x| image[y][x] = 200;
    }
    var prng = std.Random.DefaultPrng.init(5678);
    mutator.randomlyMutate(image, prng.random(), true);
    try std.testing.expectEqual(@as(usize, Mutator.mutation_count), mutator.image_count);
}
