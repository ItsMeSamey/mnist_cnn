const std = @import("std");
const GetImageMutator = @import("image_operations.zig").GetImageMutator;

pub fn GetNextResult(comptime ROWS: u32, comptime COLS: u32) type {
    return struct {
        image: *[ROWS][COLS]u8,
        label: u8,
    };
}

pub fn GetMinstIterator(comptime ROWS: u32, comptime COLS: u32) type {
    const NextResult = GetNextResult(ROWS, COLS);

    const RandomIterator = struct {
        rng: std.Random,
        images: []u8,
        labels: []u8,
        count: u32,
        initial_count: u32,
        remaining: u32,

        pub const R = ROWS;
        pub const C = COLS;

        pub fn next(self: *@This()) ?NextResult {
            if (self.remaining == 0) return null;
            self.remaining -= 1;
            const index = self.rng.intRangeLessThan(u32, 0, self.count);
            const start: usize = @as(usize, index) * ROWS * COLS;
            return .{
                .image = @ptrCast(self.images[start..][0 .. ROWS * COLS].ptr),
                .label = self.labels[index],
            };
        }

        pub fn hasNext(self: *const @This()) bool {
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
        allocation: []u8,
        images: []u8,
        labels: []u8,
        count: u32,
        index: u32 = 0,

        pub const R = ROWS;
        pub const C = COLS;

        pub fn init(io: std.Io, images_path: []const u8, labels_path: []const u8, allocator: std.mem.Allocator) !@This() {
            const dir = std.Io.Dir.cwd();
            var images_file = try dir.openFile(io, images_path, .{});
            defer images_file.close(io);
            var labels_file = try dir.openFile(io, labels_path, .{});
            defer labels_file.close(io);

            var images_buffer: [4096]u8 = undefined;
            var labels_buffer: [4096]u8 = undefined;
            var images_reader = images_file.reader(io, &images_buffer);
            var labels_reader = labels_file.reader(io, &labels_buffer);

            var image_header: [16]u8 = undefined;
            var label_header: [8]u8 = undefined;
            try images_reader.interface.readSliceAll(&image_header);
            try labels_reader.interface.readSliceAll(&label_header);

            const image_magic = std.mem.readInt(u32, image_header[0..4], .big);
            const image_count = std.mem.readInt(u32, image_header[4..8], .big);
            const rows = std.mem.readInt(u32, image_header[8..12], .big);
            const cols = std.mem.readInt(u32, image_header[12..16], .big);
            const label_magic = std.mem.readInt(u32, label_header[0..4], .big);
            const label_count = std.mem.readInt(u32, label_header[4..8], .big);

            if (image_magic != 2051) return error.InvalidImagesFileMagic;
            if (label_magic != 2049) return error.InvalidLabelsFileMagic;
            if (rows != ROWS or cols != COLS) return error.IncompatibleImagesFile;
            if (image_count != label_count) return error.IncompatibleFiles;

            const image_bytes = @as(usize, image_count) * ROWS * COLS;
            const image_stat = try dir.statFile(io, images_path, .{});
            const label_stat = try dir.statFile(io, labels_path, .{});
            if (image_stat.size != 16 + image_bytes) return error.InvalidImagesFile;
            if (label_stat.size != 8 + label_count) return error.InvalidLabelsFile;

            const allocation = try allocator.alloc(u8, image_bytes + label_count);
            errdefer allocator.free(allocation);
            try images_reader.interface.readSliceAll(allocation[0..image_bytes]);
            try labels_reader.interface.readSliceAll(allocation[image_bytes..]);

            return .{
                .allocation = allocation,
                .images = allocation[0..image_bytes],
                .labels = allocation[image_bytes..],
                .count = image_count,
            };
        }

        pub fn free(self: *const @This(), allocator: std.mem.Allocator) void {
            allocator.free(self.allocation);
        }

        pub fn next(self: *@This()) ?NextResult {
            if (self.index >= self.count) return null;
            const index = self.index;
            self.index += 1;
            const start: usize = @as(usize, index) * ROWS * COLS;
            return .{
                .image = @ptrCast(self.images[start..][0 .. ROWS * COLS].ptr),
                .label = self.labels[index],
            };
        }

        pub fn hasNext(self: *const @This()) bool {
            return self.index < self.count;
        }

        pub fn reset(self: *@This()) void {
            self.index = 0;
        }

        pub fn randomIterator(self: *const @This(), rng: std.Random, count: u32) RandomIterator {
            return .{
                .rng = rng,
                .images = self.images,
                .labels = self.labels,
                .count = self.count,
                .initial_count = count,
                .remaining = count,
            };
        }
    };
}

pub const MutatorWrapperOptions = struct {
    mutation_chance: f32 = 0.5,
    keep_original: bool = true,
    always_all: bool = true,
};

pub fn GetMutatorWrapper(Iterator: type, options: MutatorWrapperOptions) type {
    if (options.mutation_chance == 0) return Iterator;
    return struct {
        iterator: Iterator,
        mutator: GetImageMutator(Iterator.R, Iterator.C) = .{},
        last_label: u8 = undefined,

        pub const R = Iterator.R;
        pub const C = Iterator.C;
        const NextResult = GetNextResult(R, C);

        pub fn getRng(self: *@This()) std.Random {
            return self.iterator.getRng();
        }

        pub fn next(self: *@This()) ?NextResult {
            if (self.mutator.image_count != 0) {
                self.mutator.image_count -= 1;
                return .{ .image = &self.mutator.images[self.mutator.image_count], .label = self.last_label };
            }

            const result = self.iterator.next() orelse return null;
            const mutate = options.mutation_chance >= 1 or
                (options.mutation_chance == 0.5 and self.getRng().boolean()) or
                (options.mutation_chance != 0.5 and self.getRng().float(f32) < options.mutation_chance);
            if (mutate) {
                self.last_label = result.label;
                self.mutator.randomlyMutate(result.image.*, self.getRng(), options.always_all);
                if (!options.keep_original and self.mutator.image_count != 0) {
                    self.mutator.image_count -= 1;
                    return .{ .image = &self.mutator.images[self.mutator.image_count], .label = self.last_label };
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
    return .{ .iterator = iterator };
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
                    const value = self.iterator.next() orelse {
                        self.iterator.reset();
                        continue;
                    };
                    if (self.labels_counts[value.label] != 0) {
                        self.labels_counts[value.label] -= 1;
                        if (allZero(&self.labels_counts)) self.done = true;
                        return value;
                    }
                }
            }

            const value = self.iterator.next() orelse {
                self.sub_done = true;
                var min_count: u32 = std.math.maxInt(u32);
                for (self.labels_counts) |count| min_count = @min(min_count, count);
                for (&self.labels_counts) |*count| count.* -= min_count;
                if (allZero(&self.labels_counts)) {
                    self.done = true;
                    return null;
                }
                return self.next();
            };
            self.labels_counts[value.label] += 1;
            return value;
        }

        fn allZero(counts: *const [10]u32) bool {
            for (counts) |count| if (count != 0) return false;
            return true;
        }

        pub fn hasNext(self: *const @This()) bool {
            return !self.done;
        }

        pub fn reset(self: *@This()) void {
            self.iterator.reset();
            self.labels_counts = [_]u32{0} ** 10;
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
