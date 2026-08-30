const std = @import("std");

pub const Iterator = struct {
    allocation: []u8,
    images: []u8,
    labels: []u8,
    count: u32,
    index: u32 = 0,

    pub const Next = struct {
        image: *const [28][28]u8,
        label: u8,
    };

    pub fn init(
        io: std.Io,
        images_path: []const u8,
        labels_path: []const u8,
        allocator: std.mem.Allocator,
    ) !Iterator {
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
        if (rows != 28 or cols != 28) return error.IncompatibleImagesFile;
        if (image_count != label_count) return error.IncompatibleFiles;

        const image_bytes = @as(usize, image_count) * 28 * 28;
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

    pub fn deinit(self: *const Iterator, allocator: std.mem.Allocator) void {
        allocator.free(self.allocation);
    }

    pub fn next(self: *Iterator) ?Next {
        if (self.index >= self.count) return null;
        const index = self.index;
        self.index += 1;
        const start: usize = @as(usize, index) * 28 * 28;
        return .{
            .image = @ptrCast(self.images[start..][0 .. 28 * 28].ptr),
            .label = self.labels[index],
        };
    }
};
