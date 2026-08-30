const std = @import("std");
const net = std.Io.net;
const runtime_mod = @import("fast_model.zig");
const FastRuntime = runtime_mod.FastRuntime;
const CLASS_COUNT = runtime_mod.CLASS_COUNT;
const UNKNOWN_CLASS = runtime_mod.UNKNOWN_CLASS;

const Request = struct {
    method: []const u8,
    path: []const u8,
    body: []const u8,
};

fn parseContentLength(headers: []const u8) !usize {
    var lines = std.mem.splitSequence(u8, headers, "\r\n");
    _ = lines.next();
    while (lines.next()) |line| {
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const name = std.mem.trim(u8, line[0..colon], " \t");
        if (!std.ascii.eqlIgnoreCase(name, "content-length")) continue;
        const value = std.mem.trim(u8, line[colon + 1 ..], " \t");
        return std.fmt.parseInt(usize, value, 10) catch error.InvalidRequest;
    }
    return 0;
}

fn parseRequest(input: []const u8) !Request {
    const line_end = std.mem.indexOf(u8, input, "\r\n") orelse return error.InvalidRequest;
    const header_end = std.mem.indexOf(u8, input, "\r\n\r\n") orelse return error.InvalidRequest;
    const first = input[0..line_end];
    const first_space = std.mem.indexOfScalar(u8, first, ' ') orelse return error.InvalidRequest;
    const rest = first[first_space + 1 ..];
    const second_space = std.mem.indexOfScalar(u8, rest, ' ') orelse return error.InvalidRequest;
    return .{
        .method = first[0..first_space],
        .path = rest[0..second_space],
        .body = input[header_end + 4 ..],
    };
}

fn readRequest(reader: *std.Io.Reader, buffer: []u8) !Request {
    var used: usize = 0;
    var expected: ?usize = null;
    while (true) {
        if (expected) |len| if (used >= len) return parseRequest(buffer[0..len]);
        if (used == buffer.len) return error.RequestTooLarge;
        var slices = [_][]u8{buffer[used..]};
        const n = reader.readVec(&slices) catch return error.InvalidRequest;
        if (n == 0) return error.UnexpectedEof;
        used += n;
        if (expected == null) {
            if (std.mem.indexOf(u8, buffer[0..used], "\r\n\r\n")) |header_end| {
                const body_len = try parseContentLength(buffer[0..header_end]);
                const total = header_end + 4 + body_len;
                if (total > buffer.len) return error.RequestTooLarge;
                expected = total;
            }
        }
    }
}

fn sendStatus(writer: *std.Io.Writer, code: u16) !void {
    try writer.print("HTTP/1.1 {d}\r\nAccess-Control-Allow-Origin:*\r\nConnection:close\r\nContent-Length:0\r\n\r\n", .{code});
    try writer.flush();
}

fn parseModelArg(args: []const [:0]const u8) ![]const u8 {
    if (args.len == 1) return runtime_mod.MODEL_FILENAME;
    if (args.len == 3 and std.mem.eql(u8, args[1], "--model")) return args[2];
    return error.InvalidArgument;
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const model_path = try parseModelArg(args);
    const runtime = try init.gpa.create(FastRuntime);
    defer init.gpa.destroy(runtime);
    try runtime.load(io, model_path);

    var address: net.IpAddress = .{ .ip4 = net.Ip4Address.loopback(5000) };
    var server = try address.listen(io, .{ .reuse_address = true });
    defer server.deinit(io);
    std.debug.print("http://127.0.0.1:5000\n", .{});

    while (true) {
        const stream = try server.accept(io);
        defer stream.close(io);

        var request_buf: [4096]u8 = undefined;
        var stream_reader = stream.reader(io, &.{});
        const req = readRequest(&stream_reader.interface, &request_buf) catch {
            var write_buf: [256]u8 = undefined;
            var stream_writer = stream.writer(io, &write_buf);
            try sendStatus(&stream_writer.interface, 400);
            continue;
        };

        var write_buf: [1536]u8 = undefined;
        var stream_writer = stream.writer(io, &write_buf);
        const writer = &stream_writer.interface;

        if (std.mem.eql(u8, req.method, "OPTIONS")) {
            try writer.writeAll("HTTP/1.1 200 OK\r\nAccess-Control-Allow-Origin:*\r\nAccess-Control-Allow-Methods:POST\r\nAccess-Control-Allow-Headers:content-type\r\nConnection:close\r\nContent-Length:0\r\n\r\n");
            try writer.flush();
            continue;
        }
        if (!std.mem.eql(u8, req.method, "POST") or !std.mem.eql(u8, req.path, "/predict") or req.body.len != 28 * 28) {
            try sendStatus(writer, 400);
            continue;
        }

        const image: *const [28][28]u8 = @ptrCast(req.body.ptr);
        var scores: [CLASS_COUNT]f32 = undefined;
        const prediction = runtime.model.predictBytes(&runtime.workspace, image, &scores);
        var body_buf: [1024]u8 = undefined;
        const label = if (prediction == UNKNOWN_CLASS) "unknown" else "digit";
        const body = try std.fmt.bufPrint(
            &body_buf,
            "{{\"percentages\":[{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d}],\"prediction\":{d},\"label\":\"{s}\"}}",
            .{ scores[0], scores[1], scores[2], scores[3], scores[4], scores[5], scores[6], scores[7], scores[8], scores[9], scores[10], prediction, label },
        );
        try writer.print("HTTP/1.1 200 OK\r\nContent-Type:application/json\r\nAccess-Control-Allow-Origin:*\r\nContent-Length:{d}\r\nConnection:close\r\n\r\n", .{body.len});
        try writer.writeAll(body);
        try writer.flush();
    }
}
