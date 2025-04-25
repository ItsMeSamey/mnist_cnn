const std = @import("std");
const posix = std.posix;

const Server = struct {
  // fd of Socket that is listening
  sock: posix.socket_t,

  // init the server
  pub fn init(comptime ip: [4]u8, comptime port: u16) !Server {
    const addr: posix.sockaddr = @bitCast(posix.sockaddr.in {
      .family = posix.AF.INET,
      .addr = @as(u32, @bitCast(ip)),
      .port = std.mem.nativeToBig(u16, port),
    });

    const sock = try posix.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    if (sock == 0) {
      std.debug.print("socket failed\n", .{});
      return error.SocketError;
    }
    errdefer posix.close(sock);

    // Make the socket reusable
    try posix.setsockopt(sock, posix.SOL.SOCKET, posix.SO.REUSEADDR, &std.mem.toBytes(@as(u32, 1)));
    try posix.bind(sock, &addr, @sizeOf(@TypeOf(addr)));
    try posix.listen(sock, posix.system.SOMAXCONN);

    return .{ .sock = sock };
  }

  // Struct returned on accepting connection
  const AcceptResponse = struct{
    client: posix.socket_t,
    request: []u8,

    pub fn close(conn: *const @This()) void {
      posix.close(conn.client);
    }

    pub fn responseWriter(self: *const @This()) ResponseWriter {
      return .{ .writer = self.anyWriter() };
    }

    fn anyWriter(client_self: *const @This()) std.io.AnyWriter {
      return .{
        .context = @ptrCast(client_self),
        .writeFn = struct {
          fn write(context: *const anyopaque, data: []const u8) !usize {
            return posix.write(@as(@TypeOf(client_self), @ptrCast(@alignCast(context))).client, data);
          }
        }.write,
      };
    }
  };

  // Wait for accept and return the client and request
  pub fn accept(self: *Server, buf: []u8) !AcceptResponse {
    const client = try posix.accept(self.sock, null, null, 0);
    if (client < 0) return error.AcceptError;
    errdefer posix.close(client);

    const n: usize = try posix.read(client, buf);
    return .{ .client = client, .request = buf[0..n] };
  }

  // Deinit the server
  pub fn deinit(self: *Server) void {
    posix.close(self.sock);
  }
};

const ResponseWriter = struct {
  const Self = @This();
  const Header = struct {
    k: []const u8,
    v: []const u8,
  };

  const FormatString = "HTTP/1.1 {d}\r\nAccess-Control-Allow-Origin:*\r\n";

  writer: std.io.AnyWriter,

  pub fn sendStatus(self: *const Self, comptime code: u16) !void {
    try std.fmt.format(self.writer, FormatString ++ "Connection:close\r\n\r\n", .{ code });
  }

  pub fn writeError(self: *const Self, comptime code: u16) !void {
    const trace = @errorReturnTrace();
    if (trace) |t| {
      try t.format("Error {}", .{}, std.io.getStdOut());
    }
    try std.fmt.format(self.writer, FormatString ++ "Connection:close\r\n\r\n", .{ code });
  }

  pub fn writeString(self: *const Self, data: []const u8 ) !void {
    try std.fmt.format(self.writer, FormatString ++ "Content-Length:{d}\r\n\r\n{s}", .{200, data.len, data});
  }
};

const ParseRequest = struct {
  method: []const u8,
  path: []const u8,
  headers: []const u8,
  body: []const u8,
};
fn parseRequest(input_ro: []const u8) !ParseRequest {
  var input = input_ro;
  // First line is the request `[METHOD] [PATH] HTTP/1.1`
  var first = input[0..std.mem.indexOfPosLinear(u8, input, 0, "\r\n") orelse return error.InvalidRequest];
  input = input[first.len+2..];
  const headers = input[0..std.mem.indexOfPosLinear(u8, input, 0, "\r\n\r\n") orelse return error.InvalidRequest];
  input = input[headers.len+4..];
  const body = input;

  const method = first[0..std.mem.indexOfScalar(u8, first, ' ') orelse return error.InvalidRequest];
  first = first[method.len+1..];
  const path = first[0..std.mem.indexOfScalar(u8, first, ' ') orelse return error.InvalidRequest];

  return .{
    .method = method,
    .path = path,
    .headers = headers,
    .body = body,
  };
}

const cnn = @import("main.zig").cnn;

pub fn main() !void {
  const tester = try cnn.Tester.load();
  var server = try Server.init(.{ 127, 0, 0, 1 }, 5000);
  defer server.deinit();

  std.debug.print("Server started at 127.0.0.1:5000\n", .{});

  var buf: [1 << 16]u8 = undefined;
  while (true) {
    const conn = try server.accept(buf[0..]);
    defer conn.close();

    const parsed = parseRequest(conn.request) catch {
      try conn.responseWriter().writeError(400);
      continue;
    };
    if (!std.mem.eql(u8, parsed.method, "POST") or !std.mem.eql(u8, parsed.path, "/predict") or parsed.body.len != 28*28) {
      if (std.mem.eql(u8, parsed.method, "OPTIONS")) {
        try conn.responseWriter().writer.writeAll("HTTP/1.1 200 OK\r\nAccess-Control-Allow-Origin:*\r\nAccess-Control-Allow-Methods:POST\r\nAccess-Control-Allow-Headers:content-type\r\nConnection:close\r\n\r\n");
      }
      try conn.responseWriter().writeError(400);
      continue;
    }

    const image: [28][28]u8 = @bitCast(parsed.body[0..28*28].*);
    var converted: [28][28]f64 = undefined;
    inline for (image, 0..) |row, i| {
      inline for (row, 0..) |val, j| {
        converted[i][j] = @as(f64, @floatFromInt(val)) / 255.0;
      }
    }
    var result: [10]f64 = undefined;
    tester.forward(&converted, @ptrCast(&result));
    var max_index: usize = 0;
    inline for (0..result.len) |i| {
      if (result[i] > result[max_index]) max_index = i;
    }

    const string = std.fmt.bufPrint(&buf,
      \\{{"percentages":[{d},{d},{d},{d},{d},{d},{d},{d},{d},{d}],"prediction":{d}}}
    , .{
      result[0], result[1], result[2], result[3], result[4], result[5], result[6], result[7], result[8], result[9],
      max_index,
    }) catch unreachable;
    try conn.responseWriter().writeString(string);
    conn.close();
  }
}

