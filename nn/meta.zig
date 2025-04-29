const std = @import("std");

pub fn copyData(dst_ptr: anytype, src_ptr: anytype) void {
  @setEvalBranchQuota(1000_000);
  const src_type = std.meta.Child(@TypeOf(src_ptr));
  const dst_type = std.meta.Child(@TypeOf(dst_ptr));

  if (src_type == dst_type) {
    dst_ptr.* = src_ptr.*;
    return;
  } else if (dst_type == void or src_type == void) {
    return;
  }

  const src_typeinfo = @typeInfo(src_type);
  const dst_typeinfo = @typeInfo(dst_type);

  if (comptime std.meta.activeTag(src_typeinfo) != std.meta.activeTag(dst_typeinfo)) {
    @compileError("Cant copy `" ++ @typeName(src_type) ++ "` to `" ++ @typeName(dst_type) ++ "` as they are different types entirely");
  }

  switch (dst_typeinfo) {
    .@"struct" => |info| {
      inline for (info.fields) |field| {
        copyData(&@field(dst_ptr, field.name), &@field(src_ptr, field.name));
      }
    },
    .@"array" => |info| {
      inline for (0..info.len) |i| {
        copyData(&@field(dst_ptr, i), &@field(src_ptr, i));
      }
    },
    else => {
      @compileError("Cant copy `" ++ @typeName(src_type) ++ "` to `" ++ @typeName(dst_type) ++ "` as they are incompatible");
    },
  }
}

fn getStrRepr(T: type) []const u8 {
  comptime var retval: []const u8 = &.{};
  comptime {
    const typeinfo = @typeInfo(T);
    retval = retval ++ @typeName(T);

    switch (typeinfo) {
      .@"struct" => |info| {
        for (info.fields) |field| {
          retval = retval ++ field.name;
          retval = retval ++ getStrRepr(field.type);
        }
        for (info.decls) |decl| {
          retval = retval ++ decl.name;
          const dval = @field(T, decl.name);
          const dtype = @TypeOf(dval);
          if (dtype == type) {
            retval = retval ++ getStrRepr(dval);
          // } else {
          //   retval = retval ++ std.fmt.comptimePrint("{any}", .{dval});
          }
        }
      },
      .@"array" => |info| {
        retval = retval ++ getStrRepr(info.child);
        retval = retval ++ std.fmt.comptimePrint("[{d}]", .{info.len});
        if (info.sentinel()) |sentinel| {
          retval = retval ++ std.fmt.comptimePrint("{any}", .{sentinel});
        }
      },
      else => {},
    }
  }

  return retval;
}

// This may change if you change name of any function or add a new function anywhere in your codebase!!
pub fn typeHash(T: type) u128 {
  comptime var hasher = std.hash.Fnv1a_128.init();
  comptime {
    const str_repr = getStrRepr(T);
    // @compileLog(str_repr);
    hasher.update(str_repr);
  }
  return comptime hasher.final();
}

const printLayoutOptions = struct {
  // skips zero sized fields if set to false
  sizeless: bool = false,

  // print newlines (results in visually nicer output when set to true)
  newlines: bool = true,

  // applies only if newlines is true
  padding: []const u8 = "  ",
};
fn printLayoutHelper(comptime T: type, comptime padding: []const u8, comptime options: printLayoutOptions) []const u8 {
  const tinfo = @typeInfo(T);

  // Must never be called with a zero sized type if sizeless is false
  if (!options.sizeless and @sizeOf(T) == 0) @compileError("Cant print layout for " ++ @typeName(T) ++ " as it has no size");

  if (tinfo != .@"struct") return "\"" ++ @typeName(T) ++ "\"";

  comptime var retval: []const u8 = &.{};
  const struct_fields = tinfo.@"struct".fields;

  retval = retval ++ "[";
  inline for (struct_fields) |f| {
    if (!options.sizeless and @sizeOf(f.type) == 0) continue;
    retval = retval ++ if (options.newlines) std.fmt.comptimePrint(
      if (options.newlines)
      \\{{
      \\{s}{s}"name": "{s}",
      \\{s}{s}"offset": {d},
      \\{s}{s}"info": {s}
      \\{s}}},
    , .{
      padding,options.padding, f.name,
      padding,options.padding, @offsetOf(T, f.name),
      padding,options.padding, comptime printLayoutHelper(f.type, padding ++ options.padding,options),
      padding,
    }) else std.fmt.comptimePrint(
      \\{{"name":"{s}","offset":{d},"info":"{s}"}},
      , .{f.name, @offsetOf(T, f.name), comptime printLayoutHelper(f.type, padding, options),}
    );
  }
  retval = retval[0..retval.len-1] ++ "]"; // remove last comma

  return retval;
}

// Prints the layout of a struct skipping any zero sized fields
pub fn printLayout(comptime T: type, comptime options: printLayoutOptions) []const u8 {
  if (@typeInfo(T) != .@"struct") @compileError("Can only print layout for structs");
  return comptime printLayoutHelper(T, "", options);
}

// This is more consistent than typeHash but may have collisions for similar types
pub fn typeLayoutHash(T: type) u128 {
  comptime {
    var hasher = std.hash.Fnv1a_128.init();
    hasher.update(printLayout(T, .{ .sizeless = true, .newlines = false }));
    return hasher.final();
  }
}


pub fn getMaximalIndex(elements: anytype) usize {
  var max_index: usize = 0;
  inline for (0..elements.len) |i| {
    if (elements[i] > elements[max_index]) max_index = i;
  }
  return max_index;
}

