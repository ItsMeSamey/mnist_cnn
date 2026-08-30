const std = @import("std");
pub const FastModel = struct {
    pub const model_filename = "model_284926022fc8da7df328b6a60eaf2b31.cnn";
    pub const serialized_model_bytes = 1_040_480;
    conv1_filter: [16][10]f32,
    conv1_bias: [10]f32,
    conv2_filter: [4][10]f32,
    conv2_bias: [10]f32,
    branch_dense1_weights: [10][49][196]f32,
    branch_dense1_biases: [10][49]f32,
    branch_dense2_weights: [10][10][49]f32,
    branch_dense2_biases: [10][10]f32,
    top1_weights: [100][100]f32,
    top1_biases: [100]f32,
    top2_weights: [100][100]f32,
    top2_biases: [100]f32,
    top3_weights: [50][100]f32,
    top3_biases: [50]f32,
    top4_weights: [50][50]f32,
    top4_biases: [50]f32,
    out_weights: [10][50]f32,
    out_biases: [10]f32,

    pub const Workspace = struct {
        padded: [31][31]f32,
        conv1_padded: [29][29][10]f32,
        branch_input: [10][196]f32,
        branch_hidden: [10][49]f32,
        branch_output: [10][10]f32,
        top_in: [100]f32,
        top1: [100]f32,
        top2: [100]f32,
        top3: [50]f32,
        top4: [50]f32,

        pub fn init(self: *Workspace) void {
            @memset(std.mem.asBytes(self), 0);
        }
    };

    pub fn initFrom(self: *FastModel, source: anytype) void {
        const top = source.layer.sequential_merged_layers;
        const branches = top[0].layer.parallel_merged_layers;
        inline for (0..10) |i| {
            const branch = branches[i].sequential_merged_layers;
            inline for (0..4) |fy| {
                inline for (0..4) |fx| self.conv1_filter[fy * 4 + fx][i] = @floatCast(branch[0].filter[fy][fx]);
            }
            self.conv1_bias[i] = @floatCast(branch[0].bias);
            inline for (0..2) |fy| {
                inline for (0..2) |fx| self.conv2_filter[fy * 2 + fx][i] = @floatCast(branch[1].filter[fy][fx]);
            }
            self.conv2_bias[i] = @floatCast(branch[1].bias);
            castCopy(&self.branch_dense1_weights[i], &branch[2].weights);
            castCopy(&self.branch_dense1_biases[i], &branch[2].biases);
            castCopy(&self.branch_dense2_weights[i], &branch[3].weights);
            castCopy(&self.branch_dense2_biases[i], &branch[3].biases);
        }
        castCopy(&self.top1_weights, &top[1].weights);
        castCopy(&self.top1_biases, &top[1].biases);
        castCopy(&self.top2_weights, &top[2].weights);
        castCopy(&self.top2_biases, &top[2].biases);
        castCopy(&self.top3_weights, &top[3].weights);
        castCopy(&self.top3_biases, &top[3].biases);
        castCopy(&self.top4_weights, &top[4].weights);
        castCopy(&self.top4_biases, &top[4].biases);
        castCopy(&self.out_weights, &top[5].weights);
        castCopy(&self.out_biases, &top[5].biases);
    }

    pub fn load(self: *FastModel, io: std.Io) !void {
        const dir = std.Io.Dir.cwd();
        const stat = try dir.statFile(io, model_filename, .{});
        if (stat.size != serialized_model_bytes) return error.InvalidFile;

        var file = try dir.openFile(io, model_filename, .{});
        defer file.close(io);
        var read_buffer: [16 * 1024]u8 = undefined;
        var file_reader = file.reader(io, &read_buffer);
        const reader = &file_reader.interface;

        for (0..10) |branch| {
            var conv1: [16]f32 = undefined;
            try readF32Array(16, reader, &conv1);
            for (0..16) |i| self.conv1_filter[i][branch] = conv1[i];
            self.conv1_bias[branch] = try readF32(reader);

            var conv2: [4]f32 = undefined;
            try readF32Array(4, reader, &conv2);
            for (0..4) |i| self.conv2_filter[i][branch] = conv2[i];
            self.conv2_bias[branch] = try readF32(reader);

            for (0..49) |row| try readF32Array(196, reader, &self.branch_dense1_weights[branch][row]);
            try readF32Array(49, reader, &self.branch_dense1_biases[branch]);
            for (0..10) |row| try readF32Array(49, reader, &self.branch_dense2_weights[branch][row]);
            try readF32Array(10, reader, &self.branch_dense2_biases[branch]);
        }

        for (0..100) |row| try readF32Array(100, reader, &self.top1_weights[row]);
        try readF32Array(100, reader, &self.top1_biases);
        for (0..100) |row| try readF32Array(100, reader, &self.top2_weights[row]);
        try readF32Array(100, reader, &self.top2_biases);
        for (0..50) |row| try readF32Array(100, reader, &self.top3_weights[row]);
        try readF32Array(50, reader, &self.top3_biases);
        for (0..50) |row| try readF32Array(50, reader, &self.top4_weights[row]);
        try readF32Array(50, reader, &self.top4_biases);
        for (0..10) |row| try readF32Array(50, reader, &self.out_weights[row]);
        try readF32Array(10, reader, &self.out_biases);
    }

    fn readF32(reader: *std.Io.Reader) !f32 {
        var value: f64 = undefined;
        try reader.readSliceAll(std.mem.asBytes(&value));
        return @floatCast(value);
    }

    fn readF32Array(comptime N: usize, reader: *std.Io.Reader, dst: *[N]f32) !void {
        var values: [N]f64 = undefined;
        try reader.readSliceAll(std.mem.asBytes(&values));
        for (0..N) |i| dst[i] = @floatCast(values[i]);
    }

    pub fn predictBytes(self: *const FastModel, workspace: *Workspace, image: *const [28][28]u8, scores: *[10]f32) u8 {
        const padded = &workspace.padded;
        const scale: f32 = 1.0 / 255.0;
        for (0..28) |y| {
            for (0..28) |x| padded[y + 2][x + 2] = @as(f32, @floatFromInt(image[y][x])) * scale;
        }

        const conv1_padded = &workspace.conv1_padded;
        const Vec8 = @Vector(8, f32);
        const Vec2 = @Vector(2, f32);
        const alpha8: Vec8 = @splat(0.125);
        const alpha2: Vec2 = @splat(0.125);
        const zero8: Vec8 = @splat(0);
        const zero2: Vec2 = @splat(0);
        const bias8: Vec8 = self.conv1_bias[0..8].*;
        const bias2: Vec2 = self.conv1_bias[8..10].*;
        for (0..28) |y| {
            for (0..28) |x| {
                var acc8 = bias8;
                var acc2 = bias2;
                inline for (0..4) |fy| inline for (0..4) |fx| {
                    const value = padded[y + fy][x + fx];
                    const splat8: Vec8 = @splat(value);
                    const splat2: Vec2 = @splat(value);
                    const w8: Vec8 = self.conv1_filter[fy * 4 + fx][0..8].*;
                    const w2: Vec2 = self.conv1_filter[fy * 4 + fx][8..10].*;
                    acc8 += splat8 * w8;
                    acc2 += splat2 * w2;
                };
                acc8 = @select(f32, acc8 < zero8, acc8 * alpha8, acc8);
                acc2 = @select(f32, acc2 < zero2, acc2 * alpha2, acc2);
                inline for (0..8) |branch| conv1_padded[y + 1][x + 1][branch] = acc8[branch];
                inline for (0..2) |i| conv1_padded[y + 1][x + 1][i + 8] = acc2[i];
            }
        }

        const branch_input = &workspace.branch_input;
        const bias2_8: Vec8 = self.conv2_bias[0..8].*;
        const bias2_2: Vec2 = self.conv2_bias[8..10].*;
        for (0..14) |y| {
            for (0..14) |x| {
                const iy = y * 2;
                const ix = x * 2;
                var acc8 = bias2_8;
                var acc2 = bias2_2;
                inline for (0..2) |fy| inline for (0..2) |fx| {
                    const input8: Vec8 = conv1_padded[iy + fy][ix + fx][0..8].*;
                    const input2: Vec2 = conv1_padded[iy + fy][ix + fx][8..10].*;
                    const w8: Vec8 = self.conv2_filter[fy * 2 + fx][0..8].*;
                    const w2: Vec2 = self.conv2_filter[fy * 2 + fx][8..10].*;
                    acc8 += input8 * w8;
                    acc2 += input2 * w2;
                };
                acc8 = @select(f32, acc8 < zero8, acc8 * alpha8, acc8);
                acc2 = @select(f32, acc2 < zero2, acc2 * alpha2, acc2);
                const index = y * 14 + x;
                inline for (0..8) |branch| branch_input[branch][index] = acc8[branch];
                inline for (0..2) |i| branch_input[i + 8][index] = acc2[i];
            }
        }

        const branch_hidden = &workspace.branch_hidden;
        const branch_output = &workspace.branch_output;
        inline for (0..10) |branch| {
            densePRelu(196, 49, &self.branch_dense1_weights[branch], &self.branch_dense1_biases[branch], &branch_input[branch], &branch_hidden[branch]);
            densePRelu(49, 10, &self.branch_dense2_weights[branch], &self.branch_dense2_biases[branch], &branch_hidden[branch], &branch_output[branch]);
        }

        const top_in = &workspace.top_in;
        inline for (0..10) |branch| {
            inline for (0..10) |i| top_in[branch * 10 + i] = branch_output[branch][i];
        }
        const top1 = &workspace.top1;
        const top2 = &workspace.top2;
        const top3 = &workspace.top3;
        const top4 = &workspace.top4;
        densePRelu(100, 100, &self.top1_weights, &self.top1_biases, top_in, top1);
        densePRelu(100, 100, &self.top2_weights, &self.top2_biases, top1, top2);
        densePRelu(100, 50, &self.top3_weights, &self.top3_biases, top2, top3);
        densePRelu(50, 50, &self.top4_weights, &self.top4_biases, top3, top4);

        var sum_sq: f32 = 0;
        inline for (0..10) |i| {
            const value = self.out_biases[i] + dot(50, &self.out_weights[i], top4);
            scores[i] = value * value;
            sum_sq += scores[i];
        }
        const inv_sum = 1.0 / sum_sq;
        var max_index: u8 = 0;
        inline for (0..10) |i| {
            scores[i] *= inv_sum;
            if (scores[i] > scores[max_index]) max_index = i;
        }
        return max_index;
    }

    fn prelu(x: f32) f32 {
        return if (x < 0) x * 0.125 else x;
    }

    fn densePRelu(comptime IN: usize, comptime OUT: usize, weights: *const [OUT][IN]f32, biases: *const [OUT]f32, input: *const [IN]f32, output: *[OUT]f32) void {
        for (0..OUT) |i| output[i] = prelu(biases[i] + dot(IN, &weights[i], input));
    }

    fn dot(comptime N: usize, a: *const [N]f32, b: *const [N]f32) f32 {
        const lanes = std.simd.suggestVectorLength(f32) orelse 4;
        const Vec = @Vector(lanes, f32);
        var acc: Vec = @splat(0);
        var i: usize = 0;
        while (i + lanes <= N) : (i += lanes) {
            const av: Vec = a[i..][0..lanes].*;
            const bv: Vec = b[i..][0..lanes].*;
            acc += av * bv;
        }
        var sum = @reduce(.Add, acc);
        while (i < N) : (i += 1) sum += a[i] * b[i];
        return sum;
    }

    fn castCopy(dst: anytype, src: anytype) void {
        const Dst = @TypeOf(dst.*);
        const Src = @TypeOf(src.*);
        if (@typeInfo(Dst) == .array and @typeInfo(Src) == .array) {
            for (0..dst.len) |i| castCopy(&dst[i], &src[i]);
        } else {
            dst.* = @floatCast(src.*);
        }
    }
};

pub const FastRuntime = struct {
    model: FastModel,
    workspace: FastModel.Workspace,

    pub fn prepare(self: *FastRuntime) void {
        self.workspace.init();
    }

    pub fn load(self: *FastRuntime, io: std.Io) !void {
        try self.model.load(io);
        self.prepare();
    }
};
