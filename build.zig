const std = @import("std");

const default_model = "models/mnist_reject_v4.mnz";

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const app = b.addExecutable(.{
        .name = "cnn",
        .use_llvm = true,
        .root_module = b.createModule(.{
            .root_source_file = b.path("zig/main.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    b.installArtifact(app);

    const server = b.addExecutable(.{
        .name = "cnn-server",
        .use_llvm = true,
        .root_module = b.createModule(.{
            .root_source_file = b.path("zig/server.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    b.installArtifact(server);

    const run_step = b.step("run", "Evaluate the shared model on the official MNIST test split");
    const run_cmd = b.addRunArtifact(app);
    run_cmd.step.dependOn(b.getInstallStep());
    if (b.args) |args| run_cmd.addArgs(args);
    run_step.dependOn(&run_cmd.step);

    const serve_step = b.step("serve", "Run the local prediction server");
    const serve_cmd = b.addRunArtifact(server);
    serve_cmd.step.dependOn(b.getInstallStep());
    if (b.args) |args| serve_cmd.addArgs(args);
    serve_step.dependOn(&serve_cmd.step);

    const model_tests = b.addTest(.{
        .use_llvm = true,
        .root_module = b.createModule(.{
            .root_source_file = b.path("zig/fast_model.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const test_step = b.step("test", "Run model-runtime tests");
    test_step.dependOn(&b.addRunArtifact(model_tests).step);

    addWasmBuild(b, optimize);
}

fn addWasmBuild(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const model_path = b.option([]const u8, "model", "Path to the fp16 .mnz model") orelse default_model;
    const wasm_target = b.resolveTargetQuery(.{
        .cpu_arch = .wasm32,
        .os_tag = .freestanding,
        .cpu_features_add = std.Target.wasm.featureSet(&.{.simd128}),
    });

    const runtime_optimize: std.builtin.OptimizeMode = if (optimize == .Debug) .Debug else .ReleaseFast;
    const xz_optimize: std.builtin.OptimizeMode = if (optimize == .Debug) .Debug else .ReleaseSmall;
    const runtime_module = b.createModule(.{
        .root_source_file = b.path("zig/fast_model.zig"),
        .target = wasm_target,
        .optimize = runtime_optimize,
        .single_threaded = true,
    });
    const xz_module = b.createModule(.{
        .root_source_file = b.path("zig/xz_loader.zig"),
        .target = wasm_target,
        .optimize = xz_optimize,
        .single_threaded = true,
    });
    const wasm_module = b.createModule(.{
        .root_source_file = b.path("zig/wasm.zig"),
        .target = wasm_target,
        .optimize = runtime_optimize,
        .single_threaded = true,
        .strip = true,
    });
    wasm_module.addImport("runtime", runtime_module);
    wasm_module.addImport("xz_loader", xz_module);

    const wasm = b.addExecutable(.{
        .name = "cnn",
        .root_module = wasm_module,
        .use_llvm = true,
    });
    wasm.entry = .disabled;
    wasm.rdynamic = true;
    wasm.export_memory = true;

    // Tuned for the alternating byte structure of fp16 parameters. A 4 KiB
    // dictionary matched larger dictionaries on representative exports while
    // reducing decoder memory in the browser.
    const compress = b.addSystemCommand(&.{
        "xz",
        "--stdout",
        "--format=xz",
        "--check=crc32",
        "--threads=1",
        "--lzma2=dict=4KiB,lc=1,lp=1,pb=0,mode=normal,nice=273,mf=bt4,depth=0",
    });
    compress.addFileArg(.{ .cwd_relative = model_path });
    const compressed_model = compress.captureStdOut(.{ .basename = "mnist_reject_v4.mnz.xz" });

    const install_wasm = b.addInstallArtifact(wasm, .{});
    const install_model = b.addInstallFileWithDir(compressed_model, .bin, "mnist_reject_v4.mnz.xz");
    const wasm_step = b.step("wasm", "Build the stripped WASM runner and XZ-compress the shared fp16 model");
    wasm_step.dependOn(&install_wasm.step);
    wasm_step.dependOn(&install_model.step);
}
