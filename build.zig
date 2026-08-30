const std = @import("std");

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

    const run_step = b.step("run", "Run the Zig inference CLI");
    const run_cmd = b.addRunArtifact(app);
    run_cmd.step.dependOn(b.getInstallStep());
    if (b.args) |args| run_cmd.addArgs(args);
    run_step.dependOn(&run_cmd.step);

    const main_tests = b.addTest(.{
        .use_llvm = true,
        .root_module = b.createModule(.{
            .root_source_file = b.path("zig/main.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const model_tests = b.addTest(.{
        .use_llvm = true,
        .root_module = b.createModule(.{
            .root_source_file = b.path("zig/fast_model.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const test_step = b.step("test", "Run runtime, CLI, and augmentation tests");
    test_step.dependOn(&b.addRunArtifact(main_tests).step);
    test_step.dependOn(&b.addRunArtifact(model_tests).step);

    addWasmBuild(b, optimize);
}

fn addWasmBuild(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const wasm_target = b.resolveTargetQuery(.{
        .cpu_arch = .wasm32,
        .os_tag = .freestanding,
        .cpu_features_add = std.Target.wasm.featureSet(&.{.simd128}),
    });
    const runtime_optimize: std.builtin.OptimizeMode = if (optimize == .Debug) .Debug else .ReleaseFast;
    const runtime_module = b.createModule(.{
        .root_source_file = b.path("zig/fast_model.zig"),
        .target = wasm_target,
        .optimize = runtime_optimize,
        .single_threaded = true,
    });
    const augment_module = b.createModule(.{
        .root_source_file = b.path("zig/augment.zig"),
        .target = wasm_target,
        .optimize = runtime_optimize,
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
    wasm_module.addImport("augment", augment_module);

    // The browser artifact is self-contained: compile the deployment model into
    // the WASM data section rather than requiring a second fetch/upload ABI.
    const embedded_model_module = b.createModule(.{
        .root_source_file = b.path("models/embed.zig"),
        .target = wasm_target,
        .optimize = runtime_optimize,
    });
    wasm_module.addImport("embedded_model", embedded_model_module);

    const wasm = b.addExecutable(.{ .name = "cnn", .root_module = wasm_module, .use_llvm = true });
    wasm.entry = .disabled;
    wasm.rdynamic = true;
    wasm.export_memory = true;

    const install_wasm = b.addInstallArtifact(wasm, .{});
    const wasm_step = b.step("wasm", "Build the stripped Zig/WASM inference runtime");
    wasm_step.dependOn(&install_wasm.step);
}
