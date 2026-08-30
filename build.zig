const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const app = b.addExecutable(.{
        .name = "cnn",
        .root_module = b.createModule(.{
            .root_source_file = b.path("main.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    b.installArtifact(app);

    const server = b.addExecutable(.{
        .name = "cnn-server",
        .root_module = b.createModule(.{
            .root_source_file = b.path("server.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    b.installArtifact(server);

    const run_step = b.step("run", "Evaluate an exported model on the official MNIST test split");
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
        .root_module = b.createModule(.{
            .root_source_file = b.path("fast_model.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const test_step = b.step("test", "Run model-runtime tests");
    test_step.dependOn(&b.addRunArtifact(model_tests).step);

    addWasmBuild(b, optimize);
}

fn addWasmBuild(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const model_path = b.option([]const u8, "model", "Path to the .mnz model embedded in the WebAssembly module") orelse "mnist_reject_v3.mnz";
    const wasm_target = b.resolveTargetQuery(.{
        .cpu_arch = .wasm32,
        .os_tag = .freestanding,
        .cpu_features_add = std.Target.wasm.featureSet(&.{.simd128}),
    });

    const generated = b.addWriteFiles();
    _ = generated.addCopyFile(.{ .cwd_relative = model_path }, "model.mnz");
    const embedded_source = generated.add(
        "embedded_model.zig",
        "pub const bytes align(4) = @embedFile(\"model.mnz\").*;\n",
    );

    const embedded_module = b.createModule(.{
        .root_source_file = embedded_source,
        .target = wasm_target,
        .optimize = optimize,
        .single_threaded = true,
    });
    const wasm_module = b.createModule(.{
        .root_source_file = b.path("wasm.zig"),
        .target = wasm_target,
        .optimize = optimize,
        .single_threaded = true,
    });
    wasm_module.addImport("embedded_model", embedded_module);

    const wasm = b.addExecutable(.{
        .name = "cnn",
        .root_module = wasm_module,
    });
    wasm.entry = .disabled;
    wasm.rdynamic = true;
    wasm.export_memory = true;

    const install_wasm = b.addInstallArtifact(wasm, .{});
    const install_demo = b.addInstallFileWithDir(b.path("demo.html"), .bin, "demo.html");
    const wasm_step = b.step("wasm", "Build browser WASM with the model embedded in the module");
    wasm_step.dependOn(&install_wasm.step);
    wasm_step.dependOn(&install_demo.step);
}
