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

    const run_step = b.step("run", "Evaluate the trained model on MNIST");
    const run_cmd = b.addRunArtifact(app);
    run_cmd.step.dependOn(b.getInstallStep());
    if (b.args) |args| run_cmd.addArgs(args);
    run_step.dependOn(&run_cmd.step);

    const serve_step = b.step("serve", "Run the local prediction server");
    const serve_cmd = b.addRunArtifact(server);
    serve_cmd.step.dependOn(b.getInstallStep());
    serve_step.dependOn(&serve_cmd.step);

    const image_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("image_operations.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const layer_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("nn/layers.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const test_step = b.step("test", "Run augmentation and layer tests");
    test_step.dependOn(&b.addRunArtifact(image_tests).step);
    test_step.dependOn(&b.addRunArtifact(layer_tests).step);
}
