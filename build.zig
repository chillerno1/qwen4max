const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const strip = b.option(bool, "strip", "Strip debug symbols and local paths") orelse (optimize != .debug);

    // Compile shaders/qwen4max.metal -> zig-out/bin/qwen4max.metallib via xcrun metal + metallib
    const compile_air = b.addSystemCommand(&.{
        "xcrun",
        "--sdk",
        "macosx",
        "metal",
        "-O3",
        "-std=metal4.0",
        "-mmacosx-version-min=27.0",
        "-I",
    });
    compile_air.addDirectoryArg(b.path("src"));
    compile_air.addArg("-c");
    compile_air.addFileArg(b.path("shaders/qwen4max.metal"));
    compile_air.addArg("-o");
    const air_file = compile_air.addOutputFileArg("qwen4max.air");

    const compile_metallib = b.addSystemCommand(&.{
        "xcrun",
        "--sdk",
        "macosx",
        "metallib",
    });
    compile_metallib.addFileArg(air_file);
    compile_metallib.addArg("-o");
    const metallib_file = compile_metallib.addOutputFileArg("qwen4max.metallib");

    const install_metallib = b.addInstallBinFile(metallib_file, "qwen4max.metallib");

    const root_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .link_libc = true,
    });
    root_mod.addIncludePath(b.path("src"));
    root_mod.addCSourceFile(.{
        .file = b.path("src/metal_bridge.m"),
        .flags = &.{ "-O3", "-fobjc-arc", "-Wno-deprecated-declarations" },
    });
    root_mod.linkFramework("Metal", .{});
    root_mod.linkFramework("Foundation", .{});

    const exe = b.addExecutable(.{
        .name = "qwen4max",
        .root_module = root_mod,
    });
    exe.step.dependOn(&install_metallib.step);
    b.installArtifact(exe);

    const run_step = b.step("run", "Run qwen4max");
    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();
    run_step.dependOn(&run_cmd.step);

    const tests = b.addTest(.{
        .root_module = root_mod,
    });
    const run_tests = b.addRunArtifact(tests);
    run_tests.step.dependOn(&install_metallib.step);
    const test_step = b.step("test", "Run unit tests");
    test_step.dependOn(&run_tests.step);
}
