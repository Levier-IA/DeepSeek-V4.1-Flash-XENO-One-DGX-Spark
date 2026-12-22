//! Process-local cached memfd loader for `.safetensors.xnt` shards (zero-disk XNT1).
const std = @import("std");
const Io = std.Io;

pub extern fn xeno_open_xnt_as_safetensors_memfd(xnt_path: [*:0]const u8) c_int;
pub extern fn xeno_purge_xnt_memfd_cache() void;

pub fn purgeCache() void {
    if (@import("builtin").os.tag != .linux) return;
    xeno_purge_xnt_memfd_cache();
}

/// Opens `path` directly; on FileNotFound for `*.safetensors`, transparently decodes `<path>.xnt`
/// into a cached anonymous memfd so Bound/Content/Pack see a stable inode & exact byte stream.
pub fn openShardOrXnt(io: Io, path: []const u8) !Io.File {
    return Io.Dir.cwd().openFile(io, path, .{}) catch |err| {
        if (err != error.FileNotFound or @import("builtin").os.tag != .linux) return err;
        if (!std.mem.endsWith(u8, path, ".safetensors")) return err;
        var buf: [Io.Dir.max_path_bytes + 5]u8 = undefined;
        const xp = std.fmt.bufPrint(buf[0 .. buf.len - 1], "{s}.xnt", .{path}) catch return err;
        buf[xp.len] = 0;
        const fd = xeno_open_xnt_as_safetensors_memfd(buf[0..xp.len :0].ptr);
        if (fd < 0) return err;
        return .{ .handle = @intCast(fd), .flags = .{ .nonblocking = false } };
    };
}
