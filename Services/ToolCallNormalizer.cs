using System.Text.Json;

namespace ai_agent.Services;

/// <summary>
/// Fixes tool calls on the server before they reach the Tauri side:
///  - edit_file on a file that does not exist -> write_file (the file gets created)
///  - edit_file on an existing file           -> old_str/new_str rewritten to the file's exact text and line endings (CRLF-safe)
///  - write_file on an existing file the model has NOT read in this request -> read_file first
///    (stops blind overwrites of files the model never looked at)
///  - edit_file whose old_str cannot be located in a file that was not read -> read_file first
/// </summary>
public static class ToolCallNormalizer
{
    public static ParsedToolInvocation Normalize(
        ParsedToolInvocation call, string? root, ISet<string>? knownPaths = null, ILogger? logger = null)
    {
        if (string.IsNullOrWhiteSpace(root) || call.Args.ValueKind != JsonValueKind.Object)
            return call;

        var name = call.Name.Trim().ToLowerInvariant();
        var rel = Get(call.Args, "path") ?? Get(call.Args, "filePath");

        if (name == "write_file")
        {
            if (string.IsNullOrWhiteSpace(rel) || knownPaths is null) return call;
            var target = Resolve(root, rel);
            if (target is not null && File.Exists(target) && !knownPaths.Contains(NormalizePath(root, rel)))
            {
                logger?.LogInformation("write_file on unread existing file {Path}; reading it first", rel);
                return call with { Name = "read_file", Args = Make(("path", rel)) };
            }
            return call;
        }

        if (name is not ("edit_file" or "replace_in_file"))
            return call;

        var oldStr = Get(call.Args, "old_str") ?? Get(call.Args, "oldText") ?? Get(call.Args, "search");
        var newStr = Get(call.Args, "new_str") ?? Get(call.Args, "newText") ?? Get(call.Args, "replace");
        if (string.IsNullOrWhiteSpace(rel) || newStr is null)
            return call;

        var full = Resolve(root, rel);
        if (full is null)
            return call;

        if (!File.Exists(full))
        {
            logger?.LogInformation("edit_file target {Path} does not exist; converting to write_file", rel);
            return call with { Name = "write_file", Args = Make(("path", rel), ("content", newStr)) };
        }

        if (string.IsNullOrEmpty(oldStr))
            return call;

        string content;
        try { content = File.ReadAllText(full); }
        catch { return call; }

        if (!EditMatcher.TryLocate(content, oldStr, out var exact, out var fuzzy, out _))
        {
            if (knownPaths is not null && !knownPaths.Contains(NormalizePath(root, rel)))
            {
                logger?.LogInformation("edit_file on unread file {Path} did not match; reading it first", rel);
                return call with { Name = "read_file", Args = Make(("path", rel)) };
            }
            return call; // the tool reports the failure; the hint in the next prompt guides the model
        }

        var fixedNew = EditMatcher.ConvertNew(content, oldStr, newStr, fuzzy);
        return call with { Args = Make(("path", rel), ("old_str", exact), ("new_str", fixedNew)) };
    }

    /// <summary>Relative, lower-case, forward-slash form so "C:\proj\lib\a.dart" and "lib/a.dart" compare equal.</summary>
    public static string NormalizePath(string? root, string? path)
    {
        if (string.IsNullOrWhiteSpace(path)) return "";
        var p = path.Trim().Replace('\\', '/');
        if (!string.IsNullOrWhiteSpace(root))
        {
            var r = root.Trim().Replace('\\', '/').TrimEnd('/') + "/";
            if (p.StartsWith(r, StringComparison.OrdinalIgnoreCase)) p = p[r.Length..];
        }
        while (p.StartsWith("./", StringComparison.Ordinal)) p = p[2..];
        return p.TrimStart('/').ToLowerInvariant();
    }

    private static JsonElement Make(params (string Key, string Value)[] pairs) =>
        JsonSerializer.SerializeToElement(pairs.ToDictionary(p => p.Key, p => p.Value));

    private static string? Get(JsonElement obj, string key) =>
        obj.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;

    private static string? Resolve(string root, string rel)
    {
        try
        {
            var fullRoot = Path.GetFullPath(root).TrimEnd(Path.DirectorySeparatorChar) + Path.DirectorySeparatorChar;
            var sub = rel.Trim().Replace('/', Path.DirectorySeparatorChar).TrimStart(Path.DirectorySeparatorChar);
            var combined = Path.GetFullPath(Path.Combine(fullRoot, sub));
            return combined.StartsWith(fullRoot, StringComparison.OrdinalIgnoreCase) ? combined : null;
        }
        catch
        {
            return null;
        }
    }
}