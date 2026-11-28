using System.Text.Json;

namespace ai_agent.Services;

/// <summary>
/// Fixes tool calls on the server before they reach the Tauri side:
///  - edit_file on a file that does not exist  -> becomes write_file (the file gets created)
///  - edit_file on an existing file            -> old_str/new_str are rewritten to match the file's
///                                                exact text and line endings (CRLF-safe)
/// </summary>
public static class ToolCallNormalizer
{
    public static ParsedToolInvocation Normalize(ParsedToolInvocation call, string? root, ILogger? logger = null)
    {
        if (string.IsNullOrWhiteSpace(root) || call.Args.ValueKind != JsonValueKind.Object)
            return call;

        var name = call.Name.Trim().ToLowerInvariant();
        if (name is not ("edit_file" or "replace_in_file"))
            return call;

        var rel = Get(call.Args, "path") ?? Get(call.Args, "filePath");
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
            return call; // let the tool report the failure; the hint in the next prompt guides the model

        var fixedNew = EditMatcher.ConvertNew(content, oldStr, newStr, fuzzy);
        return call with { Args = Make(("path", rel), ("old_str", exact), ("new_str", fixedNew)) };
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