namespace ai_agent.Services;

/// <summary>
/// Locates old_str inside a file the way a coding agent needs:
///  - ignores CRLF vs LF differences
///  - refuses ambiguous matches
///  - falls back to a line-by-line match that ignores indentation/trailing whitespace
/// TryLocate returns the EXACT text as it appears in the file, so a plain exact-match editor
/// (e.g. the Tauri side) succeeds with it.
/// </summary>
public static class EditMatcher
{
    public static bool TryLocate(string content, string oldStr, out string exactOld, out bool fuzzy, out string error)
    {
        exactOld = "";
        fuzzy = false;
        error = "";

        if (string.IsNullOrEmpty(oldStr))
        {
            error = "old_str is empty. Use write_file to create or fully overwrite a file.";
            return false;
        }

        var eol = content.Contains("\r\n") ? "\r\n" : "\n";
        var text = content.Replace("\r\n", "\n");
        var oldN = oldStr.Replace("\r\n", "\n");

        var first = text.IndexOf(oldN, StringComparison.Ordinal);
        if (first >= 0)
        {
            if (text.IndexOf(oldN, first + oldN.Length, StringComparison.Ordinal) >= 0)
            {
                error = "old_str matches more than once. Include more surrounding lines so it is unique.";
                return false;
            }

            exactOld = oldN.Replace("\n", eol);
            return true;
        }

        var lines = text.Split('\n');
        var oldLines = oldN.Trim('\n').Split('\n');
        var found = -1;
        var count = 0;

        for (var i = 0; i + oldLines.Length <= lines.Length; i++)
        {
            var ok = true;
            for (var j = 0; j < oldLines.Length && ok; j++)
                ok = lines[i + j].Trim() == oldLines[j].Trim();

            if (ok)
            {
                if (found < 0) found = i;
                count++;
            }
        }

        if (count == 1)
        {
            exactOld = string.Join(eol, lines[found..(found + oldLines.Length)]);
            fuzzy = true;
            return true;
        }

        error = count > 1
            ? "old_str matches multiple places (ignoring whitespace). Include more surrounding lines."
            : "old_str was not found. The file may have changed or the text differs. Call read_file again and copy the exact text.";
        return false;
    }

    public static bool TryReplace(string content, string oldStr, string newStr, out string updated, out string error)
    {
        updated = content;
        if (!TryLocate(content, oldStr, out var exact, out var fuzzy, out error))
            return false;

        var replacement = ConvertNew(content, oldStr, newStr, fuzzy);
        var at = content.IndexOf(exact, StringComparison.Ordinal);
        if (at < 0)
        {
            error = "Matched text could not be located (mixed line endings). Use write_file instead.";
            return false;
        }

        updated = content[..at] + replacement + content[(at + exact.Length)..];
        return true;
    }

    /// <summary>Converts new_str to the file's line endings (and trims stray edge newlines after a fuzzy match).</summary>
    public static string ConvertNew(string content, string oldStr, string newStr, bool fuzzy)
    {
        var eol = content.Contains("\r\n") ? "\r\n" : "\n";
        var n = newStr.Replace("\r\n", "\n");
        if (fuzzy)
        {
            if (!oldStr.EndsWith('\n')) n = n.TrimEnd('\n');
            if (!oldStr.StartsWith('\n')) n = n.TrimStart('\n');
        }
        return n.Replace("\n", eol);
    }
}