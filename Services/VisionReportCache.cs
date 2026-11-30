using System.Collections.Concurrent;

namespace ai_agent.Services;

/// <summary>
/// Remembers the visual analysis per chat session. The frontend only sends the images with the first step of a task;
/// without this, every later step would forget what the screenshots showed.
/// </summary>
public sealed class VisionReportCache
{
    private readonly ConcurrentDictionary<string, (string ImageKey, string Report)> _items = new();

    public static string KeyOf(IEnumerable<string?> imageIds) => string.Join("|", imageIds.Select(id => id ?? ""));

    public void Set(string? sessionId, string imageKey, string report)
    {
        if (string.IsNullOrWhiteSpace(sessionId)) return;
        if (_items.Count > 50) _items.Clear();
        _items[sessionId] = (imageKey, report);
    }

    public bool TryGet(string? sessionId, out string imageKey, out string report)
    {
        imageKey = "";
        report = "";
        if (string.IsNullOrWhiteSpace(sessionId) || !_items.TryGetValue(sessionId, out var item)) return false;
        (imageKey, report) = item;
        return true;
    }

    public string? Get(string? sessionId) => TryGet(sessionId, out _, out var report) ? report : null;
}