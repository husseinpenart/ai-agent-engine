using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using ai_agent.Models;
using Microsoft.Extensions.Options;

namespace ai_agent.Services;

public sealed record ModelReply(string Text, List<ParsedToolInvocation> Calls, bool Truncated);

/// <summary>
/// Talks to llama-server (OpenAI-compatible API). llama-server applies Qwen3-Coder's own chat template
/// and parses its tool calls (--jinja), and keeps the KV cache between requests, so each agent step
/// only processes the new text.
/// </summary>
public sealed class LocalModelClient(
    IHttpClientFactory httpFactory,
    LlamaServerManager servers,
    VisionReportCache visionCache,
    ConversationContext contextManager,
    IOptions<ModelOptions> options,
    ILogger<LocalModelClient> logger)
{
    private static readonly JsonSerializerOptions Web = new(JsonSerializerDefaults.Web);
    private static readonly string[] SchemaKeys = ["parameters", "input_schema", "inputSchema"];
    private readonly ModelOptions _settings = options.Value;

    private const string Instructions = """
You are an autonomous coding agent working inside the user's connected project workspace.
Learn the project's language, framework and conventions from its files before changing anything.

Rules:
0. Stay on the task. Do exactly what the user asked and nothing else. Do not fix, refactor, rename, reformat or "improve" anything that was not requested, and do not touch other screens, themes, controllers, settings or utilities unless the requested change cannot work without them. Usually only 1-3 files need to change. If a visual analysis of screenshots is provided, it is the specification: implement the UI it describes for the screen the user named and keep that screen's existing logic, data and state management intact.
1. On the first step of a task, before any tool call, write 2-3 short lines in the user's language: the goal in your own words and the specific files you expect to change. Do not repeat this on later steps.
2. Be efficient. Read at most 3-5 files before you start changing code: only the file(s) you will modify plus one or two files that define things you must reuse (for example the theme or colors). Do not browse folders to "understand the project".
3. If a file you need does not exist, CREATE it with write_file (full content). Do not keep searching for it. If read_file says the file was not found, do not guess other paths: create the file, or call list_files once on its parent folder.
4. Prefer edit_file for existing files, with a SHORT old_str (1-4 lines copied exactly from the latest read_file output, unique in the file); make several small edits instead of one big block and never use a whole import block or function as old_str. Use write_file on an existing file only if you read it in this request and most of it must change; everything you were not asked to change must stay exactly as it was.
5. If edit_file fails, do not retry the same old_str: re-read the file once and use a shorter snippet, or switch to write_file.
6. Never repeat a tool call whose result is already in the conversation unless the file changed since.
7. Never invent tool results, and never say something was changed unless a tool result confirmed it.
8. When the task is finished, reply with a short summary in the user's language (Persian if the user writes Persian) that lists the files you changed. Do not include tool-call syntax in that final reply.
""";

    // Used only when the frontend does not send its own `tools` list.
    private const string FallbackTools = """
[
 {"name":"list_files","description":"List files in the workspace (recursive, ignores build and dependency folders). Optionally filter by a substring of the path.","parameters":{"type":"object","properties":{"path":{"type":"string","description":"Sub-directory relative to the workspace root. Default: root."},"pattern":{"type":"string","description":"Substring the file path must contain."}}}},
 {"name":"search_files","description":"Find files whose relative path contains the query.","parameters":{"type":"object","properties":{"query":{"type":"string","description":"Substring to look for in file paths."}},"required":["query"]}},
 {"name":"read_file","description":"Read a text file.","parameters":{"type":"object","properties":{"path":{"type":"string","description":"File path relative to the workspace root."}},"required":["path"]}},
 {"name":"write_file","description":"Create a new file or completely overwrite an existing one.","parameters":{"type":"object","properties":{"path":{"type":"string","description":"File path relative to the workspace root."},"content":{"type":"string","description":"Full file content."}},"required":["path","content"]}},
 {"name":"edit_file","description":"Replace one exact block of text in an existing file.","parameters":{"type":"object","properties":{"path":{"type":"string","description":"File path relative to the workspace root."},"old_str":{"type":"string","description":"Exact existing text, unique in the file."},"new_str":{"type":"string","description":"Replacement text."}},"required":["path","old_str","new_str"]}},
 {"name":"append_file","description":"Append text to the end of an existing file.","parameters":{"type":"object","properties":{"path":{"type":"string","description":"File path relative to the workspace root."},"content":{"type":"string","description":"Text to append."}},"required":["path","content"]}}
]
""";

    public static JsonElement ResolveTools(ChatRequest request)
    {
        if (request.Tools is { Count: > 0 })
            return JsonSerializer.SerializeToElement(request.Tools, Web);

        using var doc = JsonDocument.Parse(FallbackTools);
        return doc.RootElement.Clone();
    }

    public async Task<ModelReply> GenerateReplyAsync(
        ChatRequest request,
        IReadOnlyList<string> visionReports,
        CancellationToken cancellationToken)
    {
        var tools = ResolveTools(request);

        // Later steps of the same task do not carry the images: reuse the analysis remembered for this session.
        if (visionReports.Count == 0 && visionCache.Get(request.SessionId) is { } rememberedReport)
            visionReports = [rememberedReport];

        var toolsArray = ToOpenAiTools(tools);

        var contextJson = request.Context.ValueKind == JsonValueKind.Undefined ? "{}" : request.Context.GetRawText();
        if (contextJson.Length > 3000) contextJson = contextJson[..3000] + "…";

        var (recent, summary) = contextManager.Prepare(request.Messages!);

        // The system prompt is kept stable between steps so llama-server can reuse its cache.
        var system = new StringBuilder(Instructions);
        system.Append("\n\nWorkspace context (JSON): ").Append(contextJson);
        if (!string.IsNullOrWhiteSpace(summary))
            system.Append("\n\nEarlier conversation (summary):\n").Append(summary);
        var systemText = system.ToString();

        // ---- build turns -------------------------------------------------
        var toolLimit = Math.Clamp(_settings.ToolResultMaxChars, 2000, 60000);
        var turns = new List<Turn>();
        var pending = new Queue<string>();
        var lastUser = recent.FindLastIndex(m => m.Role == "user");

        for (var i = 0; i < recent.Count; i++)
        {
            var m = recent[i];
            var content = m.Content ?? "";

            if (m.Role == "assistant")
            {
                List<(string Id, string Name, string Args)>? calls = null;
                if (m.ToolCalls is { Count: > 0 })
                {
                    calls = [];
                    var j = 0;
                    foreach (var c in m.ToolCalls)
                    {
                        var id = $"call_{i}_{j++}";
                        pending.Enqueue(id);
                        var args = c.Args.ValueKind == JsonValueKind.Object ? c.Args.GetRawText() : "{}";
                        calls.Add((id, c.Name ?? "", args));
                    }
                }
                turns.Add(new Turn { Role = "assistant", Content = content.Trim(), Calls = calls });
            }
            else if (m.Role == "tool")
            {
                var id = pending.Count > 0 ? pending.Dequeue() : $"call_orphan_{i}";
                turns.Add(new Turn { Role = "tool", ToolCallId = id, Content = Clip(content, toolLimit) + Hint(content) });
            }
            else
            {
                if (i == lastUser && visionReports.Count > 0)
                    content += "\n\n[Visual analysis of the screenshots the user attached. Unless the request says otherwise, image 1 is the CURRENT screen and the last image is the TARGET design]\n" + string.Join("\n\n", visionReports);
                turns.Add(new Turn { Role = "user", Content = content });
            }
        }

        // ---- fit into the context window --------------------------------
        var toolsTokens = Est(toolsArray.ToJsonString()) + 200;
        var budget = Math.Max(2048,
            _settings.ContextSize - Math.Min(_settings.MaxOutputTokens, 4096) - 300 - toolsTokens - Est(systemText));

        int Cost(Turn t) => Est(t.Content) + 8 + (t.Calls?.Sum(c => Est(c.Name) + Est(c.Args)) ?? 0);
        int Total() => turns.Sum(Cost);

        for (var guard = 0; guard < 300 && Total() > budget; guard++)
        {
            var big = turns.FindIndex(t => t.Role == "tool" && t.Content.Length > 1500);
            if (big >= 0)
            {
                turns[big].Content = turns[big].Content[..1400] + "\n[...older tool output truncated...]";
                continue;
            }

            var lastUserTurn = turns.FindLastIndex(t => t.Role == "user");
            if (lastUserTurn > 0)
            {
                turns.RemoveAt(0);
                continue;
            }
            break;
        }
        var firstUser = turns.FindIndex(t => t.Role == "user");
        if (firstUser > 0) turns.RemoveRange(0, firstUser);

        // Read budget: nudge the model to start writing. Added to the LAST message only, to keep the cached prefix intact.
        var reads = CountReadsSinceLastUser(request.Messages!);
        if (reads >= 5 && turns.Count > 0)
        {
            turns[^1].Content += $"\n\n[System note: you have already made {reads} read/list calls for this request. Stop exploring and make the requested changes now with write_file or edit_file (create any missing files).]";
        }

        // ---- build request ------------------------------------------------
        var messages = new JsonArray { new JsonObject { ["role"] = "system", ["content"] = systemText } };
        foreach (var t in turns)
        {
            var o = new JsonObject { ["role"] = t.Role, ["content"] = t.Content };
            if (t.Role == "tool") o["tool_call_id"] = t.ToolCallId;
            if (t.Calls is { Count: > 0 })
            {
                o["tool_calls"] = new JsonArray(t.Calls.Select(c => (JsonNode)new JsonObject
                {
                    ["id"] = c.Id,
                    ["type"] = "function",
                    ["function"] = new JsonObject { ["name"] = c.Name, ["arguments"] = c.Args }
                }).ToArray());
            }
            messages.Add(o);
        }

        var promptTokens = Est(systemText) + toolsTokens + Total();
        var maxTokens = Math.Clamp(_settings.ContextSize - promptTokens - 128, 512, Math.Max(512, _settings.MaxOutputTokens));

        var body = new JsonObject
        {
            ["model"] = "local",
            ["messages"] = messages,
            ["max_tokens"] = maxTokens,
            ["temperature"] = _settings.Temperature,
            ["top_p"] = 0.8,
            ["top_k"] = 20,
            ["repeat_penalty"] = 1.0,
            ["stream"] = false,
            ["cache_prompt"] = true
        };
        if (toolsArray.Count > 0)
        {
            body["tools"] = toolsArray;
            body["tool_choice"] = "auto";
            body["parallel_tool_calls"] = false;
        }

        logger.LogInformation("Sending ≈{PromptTokens} prompt tokens ({Turns} turns, {Tools} tools), max output {MaxTokens}",
            promptTokens, turns.Count, toolsArray.Count, maxTokens);

        await servers.EnsureAsync(ServerKind.Coder, cancellationToken);
        var raw = await PostAsync(body, cancellationToken);
        return ParseReply(raw, tools);
    }

    // ---- HTTP + parsing ----------------------------------------------------

    private async Task<string> PostAsync(JsonObject body, CancellationToken cancellationToken)
    {
        var http = httpFactory.CreateClient("llama");
        var url = _settings.ServerUrl.TrimEnd('/') + "/v1/chat/completions";
        try
        {
            using var content = new StringContent(body.ToJsonString(), Encoding.UTF8, "application/json");
            using var response = await http.PostAsync(url, content, cancellationToken);
            var raw = await response.Content.ReadAsStringAsync(cancellationToken);
            if (!response.IsSuccessStatusCode)
                throw new InvalidOperationException($"llama-server returned {(int)response.StatusCode}: {Shorten(raw, 600)}");
            return raw;
        }
        catch (HttpRequestException ex)
        {
            throw new InvalidOperationException(
                $"Cannot reach llama-server at {_settings.ServerUrl}. Start it with start-coder.bat. ({ex.Message})", ex);
        }
    }

    private ModelReply ParseReply(string raw, JsonElement tools)
    {
        var root = JsonNode.Parse(raw);
        var choice = root?["choices"]?[0];
        var message = choice?["message"];
        var text = message?["content"] is JsonValue cv && cv.TryGetValue<string>(out var s) ? s : "";
        var truncated = choice?["finish_reason"] is JsonValue fv && fv.TryGetValue<string>(out var fr) && fr == "length";

        var timings = root?["timings"];
        logger.LogInformation(
            "llama-server: prompt {PromptN:F0} tok (from cache {Cached:F0}) at {Pps:F1} t/s; generated {PredN:F0} tok at {Gps:F1} t/s; finish={Finish}",
            Num(timings, "prompt_n"), Num(timings, "cache_n"), Num(timings, "prompt_per_second"),
            Num(timings, "predicted_n"), Num(timings, "predicted_per_second"),
            choice?["finish_reason"]?.ToString());

        var calls = new List<ParsedToolInvocation>();
        if (message?["tool_calls"] is JsonArray arr)
        {
            foreach (var tc in arr)
            {
                var fn = tc?["function"];
                var name = fn?["name"] is JsonValue nv && nv.TryGetValue<string>(out var n) ? n : null;
                if (string.IsNullOrWhiteSpace(name)) continue;

                if (!TryArgs(fn?["arguments"], out var args))
                {
                    logger.LogWarning("Tool call {Name} had invalid arguments and was dropped", name);
                    continue;
                }

                var id = tc?["id"] is JsonValue iv && iv.TryGetValue<string>(out var i) ? i : null;
                calls.Add(new ParsedToolInvocation(
                    string.IsNullOrWhiteSpace(id) ? "call_" + Guid.NewGuid().ToString("N")[..8] : id,
                    name.Trim(), args));
            }
        }

        // Safety net: if the server did not parse the call, try the raw text.
        if (calls.Count == 0 && (text.Contains("<function=") || text.Contains("<tool_call>")))
        {
            calls = ToolCallParser.Extract(text, tools);
            text = ToolCallParser.Strip(text);
        }

        return new ModelReply(text.Trim(), calls, truncated);
    }

    private static bool TryArgs(JsonNode? node, out JsonElement args)
    {
        args = default;
        try
        {
            string text;
            if (node is null) text = "{}";
            else if (node is JsonValue v && v.TryGetValue<string>(out var s)) text = s;
            else text = node.ToJsonString();
            if (string.IsNullOrWhiteSpace(text)) text = "{}";

            using var doc = JsonDocument.Parse(text);
            if (doc.RootElement.ValueKind != JsonValueKind.Object) return false;
            args = doc.RootElement.Clone();
            return true;
        }
        catch (JsonException)
        {
            return false;
        }
    }

    // ---- helpers ---------------------------------------------------------

    private static JsonArray ToOpenAiTools(JsonElement tools)
    {
        var result = new JsonArray();
        if (tools.ValueKind != JsonValueKind.Array) return result;

        foreach (var item in tools.EnumerateArray())
        {
            if (item.ValueKind != JsonValueKind.Object) continue;

            if (item.TryGetProperty("function", out var f) && f.ValueKind == JsonValueKind.Object)
            {
                result.Add(new JsonObject { ["type"] = "function", ["function"] = JsonNode.Parse(f.GetRawText()) });
                continue;
            }

            var name = Str(item, "name");
            if (string.IsNullOrWhiteSpace(name)) continue;

            JsonNode? schema = null;
            foreach (var key in SchemaKeys)
            {
                if (item.TryGetProperty(key, out var sc) && sc.ValueKind == JsonValueKind.Object)
                {
                    schema = JsonNode.Parse(sc.GetRawText());
                    break;
                }
            }
            schema ??= new JsonObject { ["type"] = "object", ["properties"] = new JsonObject() };

            result.Add(new JsonObject
            {
                ["type"] = "function",
                ["function"] = new JsonObject
                {
                    ["name"] = name,
                    ["description"] = Str(item, "description") ?? "",
                    ["parameters"] = schema
                }
            });
        }
        return result;
    }

    private static int CountReadsSinceLastUser(IReadOnlyList<ChatMessage> messages)
    {
        var count = 0;
        for (var i = messages.Count - 1; i >= 0; i--)
        {
            var m = messages[i];
            if (m.Role == "user") break;
            if (m.ToolCalls is not { Count: > 0 }) continue;
            foreach (var c in m.ToolCalls)
            {
                if (c.Name is "read_file" or "list_files" or "list_directory" or "search_files") count++;
            }
        }
        return count;
    }

    private static string Hint(string result)
    {
        var r = result.ToLowerInvariant();
        if (r.Contains("old_str") && (r.Contains("not found") || result.Contains("پیدا نشد")))
            return "\n[Hint: old_str did not match. Do not retry the same text. Re-read the file once, then use a much shorter old_str (1-3 lines) or use write_file with the full new content.]";
        if (r.Contains("cannot find the file") || r.Contains("cannot find the path") || r.Contains("os error 2") ||
            r.Contains("file not found") || r.Contains("no such file"))
            return "\n[Hint: this file does not exist. If the task needs it, create it now with write_file. Do not guess other paths.]";
        return "";
    }

    private static string Clip(string text, int max) =>
        text.Length <= max
            ? text
            : text[..max] + $"\n[Output truncated: {text.Length - max} more characters omitted.]";

    private static string Shorten(string s, int max) => s.Length <= max ? s : s[..max] + "…";

    // Conservative token estimate (code ≈ 3 chars/token, Persian/non-ASCII ≈ 1.6 chars/token).
    private static int Est(string s)
    {
        double tokens = 0;
        foreach (var c in s) tokens += c < 128 ? 0.32 : 0.6;
        return (int)tokens + 1;
    }

    private static double Num(JsonNode? node, string key)
    {
        try { return node?[key]?.GetValue<double>() ?? 0; }
        catch { return 0; }
    }

    private static string? Str(JsonElement obj, string key) =>
        obj.ValueKind == JsonValueKind.Object && obj.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.String
            ? v.GetString()
            : null;

    private sealed class Turn
    {
        public required string Role { get; init; }
        public string Content { get; set; } = "";
        public List<(string Id, string Name, string Args)>? Calls { get; init; }
        public string? ToolCallId { get; init; }
    }
}