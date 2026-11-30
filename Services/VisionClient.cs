using System.Text;
using System.Text.Json.Nodes;
using ai_agent.Models;
using Microsoft.Extensions.Options;

namespace ai_agent.Services;

/// <summary>Sends images to a second llama-server (Qwen3-VL + mmproj) started with start-vision.bat.</summary>
public sealed class VisionClient(IHttpClientFactory httpFactory, LlamaServerManager servers, IOptions<ModelOptions> options)
{
    private readonly ModelOptions _settings = options.Value;

    public static bool IsValidImage(VisionImage image)
    {
        if (string.IsNullOrWhiteSpace(image.Id) ||
            image.Id.Length > 120 ||
            image.Name?.Length > 255 ||
            image.DataUrl is not { Length: > 0 and <= 12_000_000 } url)
        {
            return false;
        }

        var separator = url.IndexOf(',');
        if (separator < 0) return false;

        var header = url[..separator];
        if (header is not ("data:image/png;base64" or "data:image/jpeg;base64" or "data:image/webp;base64"))
        {
            return false;
        }

        var encoded = url.AsSpan(separator + 1);
        var buffer = new byte[(encoded.Length / 4 + 1) * 3];
        if (!Convert.TryFromBase64Chars(encoded, buffer, out var length) || length == 0 || length > 10_000_000)
        {
            return false;
        }

        var bytes = buffer.AsSpan(0, length);
        return header switch
        {
            "data:image/png;base64" => bytes.StartsWith(new byte[] { 137, 80, 78, 71, 13, 10, 26, 10 }),
            "data:image/jpeg;base64" => bytes.StartsWith(new byte[] { 255, 216, 255 }),
            "data:image/webp;base64" => bytes.Length >= 12 &&
                                        bytes[..4].SequenceEqual("RIFF"u8) &&
                                        bytes.Slice(8, 4).SequenceEqual("WEBP"u8),
            _ => false
        };
    }

    public async Task<string> AnalyzeAsync(IReadOnlyList<VisionImage> images, string userRequest, CancellationToken cancellationToken)
    {
        var text = new StringBuilder();
        text.AppendLine("You are a visual inspection and comparison assistant for a software developer.");
        text.AppendLine("Respond in the same language as the user's request (Persian if the user writes in Persian).");
        text.AppendLine("Examine every attached image. When multiple images are provided, compare them carefully, point out differences, and explain what changes are needed in the user's project (such as Flutter/Dart or the active codebase) without forcing unrelated HTML or templates.");
        text.AppendLine();
        text.AppendLine($"User request: {userRequest}");
        text.AppendLine($"Attached images ({images.Count}):");
        for (var i = 0; i < images.Count; i++)
            text.AppendLine($"- Image {i + 1}: {images[i].Name ?? images[i].Id}");

        var parts = new JsonArray { new JsonObject { ["type"] = "text", ["text"] = text.ToString() } };
        foreach (var image in images)
        {
            parts.Add(new JsonObject
            {
                ["type"] = "image_url",
                ["image_url"] = new JsonObject { ["url"] = image.DataUrl }
            });
        }

        var body = new JsonObject
        {
            ["model"] = "vision",
            ["messages"] = new JsonArray
            {
                new JsonObject { ["role"] = "system", ["content"] = "You inspect attached images directly and respond accurately in the user's language." },
                new JsonObject { ["role"] = "user", ["content"] = parts }
            },
            ["max_tokens"] = Math.Max(512, _settings.VisionMaxOutputTokens),
            ["temperature"] = 0.2,
            ["stream"] = false
        };

        await servers.EnsureAsync(ServerKind.Vision, cancellationToken);
        var url = _settings.VisionServerUrl.TrimEnd('/') + "/v1/chat/completions";
        string raw;
        try
        {
            var http = httpFactory.CreateClient("llama");
            using var content = new StringContent(body.ToJsonString(), Encoding.UTF8, "application/json");
            using var response = await http.PostAsync(url, content, cancellationToken);
            raw = await response.Content.ReadAsStringAsync(cancellationToken);
            if (!response.IsSuccessStatusCode)
                throw new InvalidOperationException($"Vision server returned {(int)response.StatusCode}: {(raw.Length > 500 ? raw[..500] : raw)}");
        }
        catch (HttpRequestException ex)
        {
            throw new InvalidOperationException(
                $"Cannot reach the vision server at {_settings.VisionServerUrl}. Start it with start-vision.bat. ({ex.Message})", ex);
        }

        var result = JsonNode.Parse(raw)?["choices"]?[0]?["message"]?["content"] is JsonValue v && v.TryGetValue<string>(out var s) ? s : "";
        if (string.IsNullOrWhiteSpace(result))
            throw new InvalidOperationException("Vision model returned an empty response.");
        return result.Trim();
    }
}