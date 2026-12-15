using System.Net;
using System.Text.Json;

namespace ADsum.Desktop.Services;

// Server response text can contain fragments of credentials or meeting data.
// Classify it here, before exceptions reach either the UI or a CLI result.
internal sealed class OpenAiRequestException : InvalidOperationException
{
    internal bool TrySmallerAudioFiles { get; }

    internal OpenAiRequestException(HttpStatusCode status, string body)
        : base(Describe(status))
    {
        TrySmallerAudioFiles = status == HttpStatusCode.RequestEntityTooLarge ||
            (status == HttpStatusCode.BadRequest && IsFileLimit(body));
    }

    private static string Describe(HttpStatusCode status) => status switch
    {
        HttpStatusCode.Unauthorized or HttpStatusCode.Forbidden =>
            $"HTTP {(int)status}. Check your OpenAI API key in General and the project's model permissions.",
        HttpStatusCode.TooManyRequests => "Check your OpenAI usage limits and available credit, then try again.",
        HttpStatusCode.NotFound => "Check that the selected model is available to your OpenAI project.",
        HttpStatusCode.RequestEntityTooLarge => "The request exceeds the OpenAI size limit.",
        _ when (int)status >= 500 => $"OpenAI is temporarily unavailable (HTTP {(int)status}). Try again later.",
        _ => $"OpenAI could not process the request (HTTP {(int)status}). Check the selected model and input."
    };

    private static bool IsFileLimit(string body)
    {
        if (body.Contains("audio duration", StringComparison.OrdinalIgnoreCase) &&
            body.Contains("longer than", StringComparison.OrdinalIgnoreCase)) return true;
        try
        {
            using var document = JsonDocument.Parse(body);
            return document.RootElement.ValueKind == JsonValueKind.Object &&
                document.RootElement.TryGetProperty("error", out var error) && error.ValueKind == JsonValueKind.Object &&
                error.TryGetProperty("param", out var param) && param.ValueKind == JsonValueKind.String && param.ValueEquals("file") &&
                error.TryGetProperty("code", out var code) && code.ValueKind == JsonValueKind.String && code.ValueEquals("invalid_value");
        }
        catch (JsonException)
        {
            return false;
        }
    }
}
