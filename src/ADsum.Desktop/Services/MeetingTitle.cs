using System.IO;
using System.Text.Json;

namespace ADsum.Desktop.Services;

// Keep display spelling (API, OpenAI, etc.) independent of the filesystem
// slug. A provisional title can be improved when a full transcript arrives.
internal sealed record MeetingTitle(string Text, bool Provisional = false)
{
    internal const string FileName = "adsum-title.json";
    public string? Folder { get; init; }

    internal static MeetingTitle? Read(FileInfo? file)
    {
        if (file is null) return null;
        try
        {
            if (file.Length is <= 0 or > 4096 || AppPaths.HasLink(file.FullName)) return null;
            var title = JsonSerializer.Deserialize<MeetingTitle>(File.ReadAllText(file.FullName));
            // Renaming a folder by hand takes precedence over its old label.
            return title is { Text.Length: > 0 and <= 200 } && !string.IsNullOrWhiteSpace(title.Text) &&
                !title.Text.Any(char.IsControl) &&
                string.Equals(title.Folder, file.Directory!.Name, StringComparison.OrdinalIgnoreCase)
                ? title : null;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException)
        {
            return null;
        }
    }

    internal void Save(string directory)
    {
        var path = Path.Combine(directory, FileName);
        MeetingTextFile.Replace(path, JsonSerializer.Serialize(this with { Folder = Path.GetFileName(directory) }));
    }
}
