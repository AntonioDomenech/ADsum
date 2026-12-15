using System.Globalization;
using System.IO;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using System.Windows.Media.Imaging;

namespace ADsum.Desktop.Services;

public sealed record SessionCapture(string Id, DateTimeOffset CreatedAt, double? OffsetSeconds, string Text, string? ImageFile = null, string? AttachmentFile = null)
{
    public string TimeLabel => OffsetSeconds is { } seconds ? FormatTime(TimeSpan.FromSeconds(seconds)) : "After recording";
    public string Kind => ImageFile is not null ? "Screenshot" : AttachmentFile is not null ? "Attachment" : "Note";
    public string Caption => ImageFile is not null ? "Screenshot" : Text?.Split('\n')[0] ?? "";
    public string Summary => $"{TimeLabel}  ·  {(ImageFile is null ? Text.Split('\n')[0] : "Screenshot")}";
    public static string FormatTime(TimeSpan time) => $"{(long)time.TotalHours:00}:{time.Minutes:00}:{time.Seconds:00}";
    public static SessionCapture Create(string text, TimeSpan? offset) =>
        new(Guid.NewGuid().ToString("N"), DateTimeOffset.Now, offset?.TotalSeconds, text);
}

/// <summary>Each capture is an independent, readable file. Folder renames carry all captures with them.</summary>
public static class SessionCaptureStore
{
    private static readonly HashSet<string> AttachmentTypes = new(StringComparer.OrdinalIgnoreCase)
    {
        ".pdf", ".docx", ".xlsx", ".pptx", ".txt", ".md", ".csv", ".jpg", ".jpeg", ".png", ".webp"
    };
    internal static bool IsAttachmentName(string name) =>
        name.StartsWith("attachment-", StringComparison.OrdinalIgnoreCase) &&
        AttachmentTypes.Contains(Path.GetExtension(name)) &&
        Guid.TryParseExact(Path.GetFileNameWithoutExtension(name)["attachment-".Length..], "N", out _);

    public const string DraftFileName = "personal-note-draft.json";
    private const string MetadataPrefix = "<!-- ADsum capture: ";
    private static readonly UTF8Encoding Utf8 = new(false);

    public static IReadOnlyList<SessionCapture> Load(string directory) => Directory.Exists(directory)
        ? Directory.EnumerateFiles(directory, "personal-note-*.md").Where(p => !AppPaths.HasLink(p)).Select(ReadCapture)
            .OrderBy(entry => entry.CreatedAt).ThenBy(entry => entry.Id).ToList()
        : [];

    public static SessionCapture? LoadDraft(string directory)
    {
        var path = Path.Combine(directory, DraftFileName);
        if (!File.Exists(path) || AppPaths.HasLink(path)) return null;
        var draft = JsonSerializer.Deserialize<SessionCapture>(File.ReadAllText(path))
            ?? throw new InvalidDataException("This draft cannot be read. The file is unchanged.");
        Validate(draft);
        return draft;
    }

    public static void SaveDraft(string directory, SessionCapture draft) =>
        AtomicWrite(Path.Combine(directory, DraftFileName), JsonSerializer.Serialize(draft), overwrite: true);

    public static void ClearDraft(string directory)
    {
        var path = Path.Combine(directory, DraftFileName);
        AppPaths.RequireWritable(path);
        File.Delete(path);
    }

    public static string SaveNote(string directory, SessionCapture entry)
    {
        Validate(entry);
        if (string.IsNullOrWhiteSpace(entry.Text) && entry.ImageFile is null)
            throw new ArgumentException("Write a note before saving it.");
        var path = Path.Combine(directory, $"personal-note-{entry.Id}.md");
        var metadata = JsonSerializer.Serialize(entry with { Text = "" });
        var content = $"{MetadataPrefix}{metadata} -->\n\n# {entry.TimeLabel}\n\n{entry.Text.Trim()}\n";
        if (entry.ImageFile is { } image)
            content += $"\n![Screenshot at {entry.TimeLabel}]({image})\n";
        if (entry.AttachmentFile is { } file)
            content += $"\n[Open attachment]({file})\n";
        AppPaths.RequireWritable(path);
        // Retrying a committed draft must not produce a duplicate or overwrite an edited note.
        if (File.Exists(path))
        {
            if (File.ReadAllText(path) != content) throw new IOException("This note was already saved with different text. Open the saved note before changing it.");
        }
        else AtomicWrite(path, content, overwrite: false);
        return path;
    }

    public static SessionCapture SaveScreenshot(string directory, BitmapSource image, TimeSpan? offset)
    {
        AppPaths.RequireWritable(directory);
        var entry = SessionCapture.Create("", offset);
        var stamp = offset is null ? "after-recording" : entry.TimeLabel.Replace(':', '-');
        var filename = $"screenshot-{stamp}-{entry.Id}.png";
        entry = entry with { ImageFile = filename, Text = $"Screenshot at {entry.TimeLabel}" };
        var path = Path.Combine(directory, filename);
        var temporary = path + ".tmp";
        try
        {
            var encoder = new PngBitmapEncoder();
            encoder.Frames.Add(BitmapFrame.Create(image));
            using (var stream = new FileStream(temporary, FileMode.CreateNew, FileAccess.Write, FileShare.None))
            {
                encoder.Save(stream);
                stream.Flush(flushToDisk: true);
            }
            File.Move(temporary, path);
            SaveNote(directory, entry);
            return entry;
        }
        catch
        {
            // A failed capture must not look like a successfully saved entry.
            if (!File.Exists(Path.Combine(directory, $"personal-note-{entry.Id}.md"))) File.Delete(path);
            throw;
        }
        finally { File.Delete(temporary); }
    }

    public static async Task<SessionCapture> SaveAttachmentAsync(string directory, string source, TimeSpan? offset)
    {
        AppPaths.RequireWritable(directory);
        var extension = Path.GetExtension(source).ToLowerInvariant();
        if (!AttachmentTypes.Contains(extension) || AppPaths.HasLink(source))
            throw new InvalidDataException("Select a local document, spreadsheet, presentation, image or text file.");
        var entry = SessionCapture.Create(Path.GetFileName(source), offset);
        var filename = $"attachment-{entry.Id}{extension}";
        entry = entry with { AttachmentFile = filename };
        var target = Path.Combine(directory, filename);
        var temporary = target + ".tmp";
        try
        {
            await using (var input = new FileStream(source, FileMode.Open, FileAccess.Read, FileShare.Read, 81920, true))
            await using (var output = new FileStream(temporary, FileMode.CreateNew, FileAccess.Write, FileShare.None, 81920, true))
                await input.CopyToAsync(output).ConfigureAwait(false);
            File.Move(temporary, target);
            try { SaveNote(directory, entry); }
            catch { File.Delete(target); throw; }
            return entry;
        }
        finally { File.Delete(temporary); }
    }

    public static string BuildNotebook(string directory)
    {
        var builder = new StringBuilder("# Personal notes & screenshots\n\nTimes refer to the recording timeline.\n\n");
        foreach (var transcript in Directory.EnumerateFiles(directory, "transcription*.md"))
            builder.AppendLine($"[Open {Path.GetFileNameWithoutExtension(transcript)}]({Uri.EscapeDataString(Path.GetFileName(transcript))})\n");
        foreach (var entry in Load(directory))
        {
            builder.AppendLine($"## {entry.TimeLabel} · {entry.Kind}");
            builder.AppendLine($"\nCreated: {entry.CreatedAt:yyyy-MM-dd HH:mm:ss zzz}\n");
            builder.AppendLine(entry.Text);
            if (entry.AttachmentFile is { } file) builder.AppendLine($"\n[Open attachment]({file})");
            if (entry.ImageFile is { } image) builder.AppendLine($"\n![Screenshot]({image})");
            builder.AppendLine();
        }
        if (LoadDraft(directory) is { Text.Length: > 0 } draft)
            builder.AppendLine($"## Draft · {draft.TimeLabel}\n\n{draft.Text}\n");
        return builder.ToString();
    }

    public static string ExportNotebook(string directory)
    {
        var path = Path.Combine(directory, "personal-notes.md");
        AtomicWrite(path, BuildNotebook(directory), overwrite: true);
        return path;
    }

    private static SessionCapture ReadCapture(string path)
    {
        var content = File.ReadAllText(path).Replace("\r\n", "\n");
        var end = content.IndexOf(" -->\n", StringComparison.Ordinal);
        if (!content.StartsWith(MetadataPrefix, StringComparison.Ordinal) || end < 0)
            throw new InvalidDataException($"Cannot read {Path.GetFileName(path)}. The original file has been preserved.");
        var entry = JsonSerializer.Deserialize<SessionCapture>(content[MetadataPrefix.Length..end])
            ?? throw new InvalidDataException($"Invalid capture: {Path.GetFileName(path)}");
        Validate(entry);
        var body = content[(end + 5)..].Trim();
        var heading = $"# {entry.TimeLabel}\n\n";
        if (body.StartsWith(heading, StringComparison.Ordinal)) body = body[heading.Length..];
        if (entry.ImageFile is { } image)
            body = body.Replace($"![Screenshot at {entry.TimeLabel}]({image})", "").Trim();
        if (entry.AttachmentFile is { } file)
            body = body.Replace($"[Open attachment]({file})", "").Trim();
        return entry with { Text = body };
    }

    private static void Validate(SessionCapture entry)
    {
        if (entry.Text is null || !Guid.TryParseExact(entry.Id, "N", out _) || entry.OffsetSeconds is { } offset && (!double.IsFinite(offset) || offset < 0 || offset >= TimeSpan.MaxValue.TotalSeconds))
            throw new InvalidDataException("Invalid capture metadata. The original file has been preserved.");
        if (entry.ImageFile is { } image && (Path.GetFileName(image) != image || !image.StartsWith("screenshot-", StringComparison.Ordinal) || !image.EndsWith(".png", StringComparison.Ordinal)))
            throw new InvalidDataException("Invalid screenshot filename.");
        if (entry.AttachmentFile is { } attachment &&
            (!AttachmentTypes.Contains(Path.GetExtension(attachment)) ||
             attachment != $"attachment-{entry.Id}{Path.GetExtension(attachment)}" || entry.ImageFile is not null))
            throw new InvalidDataException("Invalid attachment filename.");
    }

    private static void AtomicWrite(string path, string content, bool overwrite)
    {
        AppPaths.RequireWritable(path);
        // Never recreate an old folder after a background job has renamed it.
        if (!Directory.Exists(Path.GetDirectoryName(path))) throw new DirectoryNotFoundException("The recording folder is no longer available.");
        var temporary = path + $".{Guid.NewGuid():N}.tmp";
        try
        {
            using (var stream = new FileStream(temporary, FileMode.CreateNew, FileAccess.Write, FileShare.None))
            {
                var bytes = Utf8.GetBytes(content);
                stream.Write(bytes);
                stream.Flush(flushToDisk: true);
            }
            File.Move(temporary, path, overwrite);
        }
        finally { File.Delete(temporary); }
    }

    public static int FindTranscriptPosition(string text, double seconds)
    {
        // Local/cloud turn labels may be bracketed and use MM:SS or HH:MM:SS.
        var best = -1;
        var bestTime = double.NegativeInfinity;
        foreach (Match match in Regex.Matches(text, @"(?m)^[ \t]*\[?(?<time>\d{1,4}:\d{2}(?::\d{2})?)(?:\.\d+)?(?=[ \t]*[-–\]])"))
        {
            var parts = match.Groups["time"].Value.Split(':').Select(part => double.Parse(part, CultureInfo.InvariantCulture)).ToArray();
            var time = parts.Length == 3 ? parts[0] * 3600 + parts[1] * 60 + parts[2] : parts[0] * 60 + parts[1];
            if (time <= seconds && time >= bestTime) { best = match.Index; bestTime = time; }
        }
        return best;
    }
}
