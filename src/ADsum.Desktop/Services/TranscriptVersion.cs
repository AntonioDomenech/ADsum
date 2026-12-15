namespace ADsum.Desktop.Services;

public sealed record TranscriptVersion(
    string ModelId,
    string ModelName,
    string Path,
    DateTime LastWriteTime)
{
    public string DisplayName
    {
        get
        {
            var file = System.IO.Path.GetFileNameWithoutExtension(Path);
            var position = file.LastIndexOf("-rev-", StringComparison.OrdinalIgnoreCase);
            var suffix = position >= 0 && int.TryParse(file.AsSpan(position + 5), out var revision) && revision > 1
                ? $" · v{revision}" : "";
            return $"{ModelName}{suffix} - {LastWriteTime:yyyy-MM-dd HH:mm}";
        }
    }

    public override string ToString() => DisplayName;
}
