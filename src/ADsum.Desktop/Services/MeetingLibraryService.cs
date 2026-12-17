using System.Globalization;
using System.IO;
using System.Text.RegularExpressions;
using NAudio.Wave;

namespace ADsum.Desktop.Services;

public sealed partial class MeetingLibraryService
{
    public MeetingLibraryService(string? rootDirectory = null, bool readOnly = false)
    {
        RootDirectory = rootDirectory ?? AppPaths.Recordings;
        IsReadOnly = readOnly || AppPaths.IsPrevious(RootDirectory);
    }

    public string RootDirectory { get; }
    public bool IsReadOnly { get; }

    public IReadOnlyList<MeetingLibraryItem> GetMeetings(CancellationToken cancellationToken = default)
    {
        if (!Directory.Exists(RootDirectory) || AppPaths.HasLink(RootDirectory))
        {
            return [];
        }

        var meetings = new List<MeetingLibraryItem>();
        foreach (var directory in new DirectoryInfo(RootDirectory).EnumerateDirectories())
        {
            cancellationToken.ThrowIfCancellationRequested();
            try
            {
                if ((directory.Attributes & FileAttributes.ReparsePoint) == 0 &&
                    CreateItem(directory) is { } item)
                {
                    meetings.Add(item with { IsReadOnly = IsReadOnly });
                }
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                // A folder may be renamed by a background job during refresh.
            }
        }
        return meetings.OrderByDescending(item => item.StartedAt ?? item.LastWriteTime).ToList();
    }

    private MeetingLibraryItem? CreateItem(DirectoryInfo directory)
    {
        // One directory enumeration supplies filenames and timestamps. Do not
        // open any Markdown or MP3 files while populating the meeting list.
        var (startedAt, topic) = ParseFolderName(directory.Name);
        var files = directory.GetFiles().Where(f => (f.Attributes & FileAttributes.ReparsePoint) == 0)
            .OrderByDescending(file => file.LastWriteTimeUtc).ToArray();
        var title = IsReadOnly ? null : MeetingTitle.Read(files.FirstOrDefault(file =>
            file.Name.Equals(MeetingTitle.FileName, StringComparison.OrdinalIgnoreCase)));
        string? Find(string name) =>
            files.FirstOrDefault(file => file.Name.Equals(name, StringComparison.OrdinalIgnoreCase))?.FullName;
        string? Match(string prefix, string suffix) =>
            files.FirstOrDefault(file => file.Name.StartsWith(prefix, StringComparison.OrdinalIgnoreCase) &&
                file.Name.EndsWith(suffix, StringComparison.OrdinalIgnoreCase))?.FullName;

        var recording = Find(MeetingArtifactStore.RecordingFileNameForTopic(topic))
            ?? Find(MeetingArtifactStore.RecordingFileName) ?? Find("mixed.wav") ?? Match("recording-", ".wav");
        // The newest minutes open by default. Previous revisions remain in the folder.
        var notes = Match("notes-", ".md") ?? Find(MeetingArtifactStore.LegacyMinutesFileName);
        var versions = files
            .Where(file => file.Name.StartsWith("transcription", StringComparison.OrdinalIgnoreCase) &&
                file.Extension.Equals(".md", StringComparison.OrdinalIgnoreCase))
            .Select(file =>
            {
                var model = ModelIdFromTranscriptFile(file.Name);
                return new TranscriptVersion(model, TranscriptionModelCatalog.DisplayNameFor(model),
                    file.FullName, file.LastWriteTime);
            }).ToList();
        var captures = files.Count(f => f.Name.StartsWith("personal-note-", StringComparison.OrdinalIgnoreCase)
            && f.Extension.Equals(".md", StringComparison.OrdinalIgnoreCase));
        var draft = Find("personal-note-draft.json") is not null;
        var compressed = Find(AudioCompressionService.CompressedFileName);
        var hasTracks = Find("microphone.wav") is not null || Find("system.wav") is not null;
        // The earlier app includes empty folders and interrupted recordings.
        // Leave those visible so their contents can be inspected without repair.
        if (!IsReadOnly && !hasTracks && recording is null && notes is null && versions.Count == 0 && compressed is null &&
            captures == 0 && !draft && Find("personal-notes.md") is null &&
            !files.Any(f => f.Name.StartsWith("attachment-", StringComparison.OrdinalIgnoreCase)
                || f.Name.StartsWith("screenshot-", StringComparison.OrdinalIgnoreCase)))
            return null;

        return new MeetingLibraryItem(
            title?.Text ?? topic, directory.FullName, startedAt, directory.LastWriteTime,
            recording, ReadRecordingDuration(recording), compressed,
            versions.FirstOrDefault()?.Path, notes, versions)
        {
            NeedsTitle = title?.Provisional ?? MeetingArtifactStore.NeedsGeneratedTopic(topic),
            HasUnmixedAudio = hasTracks && recording is null,
            CaptureInterrupted = Find(MeetingArtifactStore.WarningFileName) is not null,
            IsEmpty = files.Length == 0,
            PersonalCaptureCount = captures,
            HasPersonalDraft = draft
        };
    }

    private static TimeSpan? ReadRecordingDuration(string? recordingPath)
    {
        if (string.IsNullOrWhiteSpace(recordingPath))
        {
            return null;
        }

        try
        {
            using var reader = new WaveFileReader(recordingPath);
            return reader.TotalTime;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or FormatException)
        {
            return null;
        }
    }

    private static (DateTime? StartedAt, string Topic) ParseFolderName(string folderName)
    {
        var match = TimestampPrefix().Match(folderName);
        if (!match.Success)
        {
            return (null, BeautifyTopic(folderName));
        }

        var stamp = match.Groups["stamp"].Value;
        var format = stamp.Length == 15 ? "yyyyMMdd-HHmmss" : "yyyyMMdd-HHmm";
        var startedAt = DateTime.TryParseExact(
            stamp,
            format,
            CultureInfo.InvariantCulture,
            DateTimeStyles.None,
            out var parsed)
            ? parsed
            : (DateTime?)null;

        var topic = folderName[(match.Length)..].Trim('-');
        return (startedAt, BeautifyTopic(topic));
    }

    private static string BeautifyTopic(string value)
    {
        var text = value.Replace('-', ' ').Replace('_', ' ').Trim();
        if (string.IsNullOrWhiteSpace(text))
        {
            return "Untitled meeting";
        }

        return CultureInfo.CurrentCulture.TextInfo.ToTitleCase(text.ToLowerInvariant());
    }

    private static string ModelIdFromTranscriptFile(string fileName)
    {
        if (fileName.Equals(MeetingArtifactStore.LiveDraftFileName, StringComparison.OrdinalIgnoreCase) ||
            fileName.StartsWith("transcription-live-draft-rev-", StringComparison.OrdinalIgnoreCase))
        {
            return TranscriptionModelCatalog.LiveDraftId;
        }
        foreach (var model in TranscriptionModelCatalog.WithLiveDraft)
        {
            if (fileName.StartsWith($"transcription-{model.Id}-", StringComparison.OrdinalIgnoreCase))
            {
                return model.Id;
            }
        }

        return TranscriptionModelCatalog.LegacyId;
    }

    [GeneratedRegex("^(?<stamp>\\d{8}-\\d{6}|\\d{8}-\\d{4})-?")]
    private static partial Regex TimestampPrefix();
}
