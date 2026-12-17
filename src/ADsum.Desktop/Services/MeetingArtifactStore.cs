using System.IO;
using System.Text;

namespace ADsum.Desktop.Services;

public static class MeetingArtifactStore
{
    public const string RecordingFileName = "recording.wav";
    internal const string WarningFileName = "adsum-capture-warning.txt";
    public const string LegacyTranscriptFileName = "transcription.md";
    public const string LegacyMinutesFileName = "meeting-minutes.md";
    public const string LiveDraftFileName = "transcription-live-draft.md";
    private const int MaxSlugLength = 80;

    internal static void TryRecordWarning(string directory, string warning)
    {
        try
        {
            var path = Path.Combine(directory, WarningFileName);
            AppPaths.RequireWritable(path);
            using var stream = new FileStream(path, FileMode.CreateNew, FileAccess.Write);
            stream.Write(Encoding.UTF8.GetBytes(warning + Environment.NewLine));
        }
        // The on-screen warning still applies. Do not lose audio if this note fails.
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { }
    }

    // Keep provenance in the Markdown file. The library already shows the
    // title, date and model, so open the preview at the first spoken words.
    internal static string TranscriptBody(string markdown)
    {
        if (!markdown.StartsWith("# Live transcript — ", StringComparison.Ordinal) &&
            !markdown.StartsWith("# Speaker Transcript - ", StringComparison.Ordinal))
        {
            return markdown;
        }
        const string marker = "\n## Transcript";
        var start = markdown.IndexOf(marker, StringComparison.Ordinal);
        if (start < 0) return markdown;
        var body = markdown[(start + marker.Length)..].Trim();
        return markdown.AsSpan(0, start).Contains("\nPartial draft.", StringComparison.Ordinal)
            ? $"Partial draft. Some speech may be missing.{Environment.NewLine}{Environment.NewLine}{body}"
            : body;
    }

    internal static RecordingResult SaveLiveDraft(RecordingResult result, LiveDraft draft)
    {
        AppPaths.RequireWritable(result.SessionDirectory);
        var text = draft.ToText(includeTiming: true);
        if (string.IsNullOrWhiteSpace(text))
        {
            return result;
        }

        // Make the words durable immediately. The naming job runs after capture
        // is released, independently of the full transcription.
        var header = new StringBuilder()
            .AppendLine($"# Live transcript — {result.Name}")
            .AppendLine()
            .AppendLine($"Recorded: {result.StartedAt:yyyy-MM-dd HH:mm}")
            .AppendLine($"Transcription model: {draft.Model}")
            .AppendLine("Source: live microphone and system audio. Times are approximate. No speaker labels.")
            .AppendLine(draft.IsPartial
                ? "Partial draft. Some speech may be missing. Check the saved recording."
                : "Live draft. Use Diarize only to add speaker labels to these words.")
            .AppendLine().AppendLine("## Transcript").AppendLine();
        var path = Path.Combine(result.SessionDirectory, LiveDraftFileName);
        path = MeetingTextFile.SaveVersion(path, header.AppendLine(text).ToString());
        return result with { TranscriptPath = path, LiveDraftPath = path };
    }

    internal static RecordingResult ApplyTitle(RecordingResult result, MeetingTitle title, bool allowRename = true)
    {
        AppPaths.RequireWritable(result.SessionDirectory);
        var oldName = result.Name;
        if (allowRename)
        {
            if (oldName != title.Text) result = MoveToTopicDirectory(result, title.Text);
            result = RenameRecordingForTopic(result);
        }
        result = result with { Name = title.Text, NeedsTitle = title.Provisional };
        // A locked folder must not lose the display name. Conversely, an
        // unavailable metadata file must never cost us the actual transcript.
        try { title.Save(result.SessionDirectory); }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { }
        if (oldName != title.Text && result.LiveDraftPath is { } path &&
            string.Equals(Path.GetDirectoryName(path), result.SessionDirectory, StringComparison.OrdinalIgnoreCase))
        {
            try
            {
                AppPaths.RequireWritable(path);
                var previous = $"# Live transcript — {oldName}";
                var text = File.ReadAllText(path);
                var lineEnd = text.IndexOfAny(['\r', '\n']);
                // Only update our own unedited heading. Preserve the words,
                // timestamps, partial warning and version ordering.
                if (lineEnd == previous.Length && text.StartsWith(previous, StringComparison.Ordinal))
                {
                    var written = File.GetLastWriteTimeUtc(path);
                    MeetingTextFile.Replace(path, $"# Live transcript — {title.Text}" + text[lineEnd..], Encoding.UTF8);
                    File.SetLastWriteTimeUtc(path, written);
                }
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { }
        }
        return result;
    }

    internal static RecordingResult SaveLiveSpeakers(RecordingResult result, LabeledLiveText labeled)
    {
        if (result.LiveDraftPath is null || string.IsNullOrWhiteSpace(labeled.Text))
            throw new InvalidDataException("A saved live draft with words is required.");
        AppPaths.RequireWritable(result.SessionDirectory);
        var markdown = new StringBuilder()
            .AppendLine($"# Speaker Transcript - {result.Name}")
            .AppendLine()
            .AppendLine($"Recorded: {result.StartedAt:yyyy-MM-dd HH:mm}")
            .AppendLine($"Original words: {Path.GetFileName(result.LiveDraftPath)}")
            .AppendLine("Speakers: local Pyannote Community-1. No second transcription.")
            .AppendLine("Speaker boundaries are estimates. Check unclear passages against the audio.");
        if (labeled.Partial) markdown.AppendLine("Partial draft. Some speech may be missing.");
        markdown.AppendLine().AppendLine("## Transcript").AppendLine().AppendLine(labeled.Text);
        var filename = TranscriptFileNameForModel(result.Name, TranscriptionModelCatalog.LiveSpeakersId);
        var path = MeetingTextFile.SaveVersion(Path.Combine(result.SessionDirectory, filename), markdown.ToString());
        return result with { TranscriptPath = path };
    }

    public static RecordingResult SaveTranscript(RecordingResult result, string transcript, string? generatedTopic = null)
    {
        return SaveTranscript(
            result,
            transcript,
            TranscriptionModelCatalog.Default,
            compressedAudioPath: null,
            generalTerms: [],
            generatedTopic: generatedTopic);
    }

    public static RecordingResult SaveTranscript(
        RecordingResult result,
        string transcript,
        TranscriptionModelOption model,
        string? compressedAudioPath,
        IReadOnlyList<string> generalTerms,
        string? generatedTopic = null)
    {
        AppPaths.RequireWritable(result.SessionDirectory);
        if (!string.IsNullOrWhiteSpace(generatedTopic))
        {
            result = ApplyTitle(result, new MeetingTitle(generatedTopic.Trim()));
        }

        result = RenameRecordingForTopic(result);
        Directory.CreateDirectory(result.SessionDirectory);
        var path = Path.Combine(result.SessionDirectory, TranscriptFileNameForModel(result.Name, model.Id));
        var currentCompressedPath = Path.Combine(result.SessionDirectory, AudioCompressionService.CompressedFileName);
        var savedCompressedPath = File.Exists(currentCompressedPath)
            ? currentCompressedPath
            : compressedAudioPath;
        path = MeetingTextFile.SaveVersion(path,
            BuildTranscriptMarkdown(result, transcript, model, savedCompressedPath, generalTerms));
        return result with { TranscriptPath = path };
    }

    public static RecordingResult SaveMinutes(RecordingResult result, string minutesMarkdown)
    {
        AppPaths.RequireWritable(result.SessionDirectory);
        if (result.NeedsTitle && NeedsGeneratedTopic(result.Name) && ExtractMarkdownTitle(minutesMarkdown) is { Length: > 0 } topic)
            result = ApplyTitle(result, new MeetingTitle(topic));
        result = RenameRecordingForTopic(result);
        var path = Path.Combine(result.SessionDirectory, NotesFileNameForTopic(result.Name));
        path = MeetingTextFile.SaveVersion(path, minutesMarkdown.Trim() + Environment.NewLine);
        return result with { MinutesPath = path };
    }

    public static string TranscriptFileNameForTopic(string topic) => $"transcription-{SlugOrUntitled(topic)}.md";

    public static string TranscriptFileNameForModel(string topic, string modelId) =>
        $"transcription-{SlugOrUntitled(modelId)}-{SlugOrUntitled(topic)}.md";

    public static string NotesFileNameForTopic(string topic) => $"notes-{SlugOrUntitled(topic)}.md";

    public static string RecordingFileNameForTopic(string topic) => $"recording-{SlugOrUntitled(topic)}.wav";

    public static bool NeedsGeneratedTopic(string? topic) =>
        string.IsNullOrWhiteSpace(topic) ||
        Slugify(topic).Equals("untitled-meeting", StringComparison.OrdinalIgnoreCase);

    public static string Slugify(string value)
    {
        var normalized = value.Trim().ToLowerInvariant();
        var builder = new StringBuilder();
        var previousDash = false;
        foreach (var character in normalized)
        {
            if (char.IsLetterOrDigit(character))
            {
                builder.Append(character);
                previousDash = false;
            }
            else if (!previousDash)
            {
                builder.Append('-');
                previousDash = true;
            }
        }
        var slug = builder.ToString().Trim('-');
        if (slug.Length <= MaxSlugLength)
        {
            return slug;
        }

        return slug[..MaxSlugLength].Trim('-');
    }

    public static string UniqueDirectory(string parent, string baseName, string? currentDirectory = null)
    {
        Directory.CreateDirectory(parent);
        var candidate = Path.Combine(parent, baseName);
        if (SamePath(candidate, currentDirectory) || !Directory.Exists(candidate))
        {
            return candidate;
        }

        for (var index = 2; ; index++)
        {
            candidate = Path.Combine(parent, $"{baseName}-{index}");
            if (SamePath(candidate, currentDirectory) || !Directory.Exists(candidate))
            {
                return candidate;
            }
        }
    }

    private static RecordingResult RenameRecordingForTopic(RecordingResult result)
    {
        if (string.IsNullOrWhiteSpace(result.MixedPath) || !File.Exists(result.MixedPath))
        {
            return result;
        }

        var target = Path.Combine(result.SessionDirectory, RecordingFileNameForTopic(result.Name));
        if (SamePath(target, result.MixedPath))
        {
            return result;
        }

        if (File.Exists(target)) return result;
        AppPaths.RequireWritable(result.MixedPath);
        AppPaths.RequireWritable(target);
        try
        {
            File.Move(result.MixedPath, target);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            return result;
        }

        return result with
        {
            MixedPath = target,
            Mixed = result.Mixed with { Path = target }
        };
    }

    private static string SlugOrUntitled(string value)
    {
        var slug = Slugify(value);
        return string.IsNullOrWhiteSpace(slug) ? "untitled-meeting" : slug;
    }

    private static RecordingResult MoveToTopicDirectory(RecordingResult result, string topic)
    {
        var parent = Directory.GetParent(result.SessionDirectory)?.FullName
            ?? throw new InvalidOperationException("Recording folder has no parent directory.");
        var stamp = result.StartedAt.ToString("yyyyMMdd-HHmm");
        var slug = Slugify(topic);
        if (string.IsNullOrWhiteSpace(slug))
        {
            slug = Slugify(result.Name);
        }
        if (string.IsNullOrWhiteSpace(slug))
        {
            slug = "untitled-meeting";
        }

        var target = UniqueDirectory(parent, $"{stamp}-{slug}", result.SessionDirectory);
        if (SamePath(target, result.SessionDirectory))
        {
            return result with { Name = topic };
        }

        try
        {
            Directory.Move(result.SessionDirectory, target);
        }
        catch (IOException)
        {
            return result with { Name = topic };
        }
        catch (UnauthorizedAccessException)
        {
            return result with { Name = topic };
        }

        return result with
        {
            Name = topic,
            SessionDirectory = target,
            MicrophonePath = Repath(result.MicrophonePath, result.SessionDirectory, target),
            SystemPath = Repath(result.SystemPath, result.SessionDirectory, target),
            MixedPath = Repath(result.MixedPath, result.SessionDirectory, target),
            TranscriptPath = Repath(result.TranscriptPath, result.SessionDirectory, target),
            LiveDraftPath = Repath(result.LiveDraftPath, result.SessionDirectory, target),
            CompressedPath = Repath(result.CompressedPath, result.SessionDirectory, target),
            MinutesPath = Repath(result.MinutesPath, result.SessionDirectory, target),
            Microphone = Repath(result.Microphone, result.SessionDirectory, target),
            System = Repath(result.System, result.SessionDirectory, target),
            Mixed = Repath(result.Mixed, result.SessionDirectory, target)
        };
    }

    private static string BuildTranscriptMarkdown(
        RecordingResult result,
        string transcript,
        TranscriptionModelOption model,
        string? compressedAudioPath,
        IReadOnlyList<string> generalTerms)
    {
        var builder = new StringBuilder();
        builder.AppendLine($"# Speaker Transcript - {result.Name}");
        builder.AppendLine();
        builder.AppendLine($"Recorded: {result.StartedAt:yyyy-MM-dd HH:mm}");
        builder.AppendLine($"Duration: {result.Duration.TotalMinutes:F1} minutes");
        builder.AppendLine($"Transcription model: {model.DisplayName} ({model.Id})");
        builder.AppendLine($"Speaker diarization: {(model.IncludesSpeakerDiarization ? "included" : "not available in this model")}");
        if (model.Id == TranscriptionModelCatalog.HybridId)
        {
            builder.AppendLine("Transcription pipeline: GPT Transcribe wording checked against local Whisper + Pyannote turns");
            builder.AppendLine("Speaker and timestamp source: local Whisper + Pyannote");
        }
        if (model.Id == TranscriptionModelCatalog.GptTranscribeId)
        {
            builder.AppendLine(
                "Transcription pipeline: GPT Transcribe wording aligned to GPT-4o Transcribe Diarize speaker segments");
            builder.AppendLine("Authoritative wording: GPT Transcribe");
            builder.AppendLine("Speaker and timestamp source: GPT-4o Transcribe Diarize");
        }
        builder.AppendLine($"Transcription audio: {(string.IsNullOrWhiteSpace(compressedAudioPath) ? "compressed MP3" : Path.GetFileName(compressedAudioPath))}");
        if (generalTerms.Count > 0)
        {
            builder.AppendLine(model.SupportsGeneralTerms
                ? $"General terms applied: {string.Join(", ", generalTerms)}"
                : "General terms applied: model API does not support vocabulary hints");
        }
        builder.AppendLine($"Created: {DateTime.Now:yyyy-MM-dd HH:mm:ss}");
        builder.AppendLine();
        builder.AppendLine("## Transcript");
        builder.AppendLine();
        builder.AppendLine(transcript.Trim());
        builder.AppendLine();
        return builder.ToString();
    }

    private static string? ExtractMarkdownTitle(string markdown)
    {
        foreach (var line in markdown.Split(new[] { "\r\n", "\n" }, StringSplitOptions.None))
        {
            var trimmed = line.Trim();
            if (trimmed.StartsWith("# ", StringComparison.Ordinal))
            {
                return trimmed[2..].Trim();
            }
        }
        return null;
    }

    private static string? Repath(string? path, string oldRoot, string newRoot)
    {
        if (string.IsNullOrWhiteSpace(path))
        {
            return path;
        }

        var relative = Path.GetRelativePath(oldRoot, path);
        return Path.Combine(newRoot, relative);
    }

    private static TrackMetrics Repath(TrackMetrics metrics, string oldRoot, string newRoot) =>
        metrics with { Path = Repath(metrics.Path, oldRoot, newRoot) };

    private static bool SamePath(string? first, string? second)
    {
        if (string.IsNullOrWhiteSpace(first) || string.IsNullOrWhiteSpace(second))
        {
            return false;
        }

        return string.Equals(
            Path.GetFullPath(first).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar),
            Path.GetFullPath(second).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar),
            StringComparison.OrdinalIgnoreCase);
    }
}
