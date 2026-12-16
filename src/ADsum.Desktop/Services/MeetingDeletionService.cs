using System.IO;

namespace ADsum.Desktop.Services;

[Flags]
public enum MeetingFileParts
{
    None = 0,
    Audio = 1,
    Transcripts = 2,
    Minutes = 4,
    PersonalNotes = 8,
    All = Audio | Transcripts | Minutes | PersonalNotes
}

public sealed record MeetingDeletionTarget(string Root, string MeetingDirectory, string Path, bool IsDirectory);

public sealed class MeetingDeletionPlan
{
    internal MeetingDeletionPlan(IEnumerable<MeetingDeletionTarget> targets)
    {
        Targets = targets.ToList().AsReadOnly();
    }

    public IReadOnlyList<MeetingDeletionTarget> Targets { get; }
}

public sealed record MeetingDeletionResult(int Moved, string? Error, bool Cancelled);

public sealed class MeetingDeletionService
{
    private readonly string _recordingsRoot;
    private readonly IReadOnlyList<string> _exportRoots;
    private readonly Action<string, bool> _recycle;

    public MeetingDeletionService(string recordingsRoot, IEnumerable<string>? exportRoots = null,
        Action<string, bool>? recycle = null)
    {
        _recordingsRoot = Normalize(recordingsRoot);
        _exportRoots = (exportRoots ?? DefaultExportRoots())
            .Select(Normalize).Where(root => !SamePath(root, _recordingsRoot))
            .Distinct(StringComparer.OrdinalIgnoreCase).ToList();
        _recycle = recycle ?? ((path, _) => WindowsRecycleBin.Move(path));
    }

    public MeetingDeletionPlan Plan(string meetingDirectory, MeetingFileParts parts,
        bool includeExportedCopies, bool deleteEverything = false)
    {
        var meeting = Normalize(meetingDirectory);
        AppPaths.RequireWritable(meeting);
        ValidateMeetingDirectory(_recordingsRoot, meeting);
        if (!Directory.Exists(meeting)) throw new DirectoryNotFoundException("This recording folder no longer exists. Refresh the Library.");
        if (!deleteEverything && (parts == MeetingFileParts.None || (parts & ~MeetingFileParts.All) != 0))
            throw new ArgumentException("Choose at least one part of the recording to delete.");

        var roots = new[] { _recordingsRoot }.Concat(includeExportedCopies ? _exportRoots : []);
        var targets = new List<MeetingDeletionTarget>();
        foreach (var root in roots)
        {
            var directory = Path.Combine(root, Path.GetFileName(meeting));
            if (!Directory.Exists(directory)) continue;
            ValidateMeetingDirectory(root, directory);
            ValidateTree(directory);
            if (deleteEverything)
            {
                targets.Add(new(root, directory, directory, true));
                continue;
            }
            // Partial deletion only selects ADsum's own, top-level artifact names.
            // Unrelated files and subfolders remain untouched.
            targets.AddRange(Directory.EnumerateFiles(directory)
                .Where(path => (Classify(Path.GetFileName(path)) & parts) != 0)
                .OrderBy(path => path, StringComparer.OrdinalIgnoreCase)
                .Select(path => new MeetingDeletionTarget(root, directory, path, false)));
        }
        return new MeetingDeletionPlan(targets);
    }

    public MeetingDeletionResult Execute(MeetingDeletionPlan plan)
    {
        if (plan.Targets.Count == 0) return new(0, null, false);
        using var gate = MeetingFileGate.Acquire(Path.GetFileName(plan.Targets[0].MeetingDirectory));
        // Preflight every destination before moving anything. Revalidate again at each move.
        foreach (var target in plan.Targets) ValidateTarget(target);
        var moved = 0;
        foreach (var target in plan.Targets)
        {
            try
            {
                ValidateTarget(target);
                if (!File.Exists(target.Path) && !Directory.Exists(target.Path)) continue;
                _recycle(target.Path, target.IsDirectory);
                if (File.Exists(target.Path) || Directory.Exists(target.Path))
                    throw new IOException("Windows did not move this item to the Recycle Bin.");
                moved++;
            }
            catch (OperationCanceledException)
            {
                return new(moved, null, true);
            }
            catch (Exception ex)
            {
                // Keep later copies when an earlier source could not be removed.
                return new(moved, $"{target.Path}\n{ex.Message}", false);
            }
        }
        return new(moved, null, false);
    }

    public static MeetingFileParts Classify(string fileName)
    {
        var name = fileName.ToLowerInvariant();
        if (name is "recording.wav" or "mixed.wav" or "microphone.wav" or "system.wav" or MeetingArtifactStore.WarningFileName ||
            name.StartsWith("recording-", StringComparison.Ordinal) &&
            (name.EndsWith(".wav", StringComparison.Ordinal) || name.EndsWith(".mp3", StringComparison.Ordinal)))
            return MeetingFileParts.Audio;
        if (name.StartsWith("transcription", StringComparison.Ordinal) && name.EndsWith(".md", StringComparison.Ordinal))
            return MeetingFileParts.Transcripts;
        if (name is "meeting-minutes.md" || name.StartsWith("notes-", StringComparison.Ordinal) && name.EndsWith(".md", StringComparison.Ordinal))
            return MeetingFileParts.Minutes;
        if (SessionCaptureStore.IsAttachmentName(name))
            return MeetingFileParts.PersonalNotes;
        if (name is "personal-notes.md" or "personal-note-draft.json" ||
            name.StartsWith("personal-note-", StringComparison.Ordinal) && name.EndsWith(".md", StringComparison.Ordinal) ||
            name.StartsWith("screenshot-", StringComparison.Ordinal) && name.EndsWith(".png", StringComparison.Ordinal))
            return MeetingFileParts.PersonalNotes;
        return MeetingFileParts.None;
    }

    private void ValidateTarget(MeetingDeletionTarget target)
    {
        if (!SamePath(target.Root, _recordingsRoot) && !_exportRoots.Any(root => SamePath(root, target.Root)))
            throw new InvalidOperationException("The delete selection is outside the recording and export folders.");
        AppPaths.RequireWritable(target.MeetingDirectory);
        ValidateMeetingDirectory(target.Root, target.MeetingDirectory);
        if (target.IsDirectory ? !SamePath(target.Path, target.MeetingDirectory) :
            !SamePath(Path.GetDirectoryName(target.Path)!, target.MeetingDirectory))
            throw new InvalidOperationException("The delete selection is outside this meeting.");
        if (Directory.Exists(target.Path)) ValidateTree(target.Path);
        else if (File.Exists(target.Path)) RejectLink(new FileInfo(target.Path));
    }

    private static void ValidateMeetingDirectory(string root, string directory)
    {
        if (!SamePath(Path.GetDirectoryName(Normalize(directory)) ?? "", root))
            throw new InvalidOperationException("Only a meeting folder directly inside the recording or export folder can be deleted.");
        // Check ancestors as well as the meeting: a junction must never expand the delete scope.
        for (var current = new DirectoryInfo(directory); current is not null; current = current.Parent)
            if (current.Exists) RejectLink(current);
    }

    private static void ValidateTree(string directory)
    {
        var pending = new Stack<DirectoryInfo>();
        pending.Push(new DirectoryInfo(directory));
        while (pending.TryPop(out var current))
        {
            RejectLink(current);
            foreach (var entry in current.EnumerateFileSystemInfos())
            {
                RejectLink(entry);
                if (entry is DirectoryInfo child) pending.Push(child);
            }
        }
    }

    private static void RejectLink(FileSystemInfo item)
    {
        // OneDrive placeholders are reparse points too; LinkTarget distinguishes actual links.
        if (item.LinkTarget is not null)
            throw new InvalidOperationException($"A linked file or folder cannot be deleted from ADsum: {item.FullName}");
    }

    private static IEnumerable<string> DefaultExportRoots()
    {
        yield return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.MyDocuments), "ADsum5 Transcripts");
        yield return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "Documents", "ADsum5 Transcripts");
        foreach (var variable in new[] { "OneDriveCommercial", "OneDriveConsumer", "OneDrive" })
            if (Environment.GetEnvironmentVariable(variable) is { Length: > 0 } oneDrive)
                yield return Path.Combine(oneDrive, "Documents", "ADsum5 Transcripts");
    }

    private static string Normalize(string path) => Path.TrimEndingDirectorySeparator(Path.GetFullPath(path));
    private static bool SamePath(string first, string second) =>
        string.Equals(Normalize(first), Normalize(second), StringComparison.OrdinalIgnoreCase);
}
