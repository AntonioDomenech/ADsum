using System.IO;

namespace ADsum.Desktop.Services;

internal static class AppPaths
{
    internal const string ProfileName = "ADsum5";
    private static string Local => Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
    internal static string Profile => Path.Combine(Local, ProfileName);
    internal static string Recordings => Path.Combine(Profile, "Recordings");
    internal static string SpeechRuntime => Path.Combine(Profile, "MossRuntime");
    internal static string Temporary => Path.Combine(Path.GetTempPath(), ProfileName);
    internal static string PreviousProfile => Path.Combine(Local, "ADsum");
    internal static string PreviousRecordings => Path.Combine(PreviousProfile, "Recordings");

    // Reuse a complete pre-existing runtime for inference only. Setup, transient
    // downloads, bytecode, checkpoints and model caches all belong to v5.
    internal static string SpeechAssets => SpeechAssetsFor(speakersOnly: false);

    internal static string SpeechAssetsFor(bool speakersOnly)
    {
        var previous = Path.Combine(PreviousProfile, "MossRuntime");
        return !File.Exists(PythonIn(SpeechRuntime)) && File.Exists(PythonIn(previous)) &&
            (speakersOnly || Directory.Exists(Path.Combine(previous, "Models", "FasterWhisper", "large-v3-turbo"))) &&
            Directory.Exists(Path.Combine(previous, "Models", "Pyannote", "speaker-diarization-community-1"))
                ? previous : SpeechRuntime;
    }

    private static string PythonIn(string root) => Path.Combine(root, ".venv", "Scripts", "python.exe");

    internal static bool IsPrevious(string path) =>
        Under(path, PreviousProfile) || Under(path, Path.Combine(Local, "ADsum4"));

    private static bool Under(string path, string folder)
    {
        var full = Path.TrimEndingDirectorySeparator(Path.GetFullPath(path));
        var root = Path.TrimEndingDirectorySeparator(Path.GetFullPath(folder));
        return full.Equals(root, StringComparison.OrdinalIgnoreCase) ||
            full.StartsWith(root + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase);
    }

    internal static bool HasLink(string path)
    {
        var full = Path.GetFullPath(path);
        if (new FileInfo(full).LinkTarget is not null) return true;
        for (var dir = new DirectoryInfo(full); dir is not null; dir = dir.Parent)
            if (dir.LinkTarget is not null) return true;
        return false;
    }

    internal static bool IsWritableMeeting(string path, string? library = null) =>
        string.Equals(Path.GetDirectoryName(Path.TrimEndingDirectorySeparator(Path.GetFullPath(path))),
            library ?? Recordings, StringComparison.OrdinalIgnoreCase) && !IsPrevious(path) && Directory.Exists(path) && !HasLink(path);

    internal static void RequireWritable(string path)
    {
        if (IsPrevious(path) || HasLink(path))
            throw new IOException("Earlier ADsum profiles and linked locations are read-only. Choose a separate folder.");
    }
}
