using System.IO;

namespace ADsum.Desktop.Services;

// Each major desktop release owns its library, private runtime and settings.
// A preview must never migrate or run maintenance against an installed copy.
internal static class AppPaths
{
    internal const string ProfileName = "ADsum4";
    internal static string Profile => Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), ProfileName);
    internal static string Recordings => Path.Combine(Profile, "Recordings");
    internal static string SpeechRuntime => Path.Combine(Profile, "MossRuntime");
    internal static string Temporary => Path.Combine(Path.GetTempPath(), ProfileName);
}
