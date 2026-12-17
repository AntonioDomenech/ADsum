using System.IO;
using System.Text;

namespace ADsum.Desktop.Services;

/// <summary>Publish complete files in the same folder. A rerun never replaces a prior result.</summary>
internal static class MeetingTextFile
{
    internal static string SaveVersion(string path, string content)
    {
        AppPaths.RequireWritable(path);
        var directory = Path.GetDirectoryName(path)!;
        var stem = Path.GetFileNameWithoutExtension(path);
        var staged = Stage(directory, content, Encoding.UTF8);
        try
        {
            for (var revision = 1; ; revision++)
            {
                var target = revision == 1 ? path : Path.Combine(directory, $"{stem}-rev-{revision}.md");
                try
                {
                    File.Move(staged, target, overwrite: false);
                    return target;
                }
                catch (IOException) when (File.Exists(target))
                {
                    // Preserve even a hand-edited file with the same name.
                }
            }
        }
        finally { File.Delete(staged); }
    }

    internal static void Replace(string path, string content, Encoding? encoding = null)
    {
        AppPaths.RequireWritable(path);
        var staged = Stage(Path.GetDirectoryName(path)!, content, encoding ?? new UTF8Encoding(false));
        try { File.Move(staged, path, overwrite: true); }
        finally { File.Delete(staged); }
    }

    private static string Stage(string directory, string content, Encoding encoding)
    {
        var path = Path.Combine(directory, $".adsum-{Guid.NewGuid():N}.tmp");
        var created = false;
        try
        {
            using var stream = new FileStream(path, FileMode.CreateNew, FileAccess.Write, FileShare.None);
            created = true;
            using (var writer = new StreamWriter(stream, encoding, leaveOpen: true))
                writer.Write(content);
            stream.Flush(flushToDisk: true);
            return path;
        }
        catch
        {
            if (created) File.Delete(path);
            throw;
        }
    }
}
