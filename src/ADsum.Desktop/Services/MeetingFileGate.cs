using System.IO;
using System.Security.Cryptography;
using System.Text;

namespace ADsum.Desktop.Services;

/// <summary>Coordinates a meeting's deletion with both stages of Sync-Transcripts.ps1.</summary>
internal sealed class MeetingFileGate : IDisposable
{
    private readonly Mutex _mutex;
    private MeetingFileGate(Mutex mutex) => _mutex = mutex;

    public static MeetingFileGate Acquire(string meetingFolderName)
    {
        var hash = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(meetingFolderName.ToLowerInvariant())));
        var mutex = new Mutex(false, @"Local\ADsum5.MeetingFiles." + hash);
        try
        {
            bool acquired;
            try { acquired = mutex.WaitOne(TimeSpan.FromSeconds(15)); }
            catch (AbandonedMutexException) { acquired = true; }
            if (!acquired) throw new IOException("This meeting is still being copied. Wait a moment and try deleting it again.");
            return new MeetingFileGate(mutex);
        }
        catch { mutex.Dispose(); throw; }
    }

    public void Dispose()
    {
        _mutex.ReleaseMutex();
        _mutex.Dispose();
    }
}
