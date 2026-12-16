using System.IO;
using ADsum.Desktop.Services;
using NAudio.Wave;

internal static class RecordingPauseChecks
{
    internal static void Run(string root)
    {
        var library = Path.Combine(root, "suspension");
        var directory = Directory.CreateDirectory(Path.Combine(library, "20261204-1200-audio")).FullName;
        var file = Path.Combine(directory, MeetingArtifactStore.RecordingFileName);
        var time = new ManualTime();
        using var clock = new RecordingClock(time);
        clock.Start();
        time.Advance(TimeSpan.FromSeconds(2));
        clock.Pause();
        time.Advance(TimeSpan.FromHours(2));
        time.Pulse();
        clock.Resume();
        Check(clock.Elapsed == TimeSpan.FromSeconds(2) && !clock.Interrupted, "intentional pause counted as sleep");
        clock.Dispose();
        clock.Start();
        var format = new WaveFormat(16000, 16, 1);
        var packet = new byte[format.AverageBytesPerSecond / 10];
        long offset = 0;
        using (var writer = new WaveFileWriter(file, format))
        {
            Array.Fill(packet, (byte)7);
            time.Advance(TimeSpan.FromMilliseconds(100));
            MeetingRecorder.WriteTimelineAligned(writer, packet, packet.Length, ref offset, clock.Elapsed);
            // Loopback can be quiet while ADsum is minimized. Preserve that time.
            for (var i = 0; i < 80; i++)
            {
                time.Advance(TimeSpan.FromSeconds(1));
                time.Pulse();
            }
            Check(!clock.Interrupted && clock.Elapsed.TotalMilliseconds == 80100, "lost a normal quiet stretch");
            time.Advance(TimeSpan.FromHours(4));
            Check(clock.Elapsed.TotalMilliseconds == 80100 && clock.Interrupted, "suspended time became WAV padding");
            time.Advance(TimeSpan.FromMilliseconds(100));
            Array.Fill(packet, (byte)9);
            MeetingRecorder.WriteTimelineAligned(writer, packet, packet.Length, ref offset, clock.Elapsed);
            Check(offset == 802L * packet.Length, "unexpected size after resume");
        }
        clock.Dispose();
        time.Advance(TimeSpan.FromHours(1));
        Check(clock.Elapsed.TotalMilliseconds == 80200, "clock moved after Stop");
        using (var wave = new WaveFileReader(file))
        {
            var data = new byte[checked((int)offset)];
            wave.ReadExactly(data);
            Check(wave.Length == offset && data.Take(packet.Length).All(x => x == 7) &&
                data.Skip(packet.Length).Take(800 * packet.Length).All(x => x == 0) &&
                data.TakeLast(packet.Length).All(x => x == 9), "lost or misaligned samples around sleep");
        }
        var service = new MeetingLibraryService(library);
        Check(!service.GetMeetings().Single().CaptureInterrupted, "false alarm for a normal recording");
        MeetingArtifactStore.TryRecordWarning(directory, "Interrupted");
        MeetingArtifactStore.TryRecordWarning(directory, "Must not replace the first warning");
        Check(service.GetMeetings().Single().CaptureInterrupted &&
            File.ReadAllText(Path.Combine(directory, MeetingArtifactStore.WarningFileName)).Trim() == "Interrupted",
            "library interruption marker missing or overwritten");
        Check(MeetingDeletionService.Classify(MeetingArtifactStore.WarningFileName) == MeetingFileParts.Audio &&
            MeetingDeletionService.Classify("other-warning.txt") == MeetingFileParts.None, "incorrect warning classification");
        Console.WriteLine("PASS WAV samples across a four-hour pause, 80 s of real silence, library interruption warning");
    }

    private static void Check(bool success, string message)
    {
        if (!success) throw new InvalidOperationException(message);
    }

    private sealed class ManualTime : TimeProvider
    {
        private long _ticks;
        private Action? _pulse;
        public override long TimestampFrequency => TimeSpan.TicksPerSecond;
        public override long GetTimestamp() => _ticks;
        internal void Advance(TimeSpan by) => _ticks += by.Ticks;
        internal void Pulse() => _pulse?.Invoke();
        public override ITimer CreateTimer(TimerCallback callback, object? state, TimeSpan dueTime, TimeSpan period)
        {
            Check(dueTime == TimeSpan.FromSeconds(1) && period == dueTime, "unexpected heartbeat interval");
            _pulse = () => callback(state);
            return new Timer(callback, state, Timeout.Infinite, Timeout.Infinite);
        }
    }
}
