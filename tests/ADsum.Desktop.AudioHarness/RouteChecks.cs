using System.IO;
using System.Runtime.InteropServices;
using ADsum.Desktop.Services;
using NAudio.Wave;

internal static class RouteChecks
{
    private static void Check(bool ok, string detail)
    {
        if (!ok) throw new InvalidOperationException(detail);
    }

    private sealed class Clock : TimeProvider
    {
        public long Ticks;
        public override long GetTimestamp() => Ticks;
        public override long TimestampFrequency => 1_000;
    }

    internal sealed class Input(WaveFormat format) : IWaveIn
    {
        public bool Disposed;
        public bool FailOnStart;
        public WaveFormat WaveFormat { get; set; } = format;
        public event EventHandler<WaveInEventArgs>? DataAvailable;
        public event EventHandler<StoppedEventArgs>? RecordingStopped;
        public void StartRecording()
        {
            if (FailOnStart) throw new IOException("Bluetooth profile is still initializing");
        }
        public void StopRecording() => Disconnect();
        public void Dispose() => Disposed = true;
        public void Disconnect() => RecordingStopped?.Invoke(this, new StoppedEventArgs());
        public Action StaleStop()
        {
            var handler = RecordingStopped;
            return () => handler?.Invoke(this, new StoppedEventArgs());
        }
        public Action Packet(int milliseconds = 100)
        {
            var data = new byte[WaveFormat.SampleRate * milliseconds / 1000 * WaveFormat.BlockAlign];
            if (WaveFormat.BitsPerSample == 16)
                MemoryMarshal.Cast<byte, short>(data.AsSpan()).Fill(8192);
            else MemoryMarshal.Cast<byte, float>(data.AsSpan()).Fill(0.25f);
            var handler = DataAvailable;
            return () => handler?.Invoke(this, new WaveInEventArgs(data, data.Length));
        }
    }

    internal sealed class Endpoints : ICaptureEndpoints, IDisposable
    {
        internal static AudioDeviceInfo Headset => new("headset", "Bluetooth headset", false, null);
        internal static AudioDeviceInfo Laptop => new("laptop", "Built-in", true, null);
        internal volatile AudioDeviceInfo[] Devices = [Headset, Laptop];
        internal bool RejectHeadset;
        internal Action? Notify;
        internal Action? OnOpen;
        internal readonly List<Input> Opened = [];
        internal int OpenCount { get { lock (Opened) return Opened.Count; } }

        public IReadOnlyList<AudioDeviceInfo> List(bool microphone) => Devices;
        public IWaveIn Open(bool microphone, string id)
        {
            OnOpen?.Invoke();
            var source = new Input(id == "laptop"
                ? WaveFormat.CreateIeeeFloatWaveFormat(48_000, 2)
                : new WaveFormat(microphone ? 16_000 : 44_100, 16, microphone ? 1 : 2))
            { FailOnStart = RejectHeadset && id == "headset" };
            lock (Opened) Opened.Add(source);
            return source;
        }
        public IDisposable Watch(Action signal) { Notify = signal; return this; }
        public void Dispose() { Notify = null; }
    }

    private static void VerifyPause(string root)
    {
        var devices = new Endpoints();
        var library = Path.Combine(root, "manual-pause");
        using var recorder = new MeetingRecorder(devices, library);
        var feed = new LiveAudioFeed();
        recorder.Start("One meeting", "headset", "headset", feed);
        var directory = recorder.ActiveSessionDirectory;
        var stale = devices.Opened.Select(d => d.Packet(1000)).ToArray();
        foreach (var device in devices.Opened) device.Packet()();
        recorder.Pause();
        var frozen = recorder.Elapsed;
        Thread.Sleep(350);
        foreach (var send in stale) send();
        Check(recorder.IsPaused && recorder.Elapsed == frozen && devices.Opened.All(d => d.Disposed) &&
            recorder.MicrophoneLevel == 0 && recorder.SystemLevel == 0, "capture continued on pause");
        devices.Devices = [];
        try { recorder.Resume(); }
        catch (InvalidOperationException) { }
        Check(recorder.IsPaused && recorder.Elapsed == frozen, "failed resume lost the session");
        devices.Devices = [Endpoints.Laptop];
        recorder.Resume();
        Check(!recorder.IsPaused && recorder.ActiveSessionDirectory == directory, "resume split the recording");
        foreach (var send in stale) send();
        foreach (var device in devices.Opened.TakeLast(2)) device.Packet()();
        recorder.Pause();
        var result = recorder.Stop();
        Check(result.SessionDirectory == directory && Directory.GetDirectories(library).Length == 1 &&
            result.Mixed.Duration.TotalMilliseconds is >= 199 and < 300 && result.Microphone.Peak > 0 &&
            result.System.Peak > 0 && recorder.SavedWarning is null, "paused samples entered the saved file");
        var frames = 0;
        while (feed.Frames.WaitToReadAsync().AsTask().WaitAsync(TimeSpan.FromSeconds(3)).GetAwaiter().GetResult())
            while (feed.Frames.TryRead(out _)) frames++;
        Check(frames is >= 4 and <= 6 && !feed.HasGaps, "break leaked into live audio");
        Console.WriteLine("PASS pause, failed resume, device change, stale packets, Stop while paused, one WAV and live feed");
    }

    private static void VerifySession(string root)
    {
        var devices = new Endpoints();
        var library = Path.Combine(root, "handoff");
        using var recording = new MeetingRecorder(devices, library);
        var feed = new LiveAudioFeed();
        recording.Start("Switch test", "headset", "headset", feed);
        Check(SpinWait.SpinUntil(() => devices.Notify != null, 2_000), "monitor startup");
        var directory = recording.ActiveSessionDirectory;
        for (var i = 0; i < 3; i++)
        {
            var id = i == 1 ? "laptop" : "headset";
            devices.Devices = i == 1 ? [Endpoints.Laptop] : [Endpoints.Laptop, Endpoints.Headset];
            devices.Notify!();
            Check(SpinWait.SpinUntil(() => recording.ActiveMicrophone?.Id == id &&
                recording.ActiveOutput?.Id == id, 2_000), "incorrect active endpoint in the recorder");
            Check(recording.ActiveSessionDirectory == directory && recording.IsRecording,
                "device change split the meeting");
            Input[] active;
            lock (devices.Opened) active = devices.Opened.TakeLast(2).ToArray();
            foreach (var source in active) source.Packet()();
        }
        var result = recording.Stop();
        Check(!recording.IsRecording && Directory.GetDirectories(library).Length == 1 &&
            result.SessionDirectory == directory && result.Mixed.Peak > 0 && result.Mixed.Duration.TotalSeconds > .29 &&
            result.System.Peak > 0 && result.Microphone.Peak > 0 &&
            new MeetingLibraryService(library).GetMeetings().Single().CaptureInterrupted, "incomplete mix after handoff");
        var audible = 0;
        while (feed.Frames.WaitToReadAsync().AsTask().WaitAsync(TimeSpan.FromSeconds(3)).GetAwaiter().GetResult())
            while (feed.Frames.TryRead(out var frame))
                if (frame.Pcm.Any(b => b != 0)) audible++;
        Check(feed.HasGaps && audible >= 6, "caption feed lost a route or missed the gap flag");
    }

    // Opt-in hardware check. No mic, playback, files or network.
    internal static void CheckWindowsOutput()
    {
        var devices = new CaptureEndpoints();
        var selection = AudioDeviceService.OutputChoices(devices.List(false)).Single(d => d.IsDefault);
        using var route = new CaptureRoute(devices, false, selection.Id,
            (_, _) => { }, () => { }, () => { }, TimeProvider.System);
        route.Reconcile(true);
        Thread.Sleep(500);
        using var output = new AudioDeviceService().GetRenderDevice(AudioDeviceService.FollowWindows);
        Check(route.Active?.Id == output.ID, "loopback does not match the current Windows output");
        Console.WriteLine($"PASS Windows loopback opened on {output.FriendlyName}");
    }

    private static void VerifyWindowsOutput(string root)
    {
        var devices = new Endpoints();
        var selection = AudioDeviceService.OutputChoices(devices.Devices).Single(d => d.IsDefault);
        var starting = new Endpoints { Devices = [Endpoints.Headset with { IsDefault = true }], RejectHeadset = true };
        var opens = 0;
        starting.OnOpen = () => starting.RejectHeadset = ++opens == 2; // mic opens, first loopback fails
        using (var monitor = new CaptureMonitor(starting, "headset", selection.Id, (_, _) => { },
            (_, _) => { }, () => { }, () => { }))
        {
            monitor.Start();
            Check(monitor.Output.Active?.Id == "headset" && opens == 3, "failed to retry Bluetooth startup");
        }
        var speakers = Endpoints.Laptop with { IsDefault = false };
        var headphones = Endpoints.Headset with { IsDefault = true };
        var display = new AudioDeviceInfo("display", "HDMI", true, null);
        // ADsum opened on speakers, but Windows switched before Record.
        devices.Devices = [speakers, headphones];
        using var recording = new MeetingRecorder(devices, Path.Combine(root, "automatic"));
        var feed = new LiveAudioFeed();
        recording.Start("Automatic", "laptop", selection.Id, feed);
        Check(recording.ActiveOutput?.Id == "headset", "captured the startup snapshot");
        Check(SpinWait.SpinUntil(() => devices.Notify != null, 2000), "no output notifications");
        var directory = recording.ActiveSessionDirectory;
        void Switch(string? expected, params AudioDeviceInfo[] available)
        {
            devices.Devices = available;
            devices.Notify!();
            Check(SpinWait.SpinUntil(() => recording.ActiveOutput?.Id == expected, 2000),
                $"wrong Windows output, expected {expected}");
            Check(recording.ActiveMicrophone?.Id == "laptop" && recording.ActiveSessionDirectory == directory,
                "output change disturbed microphone or meeting");
            if (expected is not null)
            {
                Input output;
                lock (devices.Opened) output = devices.Opened.Last();
                output.Packet()();
            }
        }
        Switch("headset", speakers, headphones);
        Switch("display", speakers, Endpoints.Headset, display);
        Switch("laptop", Endpoints.Laptop); // disconnect headphones
        var opened = devices.OpenCount;
        Switch("laptop", Endpoints.Headset, Endpoints.Laptop);
        Check(devices.OpenCount == opened, "reconnecting headphones stole the Windows output");
        Switch(null, speakers, Endpoints.Headset);
        Check(recording.CaptureWarning?.Contains("output") == true, "missing default went unnoticed");
        Switch("headset", speakers, headphones);
        Switch("laptop", Endpoints.Laptop, Endpoints.Headset);
        var result = recording.Stop();
        Check(result.System.Peak > 0 && result.Mixed.Duration.TotalMilliseconds >= 590 &&
            result.SessionDirectory == directory, "automatic output lost recorded audio");
        var audible = 0;
        while (feed.Frames.WaitToReadAsync().AsTask().WaitAsync(TimeSpan.FromSeconds(3)).GetAwaiter().GetResult())
            while (feed.Frames.TryRead(out var frame))
                if (frame.Pcm.Any(b => b != 0)) audible++;
        Check(audible > 0 && feed.HasGaps, "automatic output missing from captions");

        var clock = new Clock();
        using var manual = new CaptureRoute(devices, false, "laptop", (_, _) => { }, () => { }, () => { }, clock);
        manual.Reconcile(true);
        using var automatic = new CaptureRoute(devices, false, selection.Id, (_, _) => { }, () => { }, () => { }, clock);
        automatic.Reconcile(true);
        devices.Devices = [speakers, headphones];
        devices.RejectHeadset = true;
        automatic.Reconcile();
        Check(automatic.Active is null && automatic.NeedsRetry, "wrong mix during Bluetooth startup");
        devices.RejectHeadset = false;
        clock.Ticks += 400;
        automatic.Reconcile();
        manual.Reconcile();
        Check(automatic.Active?.Id == "headset" && manual.Active?.Id == "laptop", "manual and automatic outputs confused");
        Console.WriteLine("PASS Windows output at Record, HDMI, disconnect, reconnect, delayed readiness, manual override and live feed");
    }

    private static void VerifyStopDuringHandoff()
    {
        var devices = new Endpoints();
        long samples = 0;
        using var monitor = new CaptureMonitor(devices, "headset", "headset",
            (_, n) => Interlocked.Add(ref samples, n), (_, _) => { }, () => { }, () => { });
        monitor.Start();
        Check(SpinWait.SpinUntil(() => devices.Notify != null, 2_000), "notification startup");
        using var entering = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        devices.OnOpen = () => { entering.Set(); release.Wait(TimeSpan.FromSeconds(3)); };
        devices.Devices = [Endpoints.Laptop];
        devices.Notify!();
        Check(entering.Wait(2_000), "no in-flight replacement");
        var stopping = Task.Run(monitor.Dispose);
        Check(SpinWait.SpinUntil(() => monitor.Mic.Cancelled, 2_000), "Stop did not cancel reconnect");
        release.Set();
        Check(stopping.Wait(2_000) && devices.Opened.All(d => d.Disposed) && devices.OpenCount == 3 &&
            monitor.Mic.Active is null && monitor.Output.Active is null && samples == 0,
            "a late reconnect survived Stop");
    }

    internal static void Run(string root)
    {
        foreach (var microphone in new[] { true, false })
        {
            var clock = new Clock();
            var endpoints = new Endpoints();
            var path = Path.Combine(root, microphone ? "test-mic.wav" : "test-output.wav");
            var gaps = 0;
            long bytes = 0;
            var tick = 0;
            using (var file = new WaveFileWriter(path, CapturePcm.Format))
            using (var route = new CaptureRoute(endpoints, microphone, "headset",
                (buffer, count) => MeetingRecorder.WriteTimelineAligned(file, buffer, count, ref bytes,
                    TimeSpan.FromMilliseconds(tick)), () => ++gaps, () => { }, clock))
            {
                route.Reconcile(true);
                var first = endpoints.Opened.Single();
                tick = 100;
                first.Packet()();
                var stalePacket = first.Packet();
                var staleStop = first.StaleStop();
                endpoints.Devices = [Endpoints.Laptop];
                if (microphone) first.Disconnect(); // loopback is removed without a callback
                route.Reconcile();
                Check(route.Active?.Id == "laptop" && first.Disposed, "no automatic fallback");
                var builtIn = endpoints.Opened.Last();
                tick = 300;
                stalePacket();
                staleStop();
                builtIn.Packet()();
                endpoints.Devices = [Endpoints.Headset, Endpoints.Laptop];
                endpoints.RejectHeadset = true;
                route.Reconcile();
                Check(route.Active?.Id == "laptop" && !builtIn.Disposed && endpoints.Opened.Last().Disposed,
                    "an unready headset displaced a working device");
                endpoints.RejectHeadset = false;
                for (var i = 0; i < 10; ++i) route.Reconcile();
                Check(endpoints.Opened.Count == 3, "rapid reconnect retry");
                clock.Ticks += 2200;
                route.Reconcile();
                Check(route.Active?.Id == "headset" && builtIn.Disposed && gaps == 1, "failed to restore headset");
                tick = 400;
                endpoints.Opened.Last().Packet()();
                endpoints.Devices = [];
                route.Reconcile();
                Check(route.Active is null && gaps == 2, "missing endpoints");
                endpoints.Devices = [Endpoints.Laptop, Endpoints.Headset with { Id = "repaired" }];
                route.Reconcile();
                Check(route.Active?.Id == "repaired", "did not recognize the reconnected endpoint");
                tick = 600;
                endpoints.Opened.Last().Packet()();
            }
            Check(endpoints.Opened.All(i => i.Disposed), "leaked capture handle");
            using var reader = new AudioFileReader(path);
            Check(Math.Abs(reader.TotalTime.TotalMilliseconds - 600) < 1, "time drift on audio format change");
            var samples = new float[CapturePcm.Rate];
            reader.Read(samples, 0, samples.Length);
            foreach (var ms in new[] { 50, 250, 350, 550 })
                Check(Math.Abs(samples[ms * 48] - 0.25f) < 0.002, "lost, duplicated or misread a packet");
            foreach (var ms in new[] { 150, 450 })
                Check(samples[ms * 48] == 0f, "a gap shifted the recording or received a retired packet");
        }

        var windows = new Endpoints();
        using (var route = new CaptureRoute(windows, true, "laptop", (_, _) => { }, () => { }, () => { }, TimeProvider.System))
        {
            route.Reconcile(true);
            windows.Devices = [Endpoints.Laptop with { IsDefault = false }, Endpoints.Headset with { IsDefault = true }];
            route.Reconcile();
            Check(route.Active?.Id == "headset", "did not follow the default microphone");
        }
        var events = new Endpoints();
        var monitor = new CaptureMonitor(events, "headset", "headset", (_, _) => { }, (_, _) => { }, () => { }, () => { });
        monitor.Start();
        Check(SpinWait.SpinUntil(() => events.Notify != null, 2_000), "monitor did not start");
        var wake = events.Notify!;
        for (var i = 0; i < 16; ++i)
        {
            var unplugged = i % 2 == 0;
            events.Devices = unplugged ? [Endpoints.Laptop] : [Endpoints.Headset, Endpoints.Laptop];
            var expected = unplugged ? "laptop" : "headset";
            wake();
            Check(SpinWait.SpinUntil(() => monitor.Mic.Active?.Id == expected &&
                monitor.Output.Active?.Id == expected, 2_000), "monitor did not follow Windows change");
        }
        monitor.Dispose();
        var count = events.OpenCount;
        wake();
        Check(events.OpenCount == count && events.Opened.All(e => e.Disposed) && events.Notify is null,
            "a stopped session reopened or retained a device");
        VerifyWindowsOutput(root);
        VerifyPause(root);
        VerifySession(root);
        VerifyStopDuringHandoff();
        Console.WriteLine("PASS routes: headset, laptop, format changes, gaps, stale events, delayed readiness, reconnect and stop");
    }
}