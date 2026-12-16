using System.IO;
using NAudio.Wave;

namespace ADsum.Desktop.Services;

/// <summary>
/// One preferred endpoint, one active source, one continuous WAV timeline.
/// Route changes run on the device monitor, never on a WASAPI callback.
/// </summary>
internal sealed class CaptureRoute(ICaptureEndpoints endpoints, bool microphone, string preferredId,
    Action<byte[], int> write, Action lost, Action wake, TimeProvider time) : IDisposable
{
    private readonly object _gate = new();
    private readonly Dictionary<string, long> _retry = new(StringComparer.OrdinalIgnoreCase);
    private volatile Source? _current;
    private bool _initialized;
    private bool _followDefault;
    private bool _restore;
    private string? _preferredName;
    private volatile bool _disposed;
    private volatile bool _changed;

    internal AudioDeviceInfo? Active => _current is { Failed: false } active ? active.Device : null;
    internal bool FollowsWindowsOutput => !microphone && preferredId == AudioDeviceService.FollowWindows;
    internal bool Changed => _changed;
    internal bool Cancelled => _disposed;
    internal bool NeedsRetry => Active is null || _retry.Count > 0;
    private string Kind => microphone ? "microphone" : "system audio";

    private sealed class Source(AudioDeviceInfo device, IWaveIn capture)
    {
        internal readonly AudioDeviceInfo Device = device;
        internal readonly IWaveIn Capture = capture;
        internal readonly CapturePcm Pcm = new(capture.WaveFormat);
        internal volatile bool Failed;
        internal EventHandler<StoppedEventArgs>? Stopped;
    }

    private static string Name(AudioDeviceInfo device) =>
        device.Name.EndsWith(" (default)", StringComparison.Ordinal) ? device.Name[..^10] : device.Name;

    // One writer per route. Drain an in-flight packet before swapping sources
    // and reject delayed packets and stop notifications from retired devices.
    private void Receive(object? sender, WaveInEventArgs packet)
    {
        lock (_gate)
        {
            var active = _current;
            if (active is null || active.Capture != sender || active.Failed || _disposed || packet.BytesRecorded <= 0) return;
            var (buffer, count) = active.Pcm.Convert(packet.Buffer, packet.BytesRecorded);
            if (count > 0) write(buffer, count);
        }
    }

    private void Failed(Source source)
    {
        source.Failed = true;
        if (_current != source || _disposed) return;
        wake();
    }

    internal void Reconcile(bool starting = false)
    {
        if (_disposed) return;
        var current = _current;
        if (current?.Failed == true)
        {
            if (current.Device.Id == preferredId) _restore = true;
            _retry[current.Device.Id] = time.GetTimestamp();
            Drop(current);
            current = null;
        }

        var available = endpoints.List(microphone);
        // Never substitute another connected speaker for the Windows mix.
        // During a Bluetooth transition Windows may briefly report no default.
        var automaticOutput = FollowsWindowsOutput;
        var preferred = available.FirstOrDefault(d => d.Id.Equals(preferredId, StringComparison.OrdinalIgnoreCase));
        if (!_initialized)
        {
            _initialized = true;
            _followDefault = string.IsNullOrEmpty(preferredId) || (microphone && preferred?.IsDefault == true);
            _preferredName = preferred is null ? null : Name(preferred);
        }
        // Some Bluetooth drivers assign a fresh endpoint ID on reconnection.
        // Match an exact, unique device name only, never a partial name.
        if (preferred is null && _preferredName is not null)
        {
            var matches = available.Where(d => Name(d) == _preferredName).Take(2).ToList();
            if (matches.Count == 1) preferred = matches[0];
        }
        if (preferred is null && !string.IsNullOrEmpty(preferredId)) _restore = true;
        if (current is not null && !available.Any(d => d.Id == current.Device.Id))
        {
            Drop(current);
            current = null;
        }

        var retryDelay = TimeSpan.FromMilliseconds(automaticOutput ? 350 : 2000);
        foreach (var id in _retry.Keys.ToArray())
            if (!available.Any(d => d.Id == id) || time.GetElapsedTime(_retry[id]) >= retryDelay)
                _retry.Remove(id);

        var systemDefault = available.FirstOrDefault(d => d.IsDefault);
        var target = _followDefault && !_restore ? systemDefault ?? preferred : preferred ?? systemDefault;
        Exception? error = null;
        var candidates = automaticOutput
            ? available.Where(d => d.IsDefault)
            : new[] { target, systemDefault, preferred, current?.Device }
                .OfType<AudioDeviceInfo>().Concat(available).DistinctBy(d => d.Id);
        foreach (var device in candidates)
        {
            if (_disposed) return;
            if (current?.Device.Id == device.Id) return;
            if (_retry.ContainsKey(device.Id)) continue;
            try
            {
                var next = Open(device);
                var accepted = false;
                lock (_gate)
                {
                    if (!_disposed && !next.Failed)
                    {
                        _current = next;
                        accepted = true;
                        if (!starting || (!string.IsNullOrEmpty(preferredId) && device.Id != preferredId))
                            _changed = true;
                    }
                }
                if (!accepted)
                {
                    Retire(next);
                    if (_disposed) return;
                    throw new IOException("The device stopped during connection.");
                }
                if (current is not null) Retire(current);
                return;
            }
            catch (Exception ex)
            {
                // A just-connected headset may be listed before it can open.
                // Keep an already working input and retry the headset later.
                error = ex;
                _retry[device.Id] = time.GetTimestamp();
            }
        }
        // Open the new output before retiring the old one when possible.
        // On failure show Reconnecting instead of capturing an unrelated mix.
        if (automaticOutput && current is not null) Drop(current);
        if (starting && automaticOutput && Active is null)
            throw new InvalidOperationException("Windows audio output is unavailable. Check Windows sound settings and try again.", error);
        if (starting && Active is null)
            throw new InvalidOperationException($"Could not open {Kind}. " +
                (error?.Message ?? "Connect a device and refresh."), error);
    }

    private Source Open(AudioDeviceInfo device)
    {
        var capture = endpoints.Open(microphone, device.Id);
        try
        {
            var source = new Source(device, capture);
            source.Stopped = (_, _) => Failed(source);
            capture.DataAvailable += Receive;
            capture.RecordingStopped += source.Stopped;
            capture.StartRecording();
            return source;
        }
        catch
        {
            try { capture.Dispose(); } catch { }
            throw;
        }
    }

    private void Drop(Source source)
    {
        lock (_gate) _current = null;
        _changed = true;
        lost();
        Retire(source);
    }

    private void Retire(Source source)
    {
        source.Capture.DataAvailable -= Receive;
        source.Capture.RecordingStopped -= source.Stopped;
        // Never join the capture thread under _gate. A removed device can
        // reject StopRecording, but the other route must keep running.
        try { source.Capture.StopRecording(); } catch { }
        try { source.Capture.Dispose(); } catch { }
    }

    internal void Cancel() => _disposed = true;

    public void Dispose()
    {
        Source? old;
        lock (_gate)
        {
            _disposed = true;
            old = _current;
            _current = null;
        }
        if (old is not null) Retire(old);
    }
}

internal sealed class CaptureMonitor : IDisposable
{
    private readonly ICaptureEndpoints _devices;
    private readonly AutoResetEvent _changed = new(false);
    private volatile bool _stopping;
    private Task? _watch;
    internal CaptureRoute Mic { get; }
    internal CaptureRoute Output { get; }

    internal CaptureMonitor(ICaptureEndpoints devices, string mic, string output,
        Action<byte[], int> writeMic, Action<byte[], int> writeOutput, Action micLost, Action outputLost)
    {
        _devices = devices;
        Mic = new(devices, true, mic, writeMic, micLost, Wake, TimeProvider.System);
        Output = new(devices, false, output, writeOutput, outputLost, Wake, TimeProvider.System);
    }

    internal void Start()
    {
        Mic.Reconcile(starting: true);
        // Opening a Bluetooth mic can briefly replace its playback endpoint.
        // Allow Windows to finish switching profiles before reporting failure.
        for (var attempt = 0; ; attempt++)
        {
            try
            {
                Output.Reconcile(starting: true);
                break;
            }
            catch (InvalidOperationException) when (Output.FollowsWindowsOutput && attempt < 4)
            {
                Thread.Sleep(375);
            }
        }
        _watch = Task.Factory.StartNew(Watch, CancellationToken.None,
            TaskCreationOptions.LongRunning, TaskScheduler.Default);
    }

    private void Wake()
    {
        if (_stopping) return;
        try { _changed.Set(); } catch (ObjectDisposedException) { }
    }

    private void Watch()
    {
        IDisposable? listener = null;
        try
        {
            try { listener = _devices.Watch(Wake); } catch { /* use polling */ }
            // Scan once after registering to close the startup notification race.
            while (!_stopping)
            {
                var retry = false;
                foreach (var route in new[] { Mic, Output })
                {
                    if (_stopping) return;
                    try { route.Reconcile(); }
                    catch { retry = true; } // Windows can be mid-refresh.
                    retry |= route.NeedsRetry;
                }
                // Retry a disappearing endpoint promptly. Poll occasionally
                // even with notifications, since some drivers miss events.
                _changed.WaitOne(retry ? 350 : listener is null ? 800 : 4_000);
            }
        }
        finally
        {
            try { listener?.Dispose(); } catch { }
        }
    }

    public void Dispose()
    {
        if (_stopping) return;
        _stopping = true;
        // Reject new packets immediately, even when the monitor is waiting
        // inside a driver that has not finished opening a new endpoint.
        Mic.Cancel();
        Output.Cancel();
        _changed.Set();
        try { _watch?.GetAwaiter().GetResult(); }
        finally
        {
            Mic.Dispose();
            Output.Dispose();
            _changed.Dispose();
        }
    }
}