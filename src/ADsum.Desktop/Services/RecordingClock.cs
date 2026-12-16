namespace ADsum.Desktop.Services;

/// <summary>
/// One timeline for both WAV tracks, live frames, the timer and personal notes.
/// A quiet output device can stop calling back for hours. The one-second tick
/// keeps that silence on the timeline even if the UI is minimized. If the
/// entire process stops running, do not pad both files with hours of silence
/// or replay those hours to the live service on resume.
/// </summary>
internal sealed class RecordingClock(TimeProvider? time = null) : IDisposable
{
    private static readonly TimeSpan TickInterval = TimeSpan.FromSeconds(1);
    private static readonly TimeSpan PauseThreshold = TimeSpan.FromSeconds(5);
    private readonly TimeProvider _time = time ?? TimeProvider.System;
    private readonly object _gate = new();
    private ITimer? _timer;
    private long _origin;
    private long _last;
    private TimeSpan _prior;
    private TimeSpan _elapsed;
    private volatile bool _interrupted;

    private volatile bool _paused;
    internal bool Paused => _paused;
    internal bool Interrupted => _interrupted;

    internal void Start()
    {
        lock (_gate)
        {
            if (_timer is not null) throw new InvalidOperationException("The recording clock is already running.");
            _elapsed = _prior = TimeSpan.Zero;
            _interrupted = _paused = false;
            _origin = _last = _time.GetTimestamp();
            _timer = _time.CreateTimer(static state => _ = ((RecordingClock)state!).Elapsed,
                this, TickInterval, TickInterval);
        }
    }

    internal TimeSpan Elapsed
    {
        get
        {
            lock (_gate)
            {
                if (_timer is null || _paused) return _elapsed;
                var now = _time.GetTimestamp();
                if (_time.GetElapsedTime(_last, now) >= PauseThreshold)
                {
                    _interrupted = true;
                    _prior = _elapsed;
                    _origin = now;
                }
                _last = now;
                return _elapsed = _prior + _time.GetElapsedTime(_origin, now);
            }
        }
    }

    internal void Pause()
    {
        lock (_gate)
        {
            _prior = Elapsed;
            _paused = true;
        }
    }

    internal void Resume()
    {
        lock (_gate)
        {
            if (!_paused) return;
            _origin = _last = _time.GetTimestamp();
            _paused = false;
        }
    }

    public void Dispose()
    {
        ITimer? timer;
        lock (_gate)
        {
            _ = Elapsed;
            timer = _timer;
            _timer = null;
        }
        timer?.Dispose();
    }
}
