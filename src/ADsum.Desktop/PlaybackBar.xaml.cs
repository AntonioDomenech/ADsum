using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Threading;
using NAudio.Wave;
using ADsum.Desktop.Services;

namespace ADsum.Desktop;

/// <summary>Created only on a play request. No audio, files or timers at startup.</summary>
public partial class PlaybackBar : UserControl
{
    private readonly DispatcherTimer _tick = new() { Interval = TimeSpan.FromMilliseconds(250) };
    private AudioFileReader? _reader;
    private WaveOutEvent? _output;
    private bool _updating;
    internal string? FilePath { get; private set; }
    internal event Action? Closed;
    internal event Action<double>? TimeChanged;
    internal event Action<string>? OpenExternal;
    internal event Action<string>? Failed;

    public PlaybackBar()
    {
        InitializeComponent();
        _tick.Tick += (_, _) => RefreshPosition();
    }

    internal void Play(string path, TimeSpan? at)
    {
        if (FilePath is not null && !string.Equals(FilePath, path, StringComparison.OrdinalIgnoreCase))
            Stop();
        try
        {
            if (_output is null)
            {
                if (!File.Exists(path) || AppPaths.HasLink(path) ||
                    Path.GetExtension(path).ToLowerInvariant() is not (".wav" or ".mp3"))
                    throw new IOException("This recording is unavailable. Refresh the library.");
                _reader = new AudioFileReader(path);
                if (_reader.TotalTime <= TimeSpan.Zero) throw new InvalidDataException("This recording is empty.");
                var output = _output = new WaveOutEvent { DesiredLatency = 150, NumberOfBuffers = 3 };
                output.Init(_reader);
                output.PlaybackStopped += (_, e) => Dispatcher.InvokeAsync(() =>
                {
                    if (_output != output || output.PlaybackState != PlaybackState.Stopped) return;
                    if (e.Exception is not null) { ReportFailure(e.Exception); return; }
                    _tick.Stop();
                    ShowPosition(Position.Maximum);
                    UpdateAction();
                });
                FilePath = path;
                _updating = true;
                try
                {
                    EndTime.Text = Clock(_reader.TotalTime.TotalSeconds);
                    Position.Maximum = _reader.TotalTime.TotalSeconds;
                    Position.Value = 0;
                }
                finally { _updating = false; }
            }
            else if (at is null && _output.PlaybackState == PlaybackState.Playing)
            {
                _output.Pause();
                _tick.Stop();
                RefreshPosition();
                UpdateAction();
                return;
            }
            if (at.HasValue) Seek(at.Value.TotalSeconds);
            else if (Position.Value >= Position.Maximum) Seek(0);
            _output.Play();
            _tick.Start();
            RefreshPosition();
            UpdateAction();
        }
        catch (Exception ex) { ReportFailure(ex); }
    }

    private static string Clock(double seconds) => seconds >= 3600
        ? $"{(int)seconds / 3600}:{(int)seconds / 60 % 60:00}:{(int)seconds % 60:00}"
        : $"{(int)seconds / 60}:{(int)seconds % 60:00}";

    private void UpdateAction()
    {
        var running = _output?.PlaybackState == PlaybackState.Playing;
        TransportIcon.Data = (Geometry)FindResource(running ? "PauseIcon" : "PlayIcon");
        Toggle.ToolTip = running ? "Pause" : "Play";
    }

    private void Seek(double seconds)
    {
        if (_reader is null) return;
        var target = Math.Clamp(seconds, 0, Position.Maximum);
        _reader.CurrentTime = TimeSpan.FromSeconds(target);
        ShowPosition(target);
    }

    private void RefreshPosition()
    {
        if (_reader is null || Position.IsMouseCaptureWithin) return;
        try { ShowPosition(_reader.CurrentTime.TotalSeconds); }
        catch (Exception ex) { ReportFailure(ex); }
    }

    private void ShowPosition(double seconds)
    {
        _updating = true;
        try
        {
            Position.Value = seconds;
            CurrentTime.Text = Clock(Position.Value);
            TimeChanged?.Invoke(Position.Value);
        }
        finally { _updating = false; }
    }

    private void Position_Changed(object sender, RoutedPropertyChangedEventArgs<double> e)
    {
        if (_updating || _reader is null) return;
        try { Seek(e.NewValue); }
        catch (Exception ex) { ReportFailure(ex); }
    }

    private void Toggle_Click(object sender, RoutedEventArgs e)
    {
        if (FilePath is { } path) Play(path, null);
    }

    private void OpenExternal_Click(object sender, RoutedEventArgs e)
    {
        var path = FilePath;
        Close_Click(sender, e);
        if (path is not null) OpenExternal?.Invoke(path);
    }

    private void Close_Click(object sender, RoutedEventArgs e)
    {
        Stop();
        Closed?.Invoke();
    }

    private void ReportFailure(Exception ex)
    {
        Stop();
        Closed?.Invoke();
        Failed?.Invoke(ex.Message);
    }

    internal void Stop()
    {
        _tick.Stop();
        FilePath = null;
        var audio = _output;
        _output = null;
        try { audio?.Dispose(); }
        catch (Exception) { /* An output device may already have disconnected. */ }
        finally
        {
            _reader?.Dispose();
            _reader = null;
        }
    }
}
