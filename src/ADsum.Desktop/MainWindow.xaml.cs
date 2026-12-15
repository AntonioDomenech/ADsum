using System.ComponentModel;
using System.Diagnostics;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Threading;
using ADsum.Desktop.Services;

namespace ADsum.Desktop;

public partial class MainWindow : Window
{
    private enum RecorderPhase { Idle, Starting, Recording, Testing, Saving }

    private readonly AudioDeviceService _devices = new();
    private readonly MeetingRecorder _recorder = new();
    private readonly RecordingMossResourceCoordinator _recordingResources = RecordingMossResourceCoordinator.Shared;
    private readonly AudioCompressionService _compression = new();
    private readonly TranscriptionRouter _transcription;
    private readonly OpenAiMeetingMinutesService _minutes = new();
    private readonly MeetingLibraryService _library = new();
    private readonly DispatcherTimer _timer = new() { Interval = TimeSpan.FromMilliseconds(90) };
    private readonly Dictionary<string, MeetingJob> _meetingJobs = new(StringComparer.OrdinalIgnoreCase);
    private SettingsStore _settings = null!;
    private RecordingResult? _lastResult;
    private RecorderPhase _phase;
    private bool _ready;
    private bool _refreshingDevices;
    private bool _compressionMigrationActive;
    private bool _closeAfterSave;
    private bool _closed;
    private bool _hasLiveText;
    private long _displayedSecond;

    public MainWindow()
    {
        // Start blocking work before building the visual tree. Loaded applies
        // the results in the first layout if ready, and never waits on the UI
        // thread for a driver, the settings file or Windows key protection.
        var devices = ScanDevicesAsync();
        var settings = Task.Run(() =>
        {
            var store = new SettingsStore();
            return (Store: store, KeyAvailable: store.HasOpenAiKey);
        });
        _transcription = new TranscriptionRouter(_recordingResources, compression: _compression);
        InitializeComponent();
        Height = Math.Min(Height, SystemParameters.WorkArea.Height);
        Width = Math.Min(Width, SystemParameters.WorkArea.Width);
        SizeChanged += (_, _) => FitWindow();
        StateChanged += (_, _) => FollowLiveIfVisible();
        _timer.Tick += Timer_Tick;
        LiveList.ItemsSource = _liveLines;
        MicrophoneCombo.SelectionChanged += DeviceCombo_SelectionChanged;
        OutputCombo.SelectionChanged += DeviceCombo_SelectionChanged;
        Loaded += InitializeRecorder;
        UpdateUiState();

        async void InitializeRecorder(object sender, RoutedEventArgs e)
        {
            Loaded -= InitializeRecorder;
            var refresh = RefreshDevicesAsync(devices);
            try
            {
                var initial = await settings;
                if (_closed) return;
                _settings = initial.Store;
                _hasKey = initial.KeyAvailable;
                InitializeGeneralSettings();
                _ready = true;
                LiveToggle.IsChecked = _hasKey && _settings.LiveTranscription;
                UpdateKeyState();
                UpdateLivePane();
            }
            catch (Exception ex)
            {
                ShowError(ex.Message, "Unable to load recording settings");
            }
            await refresh;
            UpdateUiState();
        }
    }

    private void FitWindow()
    {
        // Keep both the transport and consent switch visible on scaled laptop
        // displays. In compact mode the device actions move into the heading.
        var compact = ActualHeight < 810;
        var small = ActualHeight < 695;
        CaptionsLabel.Visibility = ActualWidth < 1020 ? Visibility.Collapsed : Visibility.Visible;
        CaptionsIcon.Margin = ActualWidth < 1020 ? default : new Thickness(0, 0, 8, 0);
        ConsoleRow.Height = new GridLength(small ? 94 : compact ? 112 : 148);
        ConsoleGap.Height = new GridLength(compact ? 14 : 20);
        MainTabs.Padding = compact || ActualWidth < 1000 ? new Thickness(18, 14, 18, 16) : new Thickness(28, 24, 28, 26);
        EmptyIllustration.Height = small ? 0 : compact ? 94 : 140;
        SetupPanel.Padding = small ? new Thickness(17, 10, 17, 10) : compact ? new Thickness(20, 15, 20, 15) : new Thickness(23, 21, 23, 21);
        InputFields.Margin = new Thickness(0, small ? 8 : compact ? 14 : 21, 0, 0);
        TitleLabel.Visibility = small ? Visibility.Collapsed : Visibility.Visible;
        var spacing = small ? 10 : compact ? 14 : 19;
        SessionNameBox.Margin = new Thickness(0, small ? 0 : 7, 0, spacing);
        SystemLabel.Margin = new Thickness(0, spacing, 0, 0);
        MicrophoneCombo.Margin = OutputCombo.Margin = LiveExplanation.Margin = new Thickness(0, small ? 4 : 8, 0, 0);
        SessionNameBox.MinHeight = MicrophoneCombo.MinHeight = OutputCombo.MinHeight = small ? 34 : compact ? 38 : 41;
        Grid.SetRow(AudioActions, compact ? 0 : 2);
        AudioActions.HorizontalAlignment = compact ? HorizontalAlignment.Right : HorizontalAlignment.Stretch;
        AudioActions.Width = compact ? 84 : double.NaN;
        AudioActions.Margin = compact ? default : new Thickness(0, 16, 0, 0);
        RefreshButton.Padding = TestButton.Padding = compact ? new Thickness(6) : new Thickness(15, 8, 15, 8);
        TestIcon.Margin = RefreshIcon.Margin = compact ? default : new Thickness(0, 0, 9, 0);
        RefreshCaption.Visibility = TestCaption.Visibility = compact ? Visibility.Collapsed : Visibility.Visible;
        SetupRule.Margin = new Thickness(0, small ? 9 : compact ? 14 : 20, 0, small ? 9 : compact ? 14 : 20);
    }

    private Task<(IReadOnlyList<AudioDeviceInfo> Inputs, IReadOnlyList<AudioDeviceInfo> Outputs)> ScanDevicesAsync() =>
        Task.Run(() => (_devices.GetMicrophones(), _devices.GetRenderDevices()));

    private async Task RefreshDevicesAsync(
        Task<(IReadOnlyList<AudioDeviceInfo> Inputs, IReadOnlyList<AudioDeviceInfo> Outputs)>? scan = null)
    {
        if (_refreshingDevices || _phase != RecorderPhase.Idle) return;
        _refreshingDevices = true;
        var microphone = MicrophoneCombo.SelectedValue as string;
        var output = OutputCombo.SelectedValue as string;
        DeviceStatus.Text = "Finding audio devices…";
        UpdateUiState();
        try
        {
            var devices = await (scan ?? ScanDevicesAsync());
            if (_closed) return;
            SelectDevice(MicrophoneCombo, devices.Inputs, microphone);
            SelectDevice(OutputCombo, devices.Outputs, output);
            DeviceStatus.Text = HasDevices ? "" : "Connect a microphone and an output device, then refresh.";
        }
        catch (Exception)
        {
            DeviceStatus.Text = "Windows couldn't list audio devices. Check sound settings and refresh.";
        }
        finally
        {
            _refreshingDevices = false;
            UpdateUiState();
        }
    }

    private static void SelectDevice(ComboBox combo, IReadOnlyList<AudioDeviceInfo> devices, string? id)
    {
        combo.ItemsSource = devices;
        combo.SelectedItem = devices.FirstOrDefault(device => device.Id == id)
            ?? devices.FirstOrDefault(device => device.IsDefault) ?? devices.FirstOrDefault();
    }

    private bool HasDevices => MicrophoneCombo.SelectedItem is AudioDeviceInfo && OutputCombo.SelectedItem is AudioDeviceInfo;

    private void DeviceCombo_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        MicrophoneWarningText.Text = (MicrophoneCombo.SelectedItem as AudioDeviceInfo)?.Warning ?? "";
        var warning = (OutputCombo.SelectedItem as AudioDeviceInfo)?.Warning;
        OutputWarningText.Text = warning == MicrophoneWarningText.Text ? "" : warning ?? "";
    }

    private async void RefreshButton_Click(object sender, RoutedEventArgs e) => await RefreshDevicesAsync();

    private async void TestButton_Click(object sender, RoutedEventArgs e) => await StartAsync(test: true);
    private async void RecordButton_Click(object sender, RoutedEventArgs e) => await StartAsync(test: false);

    private async Task StartAsync(bool test)
    {
        if (_phase != RecorderPhase.Idle || !_ready || _refreshingDevices || !HasDevices) return;
        var name = SessionNameBox.Text;
        var microphone = (string)MicrophoneCombo.SelectedValue;
        var output = (string)OutputCombo.SelectedValue;
        var stream = !test && LiveToggle.IsChecked == true;
        var key = stream ? _settings.OpenAiKey : null;
        if (stream && string.IsNullOrWhiteSpace(key))
        {
            ShowKeySetup(forLive: true);
            return;
        }

        _phase = test ? RecorderPhase.Testing : RecorderPhase.Starting;
        DeviceStatus.Text = "";
        UpdateUiState();
        var feed = stream ? new LiveAudioFeed() : null;
        try
        {
            await _recordingResources.BeginRecordingAsync();
            if (test)
            {
                BeginSessionDisplay();
                _timer.Start();
                var result = await Task.Run(() => _recorder.RunDeviceTestAsync(
                    "Audio test", microphone, output, TimeSpan.FromSeconds(6)));
                ShowRecording(result, null, (result.Microphone.Peak > 0.003f, result.System.Peak > 0.003f) switch
                {
                    (true, true) => "Both sources detected. Play the test to check the balance.",
                    (false, true) => "System audio detected. Check your microphone and speak during the next test.",
                    (true, false) => "Microphone detected. Check that you can hear the test tone.",
                    _ => "No sound detected. Check both device selections and test again."
                });
            }
            else
            {
                await Task.Run(() => _recorder.Start(name, microphone, output, feed));
                if (feed is not null)
                {
                    _live = new OpenAiLiveTranscription(feed, key!);
                }
                _phase = RecorderPhase.Recording;
                BeginSessionDisplay();
                _timer.Start();
            }
        }
        catch (Exception ex)
        {
            feed?.Complete();
            ShowError(ex.Message, "Unable to start recording");
        }
        finally
        {
            if (_phase != RecorderPhase.Recording)
            {
                FinishCapture();
            }
            UpdateUiState();
        }
    }

    private async void StopButton_Click(object sender, RoutedEventArgs e) => await StopRecordingAsync();

    private async Task StopRecordingAsync()
    {
        if (_phase != RecorderPhase.Recording) return;
        _phase = RecorderPhase.Saving;
        _captions?.Close();
        UpdateUiState();
        UpdateLivePane();
        RecordingResult? recording = null;
        LiveDraft? draft = null;
        try
        {
            // Final WAV mixing and metrics can take time on a long call.
            // Drain the socket concurrently, with a bounded wait for the last words.
            var finalText = _live?.FinishAsync();
            var mix = Task.Run(_recorder.Stop);
            if (finalText is not null) draft = await finalText;
            recording = await mix;
            var message = "Recording saved";
            if (draft is { Lines.Count: > 0 })
            {
                try
                {
                    var original = recording;
                    recording = await Task.Run(() => MeetingArtifactStore.SaveLiveDraft(original, draft));
                    message = draft.IsPartial
                        ? "Partial live draft saved. Transcribe the audio for a complete version."
                        : "Live draft saved without speaker labels";
                }
                catch (Exception ex)
                {
                    _closeAfterSave = false;
                    message = "Audio saved. Copy the draft below before starting another recording.";
                    ShowError(ex.Message, "Could not save live text");
                }
            }
            else if (draft is not null)
            {
                message = draft.IsPartial
                    ? "Audio saved. Live transcription was interrupted. You can transcribe the recording below."
                    : "Audio saved. No speech was transcribed.";
            }
            ShowRecording(recording, draft, message);
        }
        catch (Exception ex)
        {
            _closeAfterSave = false;
            if (draft is { Lines.Count: > 0 })
            {
                // A failed disk write must not discard text already on screen.
                LivePane.Visibility = Visibility.Collapsed;
                ReviewPane.Visibility = Visibility.Visible;
                _hasLiveText = true;
                ResultText.Text = "Unsaved live draft";
                ResultText.ToolTip = null;
                ReviewTabs.SelectedIndex = 0;
                TranscriptStateText.Text = "Copy the text before starting another recording.";
                TranscriptBox.Text = draft.ToText();
                MinutesBox.Text = "Notes unavailable";
            }
            ShowError(ex.Message, "Unable to finish recording");
        }
        finally
        {
            _live?.Dispose();
            _live = null;
            FinishCapture();
            UpdateUiState();
            UpdateLivePane();
        }

        if (recording is not null)
        {
            await EnsureRecordingCompressedAsync(recording);
        }
        if (_closeAfterSave)
        {
            Close();
        }
    }

    private void FinishCapture()
    {
        _timer.Stop();
        MicLevelBar.Value = SystemLevelBar.Value = 0;
        Signal.Reset();
        _recordingResources.EndRecording();
        _phase = RecorderPhase.Idle;
    }

    private void Timer_Tick(object? sender, EventArgs e)
    {
        if (_phase is RecorderPhase.Recording or RecorderPhase.Testing)
        {
            // A minimized recorder should not draw a waveform 11 times per
            // second. The caption clock still needs to keep time independently.
            if (RecorderVisible)
            {
                MicLevelBar.Value = Math.Min(1, Math.Sqrt(_recorder.MicrophoneLevel) * 3);
                SystemLevelBar.Value = Math.Min(1, Math.Sqrt(_recorder.SystemLevel) * 3);
                Signal.Push(Math.Max(MicLevelBar.Value, SystemLevelBar.Value));
            }
            var elapsed = _recorder.Elapsed;
            var second = elapsed.Ticks / TimeSpan.TicksPerSecond;
            if (second != _displayedSecond)
            {
                _displayedSecond = second;
                ElapsedText.Text = FormatTime(elapsed);
            }
            if (_recorder.CaptureWarning is { } warning && DeviceStatus.Text != warning)
            {
                DeviceStatus.Text = warning;
            }
        }
        if (_live is not null && (RecorderVisible || _captions is not null))
        {
            RefreshLiveText();
        }
    }

    private static string FormatTime(TimeSpan time) => $"{(int)time.TotalHours:00}:{time.Minutes:00}:{time.Seconds:00}";

    private void ShowRecording(RecordingResult result, LiveDraft? draft, string message)
    {
        _lastResult = result;
        _hasLiveText = draft is { Lines.Count: > 0 };
        if (_phase != RecorderPhase.Testing) SessionNameBox.Clear();
        ElapsedText.Text = FormatTime(result.Duration);
        LivePane.Visibility = Visibility.Collapsed;
        ReviewPane.Visibility = Visibility.Visible;
        ReviewTabs.SelectedIndex = 0;
        ResultText.Text = result.Name;
        ResultText.ToolTip = result.SessionDirectory;
        TranscriptStateText.Text = _recorder.CaptureWarning is null ? message : "A device disconnected. Check the saved audio.";
        TranscriptBox.Text = _hasLiveText ? draft!.ToText() :
            "Choose a model below to create a speaker transcript from the saved audio.";
        TranscriptBox.ScrollToHome();
        MinutesBox.Text = "Create notes from a saved transcript using OpenAI.";
        RefreshLibraryAfterJob(result.SessionDirectory, result.SessionDirectory);
    }

    private async void CompressLibraryButton_Click(object sender, RoutedEventArgs e) =>
        await RunLibraryCompressionMigrationAsync();

    private async Task RunLibraryCompressionMigrationAsync()
    {
        if (_compressionMigrationActive) return;
        _compressionMigrationActive = true;
        CompressLibraryButton.IsEnabled = false;
        CompressionStateText.Text = "Checking saved recordings…";
        var acceptingProgress = 1;
        try
        {
            var progress = new Progress<string>(message =>
            {
                if (Volatile.Read(ref acceptingProgress) == 1)
                {
                    CompressionStateText.Text = message;
                }
            });
            var result = await Task.Run(() => _compression.CompressLibraryAsync(_library.RootDirectory, progress));
            Volatile.Write(ref acceptingProgress, 0);
            CompressionStateText.Text = result.Failed == 0
                ? $"{result.Total} checked   ·   {result.Converted} created   ·   {result.Reused} current"
                : $"{result.Failed} failed. Originals were preserved.";
            InvalidateLibrary();
        }
        catch (Exception ex)
        {
            Volatile.Write(ref acceptingProgress, 0);
            CompressionStateText.Text = $"Check stopped. {ex.Message}";
        }
        finally
        {
            _compressionMigrationActive = false;
            UpdateUiState();
        }
    }

    private void UpdateUiState()
    {
        if (_closed) return;
        var idle = _phase == RecorderPhase.Idle && !_closeAfterSave;
        var available = idle && !_refreshingDevices && _ready;
        var recording = _phase == RecorderPhase.Recording;
        var active = recording || _phase == RecorderPhase.Saving;
        SessionNameBox.IsEnabled = idle;
        MicrophoneCombo.IsEnabled = OutputCombo.IsEnabled = RefreshButton.IsEnabled = available;
        TestButton.IsEnabled = RecordButton.IsEnabled = available && HasDevices;
        RecordButton.Visibility = active ? Visibility.Collapsed : Visibility.Visible;
        StopButton.Visibility = active ? Visibility.Visible : Visibility.Collapsed;
        StopButton.IsEnabled = recording;
        RecordCaption.Text = _phase == RecorderPhase.Testing ? "Testing audio…" :
            _phase == RecorderPhase.Starting ? "Starting…" : "Start recording";
        StopCaption.Text = recording ? "Stop recording" : "Saving…";
        TimeCaption.Text = idle && _lastResult is not null ? "Last recording" : "Elapsed time";
        LiveToggle.IsEnabled = LiveSetupButton.IsEnabled = idle && _ready;
        ApiKeyBox.IsEnabled = SaveKeyButton.IsEnabled = RemoveKeyButton.IsEnabled = idle && _ready;
        SaveGeneralButton.IsEnabled = _ready;
        CompressLibraryButton.IsEnabled = idle && !_compressionMigrationActive && _meetingJobs.Count == 0;

        StateDot.Fill = BrushFor(recording ? "DangerBrush" : available && HasDevices ? "SuccessBrush" : "MutedBrush");
        StateText.Text = _phase switch
        {
            RecorderPhase.Starting => "Starting…",
            RecorderPhase.Testing => "Testing audio…",
            RecorderPhase.Saving => "Saving recording…",
            RecorderPhase.Recording => "Recording",
            _ when _refreshingDevices || !_ready => "Finding devices…",
            _ when !HasDevices => "Check audio devices",
            _ when _meetingJobs.Count > 0 => $"{_meetingJobs.Count} background {(_meetingJobs.Count == 1 ? "job" : "jobs")}",
            _ => "Ready to record"
        };

        var result = _lastResult;
        var busy = result is not null && _meetingJobs.ContainsKey(result.SessionDirectory);
        TranscribeButton.IsEnabled = !busy && result?.MixedPath is not null;
        CreateNotesButton.IsEnabled = !busy && result?.TranscriptPath is not null;
        OpenFolderButton.IsEnabled = result is not null;
        OpenRecordingButton.IsEnabled = result?.MixedPath is not null;
        OpenTranscriptButton.IsEnabled = result?.TranscriptPath is not null;
        OpenMinutesButton.IsEnabled = result?.MinutesPath is not null;
        UpdateRecordingShortcut();
        UpdateReviewActions();
        UpdateLibrarySelectionState();
    }

    private void UpdateRecordingShortcut()
    {
        var shortcut = _phase == RecorderPhase.Recording && MainTabs.SelectedIndex != 0;
        StatusPanel.Visibility = shortcut ? Visibility.Collapsed : Visibility.Visible;
        BackToRecording.Visibility = shortcut ? Visibility.Visible : Visibility.Collapsed;
    }

    private void UpdateReviewActions()
    {
        var notes = ReviewTabs.SelectedIndex == 1;
        OpenMinutesButton.Visibility = notes ? Visibility.Visible : Visibility.Collapsed;
        OpenTranscriptButton.Visibility = notes ? Visibility.Collapsed : Visibility.Visible;
        CopyReviewButton.IsEnabled = notes ? OpenMinutesButton.IsEnabled : _hasLiveText || OpenTranscriptButton.IsEnabled;
    }

    private void ReviewTabs_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (IsInitialized && e.Source == ReviewTabs) UpdateReviewActions();
    }

    private void CloseReview_Click(object sender, RoutedEventArgs e)
    {
        if (_phase != RecorderPhase.Idle) return;
        BeginSessionDisplay();
        UpdateUiState();
        SessionNameBox.Focus();
    }

    private Brush BrushFor(string key) => (Brush)FindResource(key);

    private void OpenFolderButton_Click(object sender, RoutedEventArgs e) => OpenPath(_lastResult?.SessionDirectory);
    private void OpenRecordingButton_Click(object sender, RoutedEventArgs e) => OpenPath(_lastResult?.MixedPath);
    private void OpenMinutesButton_Click(object sender, RoutedEventArgs e) => OpenPath(_lastResult?.MinutesPath);
    private void OpenTranscriptButton_Click(object sender, RoutedEventArgs e) => OpenPath(_lastResult?.TranscriptPath);
    private void ShowRecord_Click(object sender, RoutedEventArgs e) => MainTabs.SelectedIndex = 0;

    private void OpenPath(string? path)
    {
        if (string.IsNullOrWhiteSpace(path)) return;
        try
        {
            Process.Start(new ProcessStartInfo { FileName = path, UseShellExecute = true });
        }
        catch (Exception ex)
        {
            ShowError(ex.Message, "Unable to open file");
        }
    }

    private void ShowError(string message, string title)
    {
        if (!_closed)
        {
            MessageBox.Show(this, message, title, MessageBoxButton.OK, MessageBoxImage.Warning);
        }
    }

    protected override void OnClosing(CancelEventArgs e)
    {
        base.OnClosing(e);
        if (e.Cancel) return;
        if (_phase == RecorderPhase.Recording)
        {
            e.Cancel = true;
            if (MessageBox.Show(this, "Stop recording, save this meeting and close ADsum?", "Recording in progress",
                    MessageBoxButton.YesNo, MessageBoxImage.Question, MessageBoxResult.No) == MessageBoxResult.Yes)
            {
                _closeAfterSave = true;
                _ = StopRecordingAsync();
            }
        }
        else if (_phase != RecorderPhase.Idle)
        {
            e.Cancel = true;
        }
        else if ((_compressionMigrationActive || _meetingJobs.Values.Any(job => job.UserRequested)) &&
            MessageBox.Show(this, "A background task is still running. Closing now interrupts it. Close anyway?",
                "Work in progress", MessageBoxButton.YesNo, MessageBoxImage.Question, MessageBoxResult.No) != MessageBoxResult.Yes)
        {
            e.Cancel = true;
            _closeAfterSave = false;
            UpdateUiState();
        }
    }

    protected override void OnClosed(EventArgs e)
    {
        _closed = true;
        _timer.Stop();
        _libraryScan?.Cancel();
        _previewRead?.Cancel();
        _captions?.Close();
        _live?.Dispose();
        _transcription.Dispose();
        try
        {
            _recorder.Dispose();
        }
        finally
        {
            _recordingResources.EndRecording();
            base.OnClosed(e);
        }
    }
}
