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
    private readonly MeetingLibraryService _library;
    private readonly MeetingLibraryService? _previous;
    private static readonly TimeSpan MeterCadence = TimeSpan.FromMilliseconds(100);
    private readonly DispatcherTimer _timer = new() { Interval = MeterCadence };
    private readonly Dictionary<string, MeetingJob> _meetingJobs = new(StringComparer.OrdinalIgnoreCase);
    private SettingsStore _settings = null!;
    private RecordingResult? _lastResult;
    private RecorderPhase _phase;
    private bool _ready;
    private bool _refreshingDevices;
    private string? _routeMessage;
    private bool _compressionMigrationActive;
    private bool _closeAfterSave;
    private bool _closed;
    private bool _hasLiveText;
    private long _displayedSecond;

    public MainWindow() : this(new MeetingLibraryService()) { }

    internal MainWindow(MeetingLibraryService library, SettingsStore? initialSettings = null, MeetingLibraryService? previous = null)
    {
        _library = library;
        _previous = previous;
        // Start blocking work before building the visual tree. Loaded applies
        // the results in the first layout if ready, and never waits on the UI
        // thread for a driver, the settings file or Windows key protection.
        var devices = ScanDevicesAsync();
        var settings = Task.Run(() =>
        {
            var store = initialSettings ?? new SettingsStore();
            return (Store: store, KeyAvailable: store.HasOpenAiKey);
        });
        _transcription = new TranscriptionRouter(_recordingResources, compression: _compression);
        InitializeComponent();
        ReviewSearch.Attach(TranscriptBox, ReviewTurns);
        LibraryFind.Attach(LibraryTranscriptBox, LibraryTurns);
        Height = Math.Min(Height, SystemParameters.WorkArea.Height);
        Width = Math.Min(Width, SystemParameters.WorkArea.Width);
        SizeChanged += (_, _) => FitWindow();
        SourceInitialized += (_, _) =>
        {
            if (ShowInTaskbar) WindowPlacement.FitToCurrentWorkArea(this);
        };
        StateChanged += (_, _) =>
        {
            SetDisplayCadence();
            FollowLiveIfVisible();
        };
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

    private void Viewport_SizeChanged(object sender, SizeChangedEventArgs e)
    {
        // The title bar and taskbar can leave less than our smallest layout
        // on a scaled laptop. Only shrink when the compact layout cannot fit.
        var scale = Math.Min(e.NewSize.Width / 860, e.NewSize.Height / 570);
        AppWorkspace.LayoutTransform = scale is > 0 and < 1
            ? new ScaleTransform(scale, scale) : Transform.Identity;
    }

    private void FitWindow()
    {
        // Keep both the transport and consent switch visible on scaled laptop
        // displays. In compact mode the device actions move into the heading.
        var compact = ActualHeight < 810;
        var small = ActualHeight < 695;
        SetupTitle.Text = compact && ActualWidth < 1000 ? "Setup" : "Recording setup";
        SetupColumn.Width = new GridLength(ActualWidth < 1000 ? 288 : 334);
        LibraryColumn.Width = new GridLength(ActualWidth < 1000 ? 262 : 324);
        LivePaneTitle.FontSize = ActualWidth < 1020 ? 16 : 19;
        CopyCaption.Visibility = ActualWidth < 1020 ? Visibility.Collapsed : Visibility.Visible;
        RecordModelDescription.Visibility = small ? Visibility.Collapsed : Visibility.Visible;
        LibraryModelDescription.Visibility = small ? Visibility.Collapsed : Visibility.Visible;
        CaptionsLabel.Visibility = ActualWidth < 1020 ? Visibility.Collapsed : Visibility.Visible;
        CaptionsIcon.Margin = ActualWidth < 1020 ? default : new Thickness(0, 0, 8, 0);
        ConsoleRow.Height = new GridLength(small ? 94 : compact ? 112 : 148);
        ConsoleGap.Height = new GridLength(compact ? 50 : 62);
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
            SelectDevice(OutputCombo, AudioDeviceService.OutputChoices(devices.Outputs), output);
            DeviceStatus.Text = HasDevices ? "" : "Connect a microphone and refresh.";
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
        OutputWarningText.Text = OutputCombo.SelectedItem is AudioDeviceInfo { Id.Length: > 0 }
            ? "Manual output for this meeting. Choose Automatic to follow Windows." : "";
    }

    private async void RefreshButton_Click(object sender, RoutedEventArgs e) => await RefreshDevicesAsync();

    private async void TestButton_Click(object sender, RoutedEventArgs e) => await StartAsync(test: true);
    private async void RecordButton_Click(object sender, RoutedEventArgs e) => await StartAsync(test: false);

    private async Task StartAsync(bool test)
    {
        if (_phase != RecorderPhase.Idle || !_ready || _refreshingDevices || !HasDevices ||
            _deleting is not null || IsEditingBusy || !FlushDraft()) return;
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

        StopPlayback();
        var previousEditor = _editor?.SessionDirectory;
        _editor?.SetSession(null);
        _phase = test ? RecorderPhase.Testing : RecorderPhase.Starting;
        _routeMessage = null;
        DeviceStatus.Text = "";
        UpdateUiState();
        var feed = stream ? new LiveAudioFeed() : null;
        try
        {
            await _recordingResources.BeginRecordingAsync();
            if (test)
            {
                BeginSessionDisplay();
                SetDisplayCadence();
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
                _phase = RecorderPhase.Recording;
                SetDisplayCadence();
                if (feed is not null)
                {
                    try { _live = new OpenAiLiveTranscription(feed, key!, _settings.LiveModel, _settings.CaptionDelay); }
                    catch
                    {
                        feed.Complete();
                        LiveToggle.IsChecked = false;
                        DeviceStatus.Text = "Live transcription could not start. Recording locally.";
                    }
                }
                BeginSessionDisplay();
                if (_recorder.ActiveSessionDirectory is { } active) EditMeeting(active, recording: true);
            }
        }
        catch (Exception ex)
        {
            if (_phase == RecorderPhase.Recording)
                DeviceStatus.Text = "Audio is still recording. Check the notes and live panels.";
            else
            {
                feed?.Complete();
                if (previousEditor is not null) EditMeeting(previousEditor, recording: false);
                ShowError(ex.Message, "Unable to start recording");
            }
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

    private bool _changingPause;

    private async void PauseButton_Click(object sender, RoutedEventArgs e)
    {
        if (_phase != RecorderPhase.Recording || _changingPause) return;
        _changingPause = true;
        var resume = _recorder.IsPaused;
        UpdateUiState();
        try
        {
            if (resume) await Task.Run(_recorder.Resume);
            else await Task.Run(_recorder.Pause);
        }
        catch (Exception ex)
        {
            ShowError(ex.Message, resume ? "Still paused. Check devices and try Resume again." : "Pause failed");
        }
        finally
        {
            _changingPause = false;
            Signal.Reset();
            if (_live is not null) _captions?.Update(_live.Status, _liveLines, _recorder.IsPaused);
            Timer_Tick(null, EventArgs.Empty);
            UpdateUiState();
            UpdateLivePane();
        }
    }

    private async void StopButton_Click(object sender, RoutedEventArgs e) => await StopRecordingAsync();

    private async Task StopRecordingAsync()
    {
        if (_phase != RecorderPhase.Recording || _changingPause) return;
        var automatic = _settings.AutoTranscribe ? _settings.DesktopModel : null;
        _phase = RecorderPhase.Saving;
        _captions?.Close();
        UpdateUiState();
        UpdateLivePane();
        RecordingResult? recording = null;
        LiveDraft? draft = null;
        var canRename = false;
        try
        {
            // Final WAV mixing and metrics can take time on a long call.
            // Drain the socket concurrently, with a bounded wait for the last words.
            var mix = Task.Run(_recorder.Stop);
            var finalText = _live?.FinishAsync();
            canRename = FlushDraft();
            if (_editor is { IsAttaching: true } editor)
            {
                try { await editor.PendingAttachment; }
                catch { /* The editor reports copy failures independently. */ }
            }
            if (finalText is not null)
            {
                try { draft = await finalText; }
                catch
                {
                    draft = _live!.Transcript.Snapshot() with { IsPartial = true, Model = _settings.LiveModel };
                }
            }
            recording = await mix;
            var message = "Recording saved";
            if (draft is { Lines.Count: > 0 })
            {
                try
                {
                    recording = await Task.Run(() => MeetingArtifactStore.SaveLiveDraft(recording, draft));
                    message = draft.IsPartial
                        ? "Partial draft saved. Diarize only labels the available words."
                        : "Live draft saved. Choose Diarize only to label speakers.";
                }
                catch (Exception ex)
                {
                    _closeAfterSave = false;
                    // Preserve the only remaining copy of this draft on screen.
                    automatic = null;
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
                ReviewSearch.Load(draft.ToText(), true);
                MinutesBox.Text = "Notes unavailable";
            }
            automatic = null;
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
            // Name the durable recording before launching a potentially long or
            // unsuccessful full pass. No title job runs on Pause or Test audio.
            recording = await NameRecordingAsync(recording, draft, canRename);
            if (automatic is null)
            {
                await EnsureRecordingCompressedAsync(recording);
            }
            else
            {
                // A live draft offers local labeling for manual use. Stop always
                // uses the chosen full model, which also prepares the MP3.
                if (SamePath(_lastResult?.SessionDirectory, recording.SessionDirectory))
                    RecordModelCombo.SelectedItem = automatic;
                await ProcessModelAsync(recording, automatic, automatic: true);
            }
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
        // A manual output is for one meeting. A test must keep the selection.
        if (_phase == RecorderPhase.Saving) OutputCombo.SelectedValue = AudioDeviceService.FollowWindows;
        _phase = RecorderPhase.Idle;
        if (_routeMessage is not null && DeviceStatus.Text == _routeMessage) DeviceStatus.Text = "";
        if (_routeMessage is not null && !_closeAfterSave) _ = RefreshDevicesAsync();
    }

    private void SetDisplayCadence()
    {
        if (_phase is not (RecorderPhase.Recording or RecorderPhase.Testing) ||
            (WindowState == WindowState.Minimized && _captions is null))
        {
            _timer.Stop();
            return;
        }
        // The small return-to-recorder clock only changes once a second.
        // Leave recording and network clocks independent of this UI timer.
        var interval = RecorderVisible || _captions is not null ? MeterCadence : TimeSpan.FromSeconds(1);
        if (_timer.Interval != interval) _timer.Interval = interval;
        if (!_timer.IsEnabled) _timer.Start();
    }

    private static double MeterValue(float level) =>
        Math.Round(Math.Min(1, Math.Sqrt(level) * 3) * 128) / 128;

    private void Timer_Tick(object? sender, EventArgs e)
    {
        if (_phase is RecorderPhase.Recording or RecorderPhase.Testing)
        {
            // A minimized recorder should not draw a waveform 10 times per
            // second. The caption clock still needs to keep time independently.
            if (RecorderVisible)
            {
                MicLevelBar.Value = MeterValue(_recorder.MicrophoneLevel);
                SystemLevelBar.Value = MeterValue(_recorder.SystemLevel);
                Signal.Push(Math.Max(MicLevelBar.Value, SystemLevelBar.Value));
            }
            var elapsed = _recorder.Elapsed;
            var second = elapsed.Ticks / TimeSpan.TicksPerSecond;
            if (second != _displayedSecond && WindowState != WindowState.Minimized)
            {
                _displayedSecond = second;
                ElapsedText.Text = FormatTime(elapsed);
            }
            if (_recorder.IsPaused)
            {
                ActiveMicText.Tag = ActiveOutputText.Tag = null;
                ActiveMicText.ToolTip = ActiveOutputText.ToolTip = null;
                ActiveMicText.Text = "Microphone paused";
                ActiveOutputText.Text = "System audio paused";
                return;
            }
            DisplayDevice(ActiveMicText, "Microphone", _recorder.ActiveMicrophone);
            DisplayDevice(ActiveOutputText, "System audio", _recorder.ActiveOutput);
            var warning = _recorder.CaptureWarning;
            if (warning != _routeMessage)
            {
                if (warning is not null || DeviceStatus.Text == _routeMessage)
                    DeviceStatus.Text = warning ?? "";
                _routeMessage = warning;
            }
        }
        if (_live is not null && (RecorderVisible || _captions is not null))
        {
            RefreshLiveText();
        }
    }

    private static void DisplayDevice(TextBlock label, string kind, AudioDeviceInfo? device)
    {
        var name = device?.Name ?? "Reconnecting…";
        if (label.Tag is string previous && previous == name) return;
        label.Tag = name;
        label.Text = name;
        label.ToolTip = $"{kind} · {name}";
    }

    private static string FormatTime(TimeSpan time) => $"{(int)time.TotalHours:00}:{time.Minutes:00}:{time.Seconds:00}";

    private void ShowRecording(RecordingResult result, LiveDraft? draft, string message, bool editingNotes = false)
    {
        _lastResult = result;
        EditMeeting(result.SessionDirectory, recording: false);
        _hasLiveText = draft is { Lines.Count: > 0 };
        if (!editingNotes && _phase != RecorderPhase.Testing) SessionNameBox.Clear();
        ElapsedText.Text = FormatTime(result.Duration);
        LivePane.Visibility = Visibility.Collapsed;
        ReviewPane.Visibility = Visibility.Visible;
        ReviewTabs.SelectedIndex = 0;
        ResultText.Text = result.Name;
        ResultText.ToolTip = result.SessionDirectory;
        TranscriptStateText.Text = !editingNotes && _recorder.SavedWarning is { } warning
            ? warning : message;
        ReviewSearch.Load(_hasLiveText ? draft!.ToText() :
            "Choose a model below to create a speaker transcript from the saved audio.", _hasLiveText);
        MinutesBox.Text = "Create minutes from a saved transcript using OpenAI.";
        if (!editingNotes) RefreshLibraryAfterJob(result.SessionDirectory, result.SessionDirectory);
    }

    private async void CompressLibraryButton_Click(object sender, RoutedEventArgs e) =>
        await RunLibraryCompressionMigrationAsync();

    private async Task RunLibraryCompressionMigrationAsync()
    {
        if (_compressionMigrationActive || _deleting is not null || _phase != RecorderPhase.Idle || _meetingJobs.Count > 0) return;
        StopPlayback();
        _compressionMigrationActive = true;
        UpdateUiState();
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
        var idle = _phase == RecorderPhase.Idle && !_closeAfterSave && _deleting is null;
        var available = idle && !_refreshingDevices && _ready;
        var recording = _phase == RecorderPhase.Recording;
        var active = recording || _phase == RecorderPhase.Saving;
        SessionNameBox.IsEnabled = idle;
        MicrophoneCombo.IsEnabled = OutputCombo.IsEnabled = RefreshButton.IsEnabled = available;
        TestButton.IsEnabled = RecordButton.IsEnabled = available && HasDevices && !IsEditingBusy;
        RecordingNotes.Visibility = active ? Visibility.Visible : Visibility.Collapsed;
        SetupPanel.Visibility = active ? Visibility.Collapsed : Visibility.Visible;
        LibrarySource.IsEnabled = LibraryList.IsEnabled = LibrarySearch.IsEnabled = _deleting is null;
        LibraryRefreshButton.IsEnabled = _deleting is null && _libraryScan is null;
        _editor?.SetBusy(_phase is RecorderPhase.Starting or RecorderPhase.Saving or RecorderPhase.Testing ||
            _deleting is not null || _editor.SessionDirectory is { } editing && _meetingJobs.ContainsKey(editing));
        LiveDelayChoice.IsEnabled = LiveModelChoice.IsEnabled = PreviousKeyButton.IsEnabled = idle && _ready;
        SampleTitlesToggle.IsEnabled = idle && _ready && _hasKey && !_localTitlesOnly;
        PreviousTermsButton.IsEnabled = _ready;
        RecordButton.Visibility = active ? Visibility.Collapsed : Visibility.Visible;
        StopButton.Visibility = active ? Visibility.Visible : Visibility.Collapsed;
        var paused = recording && _recorder.IsPaused;
        PauseButton.Visibility = recording ? Visibility.Visible : Visibility.Collapsed;
        PauseButton.IsEnabled = StopButton.IsEnabled = recording && !_changingPause;
        PauseButton.Content = _changingPause ? "Please wait…" : paused ? "Resume" : "Pause";
        ShortcutState.Text = paused ? "Paused" : "Recording";
        AutoToggle.IsEnabled = AfterStopModel.IsEnabled = GeneralModelCombo.IsEnabled = _ready && (idle || recording);
        RecordCaption.Text = _phase == RecorderPhase.Testing ? "Testing audio…" :
            _phase == RecorderPhase.Starting ? "Starting…" : "Start recording";
        StopCaption.Text = recording ? "Stop recording" : "Saving…";
        TimeCaption.Text = paused ? "Paused" : idle && _lastResult is not null ? "Last recording" : "Elapsed time";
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
            RecorderPhase.Recording => paused ? "Paused" : "Recording",
            _ when _refreshingDevices || !_ready => "Finding devices…",
            _ when !HasDevices => "Check audio devices",
            _ when _meetingJobs.Count > 0 => $"{_meetingJobs.Count} background {(_meetingJobs.Count == 1 ? "job" : "jobs")}",
            _ => "Ready to record"
        };

        var result = _lastResult;
        var busy = _deleting is not null || IsEditingBusy || _compressionMigrationActive ||
            result is not null && _meetingJobs.ContainsKey(result.SessionDirectory);
        ConfigureProcessing(RecordModelCombo, result?.LiveDraftPath);
        TranscribeButton.IsEnabled = !busy && (result?.MixedPath is not null ||
            (result?.CompressedPath is not null && RecordModelCombo.SelectedItem is TranscriptionModelOption { Id: TranscriptionModelCatalog.LiveSpeakersId }));
        CreateNotesButton.IsEnabled = !busy && result?.TranscriptPath is not null;
        OpenFolderButton.IsEnabled = result is not null;
        OpenRecordingButton.IsEnabled = idle && !busy && result?.MixedPath is not null;
        ReviewTurns.Tag = OpenRecordingButton.IsEnabled;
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
        var personal = ReviewTabs.SelectedIndex == 2;
        ReviewProcessing.Visibility = personal ? Visibility.Collapsed : Visibility.Visible;
        ReviewActions.Visibility = personal ? Visibility.Collapsed : Visibility.Visible;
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
        if (_phase != RecorderPhase.Idle || IsEditingBusy || !FlushDraft()) return;
        StopPlayback();
        _editor?.SetSession(null);
        BeginSessionDisplay();
        UpdateUiState();
        SessionNameBox.Focus();
    }

    private Brush BrushFor(string key) => (Brush)FindResource(key);

    private void OpenFolderButton_Click(object sender, RoutedEventArgs e) => OpenPath(_lastResult?.SessionDirectory);
    private void OpenRecordingButton_Click(object sender, RoutedEventArgs e) => PlaySelected();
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
        if (_changingPause || _deleting is not null || IsEditingBusy || !FlushDraft())
        {
            e.Cancel = true;
            _closeAfterSave = false;
            UpdateUiState();
            return;
        }
        if (_phase == RecorderPhase.Recording)
        {
            e.Cancel = true;
            var prompt = _settings.AutoTranscribe
                ? $"Stop recording, transcribe with {_settings.DesktopModel.DisplayName} and then close ADsum?"
                : "Stop recording, save this meeting and close ADsum?";
            if (MessageBox.Show(this, prompt, "Recording in progress",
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
        else if (_meetingJobs.Values.Any(job => !job.UserRequested))
        {
            // StopRecordingAsync will retry Close once its MP3 is complete.
            // Do not terminate an encoder when the user closes after Stop.
            e.Cancel = true;
            _closeAfterSave = true;
            UpdateUiState();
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
        StopPlayback();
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
