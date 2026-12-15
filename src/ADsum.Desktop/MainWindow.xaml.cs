using System.Diagnostics;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Threading;
using ADsum.Desktop.Services;

namespace ADsum.Desktop;

public partial class MainWindow : Window
{
    private readonly AudioDeviceService _devices = new();
    private readonly SettingsStore _settings = new();
    private readonly MeetingRecorder _recorder = new();
    private readonly RecordingMossResourceCoordinator _recordingResources = RecordingMossResourceCoordinator.Shared;
    private readonly AudioCompressionService _compression = new();
    private readonly TranscriptionRouter _transcription;
    private readonly OpenAiMeetingMinutesService _minutes = new();
    private readonly MeetingLibraryService _library = new();
    private readonly DispatcherTimer _timer;
    private readonly Dictionary<string, MeetingJob> _meetingJobs = new(StringComparer.OrdinalIgnoreCase);
    private RecordingResult? _lastResult;
    private bool _isRecorderBusy;
    private bool _syncingModelSelection;
    private bool _renderingLibrarySelection;
    private bool _compressionMigrationActive;
    private string? _deletingMeetingDirectory;

    public MainWindow()
    {
        _transcription = new TranscriptionRouter(_recordingResources, compression: _compression);
        InitializeComponent();
        RecordCapturePanel.RecordingOffset = () => _recorder.IsRecording ? _recorder.Elapsed : null;
        RecordCapturePanel.FindTranscript += seconds => FindCaptureInTranscript(TranscriptBox, RecordReviewTabs, seconds);
        LibraryCapturePanel.FindTranscript += seconds => FindCaptureInTranscript(LibraryTranscriptBox, LibraryReviewTabs, seconds);
        _timer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(250) };
        _timer.Tick += Timer_Tick;
        Loaded += MainWindow_Loaded;
        MicrophoneCombo.SelectionChanged += DeviceCombo_SelectionChanged;
        OutputCombo.SelectionChanged += DeviceCombo_SelectionChanged;
    }

    private void MainWindow_Loaded(object sender, RoutedEventArgs e)
    {
        WindowPlacement.FitToCurrentWorkArea(this);
        SessionNameBox.Text = "";
        KeyStateText.Text = _settings.HasOpenAiKey ? "OpenAI key configured" : "OpenAI key not configured";
        InitializeGeneralSettings();
        RefreshDevices();
        RefreshLibrary();
        UpdateUiState();
        _ = RunLibraryCompressionMigrationAsync();
    }

    private void RefreshDevices()
    {
        var microphones = _devices.GetMicrophones();
        var outputs = _devices.GetRenderDevices();

        MicrophoneCombo.ItemsSource = microphones;
        OutputCombo.ItemsSource = outputs;
        MicrophoneCombo.SelectedItem = microphones.FirstOrDefault(device => device.IsDefault) ?? microphones.FirstOrDefault();
        OutputCombo.SelectedItem = outputs.FirstOrDefault(device => device.IsDefault) ?? outputs.FirstOrDefault();
        UpdateWarnings();
    }

    private async void TestButton_Click(object sender, RoutedEventArgs e)
    {
        if (!FlushCaptureDraft()) return;
        await RunRecorderActionAsync(async () =>
        {
            await _recordingResources.BeginRecordingAsync();
            try
            {
                _lastResult = null;
                ClearReviewNotes();
                RenderResult(null);
                ResultText.Text = "Running 6 second device test. Speak into the mic and confirm you hear the tone.";
                await _recorder.RunDeviceTestAsync(
                    SessionNameBox.Text,
                    SelectedMicrophoneId(),
                    SelectedOutputId(),
                    TimeSpan.FromSeconds(6));
                _lastResult = _recorder.LastResult;
                RenderResult(_lastResult);
            }
            finally
            {
                _recordingResources.EndRecording();
            }
        });
    }

    private async void RecordButton_Click(object sender, RoutedEventArgs e)
    {
        if (_isRecorderBusy || _recorder.IsRecording)
        {
            return;
        }

        if (!FlushCaptureDraft()) return;

        _isRecorderBusy = true;
        UpdateUiState();
        try
        {
            await _recordingResources.BeginRecordingAsync();
            try
            {
                _recorder.Start(SessionNameBox.Text, SelectedMicrophoneId(), SelectedOutputId());
            }
            catch
            {
                _recordingResources.EndRecording();
                throw;
            }
            _lastResult = null;
            ClearReviewNotes();
            RenderResult(null);
            ResultText.Text = "Recording...";
            RecordReviewTabs.SelectedIndex = 0;
            _timer.Start();
            UpdateUiState();
        }
        catch (Exception ex)
        {
            MessageBox.Show(this, ex.Message, "Unable to start recording", MessageBoxButton.OK, MessageBoxImage.Error);
        }
        finally
        {
            _isRecorderBusy = false;
            UpdateUiState();
        }
    }

    private async void StopButton_Click(object sender, RoutedEventArgs e)
    {
        // Draft failures are reported without preventing the user from stopping audio.
        FlushCaptureDraft();
        RecordingResult? completed = null;
        try
        {
            _lastResult = _recorder.Stop();
            completed = _lastResult;
            _timer.Stop();
            MicLevelBar.Value = 0;
            SystemLevelBar.Value = 0;
            ElapsedText.Text = "00:00";
            RenderResult(_lastResult);
            RefreshLibrary(_lastResult.SessionDirectory);
            UpdateUiState();
        }
        catch (Exception ex)
        {
            MessageBox.Show(this, ex.Message, "Unable to stop recording", MessageBoxButton.OK, MessageBoxImage.Error);
        }
        finally
        {
            if (!_recorder.IsRecording)
            {
                _recordingResources.EndRecording();
            }
        }

        if (completed is not null)
        {
            await EnsureRecordingCompressedAsync(completed);
        }
    }

    private async void TranscribeButton_Click(object sender, RoutedEventArgs e)
    {
        var source = _lastResult;
        if (source?.MixedPath is not { } audioPath || !File.Exists(audioPath))
        {
            MessageBox.Show(this, "Record audio before transcribing.", "No audio", MessageBoxButton.OK, MessageBoxImage.Information);
            return;
        }

        var model = SelectedTranscriptionModel();
        if (!EnsureModelCanRun(model))
        {
            return;
        }
        var apiKey = _settings.OpenAiKey;
        var notesModel = _settings.NotesModel;
        var generalTerms = _settings.GeneralTerms;
        string transcript = "";
        string? compressedAudioPath = null;
        string? generatedTopic = null;
        var usedLocalTopicFallback = false;
        await RunMeetingJobAsync(
            source,
            "Creating transcript",
            onStarted: () =>
            {
                if (!IsDisplayedLastResult(source.SessionDirectory))
                {
                    return;
                }

                TranscriptBox.Text = $"Preparing {model.DisplayName}...";
                MinutesBox.Text = "Transcript is being created. Notes are separate.";
            },
            action: async progress =>
            {
                var run = await _transcription.TranscribeAsync(
                    audioPath,
                    model,
                    generalTerms,
                    apiKey,
                    progress);
                transcript = run.Text;
                compressedAudioPath = run.CompressedAudioPath;
                if (MeetingArtifactStore.NeedsGeneratedTopic(source.Name))
                {
                    if (_settings.UseLocalTopicNaming)
                    {
                        generatedTopic = MeetingTopicFallback.FromTranscript(transcript, source.StartedAt);
                        usedLocalTopicFallback = true;
                        progress.Report("Naming meeting locally");
                    }
                    else
                    {
                        try
                        {
                            generatedTopic = await _minutes.CreateTopicAsync(transcript, apiKey, notesModel, progress);
                        }
                        catch
                        {
                            generatedTopic = MeetingTopicFallback.FromTranscript(transcript, source.StartedAt);
                            usedLocalTopicFallback = true;
                            progress.Report("Naming meeting locally");
                        }
                    }
                }
            },
            onSuccess: () =>
            {
                var result = MeetingArtifactStore.SaveTranscript(
                    source,
                    transcript,
                    model,
                    compressedAudioPath,
                    generalTerms,
                    generatedTopic);
                if (ReplaceLastResultIfMatching(source.SessionDirectory, result))
                {
                    TranscriptBox.Text = string.IsNullOrWhiteSpace(transcript) ? "(No text returned.)" : transcript.Trim();
                    TranscriptStateText.Text = usedLocalTopicFallback
                        ? $"Done with {model.DisplayName} - named locally"
                        : $"Done with {model.DisplayName}";
                }

                RefreshLibraryAfterJob(source.SessionDirectory, result.SessionDirectory);
            });
    }

    private async void CreateNotesButton_Click(object sender, RoutedEventArgs e)
    {
        var source = _lastResult;
        if (source?.TranscriptPath is not { } transcriptPath || !File.Exists(transcriptPath))
        {
            MessageBox.Show(this, "Create a transcript before generating notes.", "No transcript", MessageBoxButton.OK, MessageBoxImage.Information);
            return;
        }

        var apiKey = _settings.OpenAiKey;
        var notesModel = _settings.NotesModel;
        string minutes = "";
        await RunMeetingJobAsync(
            source,
            "Creating notes",
            onStarted: () =>
            {
                if (IsDisplayedLastResult(source.SessionDirectory))
                {
                    MinutesBox.Text = "Generating meeting notes...";
                }
            },
            action: async progress =>
            {
                var transcript = File.ReadAllText(transcriptPath);
                minutes = await _minutes.CreateMinutesAsync(transcript, apiKey, notesModel, progress);
            },
            onSuccess: () =>
            {
                var result = MeetingArtifactStore.SaveMinutes(source, minutes);
                if (ReplaceLastResultIfMatching(source.SessionDirectory, result))
                {
                    MinutesBox.Text = minutes.Trim();
                    TranscriptBox.Text = ReadTextPreview(result.TranscriptPath, "No transcript saved for this meeting.");
                    TranscriptStateText.Text = "Done";
                }

                RefreshLibraryAfterJob(source.SessionDirectory, result.SessionDirectory);
            });
    }

    private void SaveKeyButton_Click(object sender, RoutedEventArgs e)
    {
        var key = ApiKeyBox.Password.Trim();
        if (string.IsNullOrWhiteSpace(key))
        {
            MessageBox.Show(this, "Paste your OpenAI key before saving.", "Missing key", MessageBoxButton.OK, MessageBoxImage.Information);
            return;
        }

        _settings.SaveOpenAiKey(key);
        ApiKeyBox.Clear();
        KeyStateText.Text = "OpenAI key configured";
    }

    private void InitializeGeneralSettings()
    {
        _syncingModelSelection = true;
        try
        {
            RecordModelCombo.ItemsSource = TranscriptionModelCatalog.All;
            LibraryModelCombo.ItemsSource = TranscriptionModelCatalog.All;
            GeneralModelCombo.ItemsSource = TranscriptionModelCatalog.All;
            var selected = _settings.SelectedTranscriptionModel;
            RecordModelCombo.SelectedItem = selected;
            LibraryModelCombo.SelectedItem = selected;
            GeneralModelCombo.SelectedItem = selected;
            GeneralTermsBox.Text = string.Join(Environment.NewLine, _settings.GeneralTerms);
            UpdateModelDescriptions(selected);
        }
        finally
        {
            _syncingModelSelection = false;
        }
    }

    private void TranscriptionModelCombo_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_syncingModelSelection || sender is not ComboBox combo || combo.SelectedItem is not TranscriptionModelOption selected)
        {
            return;
        }

        _syncingModelSelection = true;
        try
        {
            RecordModelCombo.SelectedItem = selected;
            LibraryModelCombo.SelectedItem = selected;
            GeneralModelCombo.SelectedItem = selected;
            _settings.SaveGeneralSettings(selected.Id, _settings.GeneralTerms);
            UpdateModelDescriptions(selected);
            GeneralSettingsStateText.Text = $"Default model saved: {selected.DisplayName}";
        }
        finally
        {
            _syncingModelSelection = false;
        }
    }

    private void SaveGeneralButton_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            var terms = SettingsStore.ParseGeneralTerms(GeneralTermsBox.Text);
            var model = SelectedTranscriptionModel();
            _settings.SaveGeneralSettings(model.Id, terms);
            GeneralTermsBox.Text = string.Join(Environment.NewLine, terms);
            GeneralSettingsStateText.Text = $"Saved {terms.Count} term{(terms.Count == 1 ? "" : "s")} for every compatible transcription.";
        }
        catch (Exception ex)
        {
            MessageBox.Show(this, ex.Message, "Unable to save general settings", MessageBoxButton.OK, MessageBoxImage.Information);
        }
    }

    private async void CompressLibraryButton_Click(object sender, RoutedEventArgs e) =>
        await RunLibraryCompressionMigrationAsync();

    private TranscriptionModelOption SelectedTranscriptionModel() =>
        (TranscriptionModelOption?)RecordModelCombo.SelectedItem ?? _settings.SelectedTranscriptionModel;

    private void UpdateModelDescriptions(TranscriptionModelOption model)
    {
        var description = $"{model.CapabilitySummary}. {model.Description}";
        RecordModelDescription.Text = description;
        LibraryModelDescription.Text = description;
        GeneralModelDescription.Text = description;
    }

    private bool EnsureModelCanRun(TranscriptionModelOption model)
    {
        if (!model.RequiresOpenAiKey || _settings.HasOpenAiKey)
        {
            return true;
        }

        MessageBox.Show(
            this,
            $"{model.DisplayName} needs an OpenAI API key. Save the key in the Record tab first.",
            "OpenAI key required",
            MessageBoxButton.OK,
            MessageBoxImage.Information);
        return false;
    }

    private void RefreshButton_Click(object sender, RoutedEventArgs e) => RefreshDevices();

    private void LibraryRefreshButton_Click(object sender, RoutedEventArgs e) => RefreshLibrary();

    private void MainTabs_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (ReferenceEquals(e.Source, MainTabs) && MainTabs.SelectedIndex == 1)
        {
            FlushCaptureDraft();
            RefreshLibrary(SelectedLibraryMeeting()?.DirectoryPath);
        }
    }

    private void LibraryList_SelectionChanged(object sender, SelectionChangedEventArgs e) => RenderLibrarySelection(SelectedLibraryMeeting());

    private void OpenFolderButton_Click(object sender, RoutedEventArgs e)
    {
        if (_lastResult?.SessionDirectory is null || !Directory.Exists(_lastResult.SessionDirectory))
        {
            return;
        }

        OpenPath(_lastResult.SessionDirectory);
    }

    private void OpenRecordingButton_Click(object sender, RoutedEventArgs e)
    {
        if (_lastResult?.MixedPath is not null && File.Exists(_lastResult.MixedPath))
        {
            OpenPath(_lastResult.MixedPath);
        }
    }

    private void OpenMinutesButton_Click(object sender, RoutedEventArgs e)
    {
        if (_lastResult?.MinutesPath is not null && File.Exists(_lastResult.MinutesPath))
        {
            OpenPath(_lastResult.MinutesPath);
        }
    }

    private void OpenTranscriptButton_Click(object sender, RoutedEventArgs e)
    {
        if (_lastResult?.TranscriptPath is not null && File.Exists(_lastResult.TranscriptPath))
        {
            OpenPath(_lastResult.TranscriptPath);
        }
    }

    private void LibraryOpenFolderButton_Click(object sender, RoutedEventArgs e)
    {
        var item = SelectedLibraryMeeting();
        if (item is not null && Directory.Exists(item.DirectoryPath))
        {
            OpenPath(item.DirectoryPath);
        }
    }

    private void LibraryOpenRecordingButton_Click(object sender, RoutedEventArgs e)
    {
        var item = SelectedLibraryMeeting();
        if (item?.RecordingPath is not null && File.Exists(item.RecordingPath))
        {
            OpenPath(item.RecordingPath);
        }
    }

    private async void LibraryDeleteButton_Click(object sender, RoutedEventArgs e)
    {
        var item = SelectedLibraryMeeting();
        if (item is null || DeletionBlockedReason(item) is not null) return;

        if (!FlushCaptureDraft()) return;
        var deletion = new MeetingDeletionService(_library.RootDirectory);
        var dialog = new DeleteRecordingDialog(item, deletion) { Owner = this };
        if (dialog.ShowDialog() != true || dialog.Plan is not { } plan) return;

        // A modal confirmation pumps the dispatcher; check again in case work started or finished.
        if (DeletionBlockedReason(item) is { } reason)
        {
            MessageBox.Show(this, reason, "Recording is busy", MessageBoxButton.OK, MessageBoxImage.Information);
            return;
        }
        if (!FlushCaptureDraft()) return;

        var displayedInRecorder = IsDisplayedLastResult(item.DirectoryPath);
        if (SamePath(RecordCapturePanel.SessionDirectory, item.DirectoryPath))
            RecordCapturePanel.SetSession(null);

        var key = NormalizedPath(item.DirectoryPath);
        _deletingMeetingDirectory = item.DirectoryPath;
        _meetingJobs.Add(key, new MeetingJob("Deleting recording", "Moving to Recycle Bin"));
        LibraryActionStatus.Text = $"Moving \"{item.Topic}\" to the Recycle Bin...";
        UpdateUiState();
        try
        {
            var result = await Task.Run(() => deletion.Execute(plan));
            if (displayedInRecorder && result.Moved > 0)
            {
                _lastResult = null;
                ClearReviewNotes();
                RenderResult(null);
            }
            var movedText = $"{result.Moved} item{(result.Moved == 1 ? "" : "s")} moved to the Recycle Bin.";
            LibraryActionStatus.Text = result.Cancelled ? $"Deletion stopped. {movedText}" :
                result.Error is not null ? $"Deletion was not completed. {movedText}" : movedText;
            if (result.Error is not null)
                MessageBox.Show(this, $"{movedText}\n\nCould not delete:\n{result.Error}", "Deletion not completed",
                    MessageBoxButton.OK, MessageBoxImage.Error);
        }
        catch (Exception ex)
        {
            LibraryActionStatus.Text = "The recording could not be deleted.";
            MessageBox.Show(this, ex.Message, "Unable to delete recording", MessageBoxButton.OK, MessageBoxImage.Error);
        }
        finally
        {
            _meetingJobs.Remove(key);
            _deletingMeetingDirectory = null;
            if (displayedInRecorder) RenderResult(_lastResult);
            RefreshLibrary();
            UpdateUiState();
        }
    }

    private string? DeletionBlockedReason(MeetingLibraryItem? item)
    {
        if (item is null) return "Select a recording first.";
        if (_deletingMeetingDirectory is not null) return "Wait for the current deletion to finish.";
        if (_recorder.IsRecording || _isRecorderBusy) return "Stop recording or testing devices before deleting a recording.";
        if (_compressionMigrationActive) return "Wait for the saved-recording compression check to finish.";
        if (ScreenCaptureService.IsSelecting) return "Finish or cancel the screenshot first.";
        if (IsMeetingJobActive(item.DirectoryPath)) return "Wait for this recording's current job to finish.";
        if (!Directory.Exists(item.DirectoryPath)) return "This recording folder no longer exists. Refresh the Library.";
        return null;
    }

    private async void LibraryTranscribeButton_Click(object sender, RoutedEventArgs e)
    {
        var item = SelectedLibraryMeeting();
        if (item?.RecordingPath is null || !File.Exists(item.RecordingPath))
        {
            MessageBox.Show(this, "Select a saved meeting with a recording first.", "No recording", MessageBoxButton.OK, MessageBoxImage.Information);
            return;
        }

        var source = RecordingResultFromLibraryItem(item);
        var audioPath = source.MixedPath!;
        var model = SelectedTranscriptionModel();
        if (!EnsureModelCanRun(model))
        {
            return;
        }
        var apiKey = _settings.OpenAiKey;
        var notesModel = _settings.NotesModel;
        var generalTerms = _settings.GeneralTerms;
        string transcript = "";
        string? compressedAudioPath = null;
        string? generatedTopic = null;
        await RunMeetingJobAsync(
            source,
            "Creating transcript",
            onStarted: () =>
            {
                if (!IsSelectedLibraryMeeting(source.SessionDirectory))
                {
                    return;
                }

                LibraryTranscriptBox.Text = $"Preparing {model.DisplayName}...";
                LibraryMinutesBox.Text = "Transcript is being created. Notes are separate.";
            },
            action: async progress =>
            {
                var run = await _transcription.TranscribeAsync(
                    audioPath,
                    model,
                    generalTerms,
                    apiKey,
                    progress);
                transcript = run.Text;
                compressedAudioPath = run.CompressedAudioPath;
                if (MeetingArtifactStore.NeedsGeneratedTopic(source.Name))
                {
                    if (_settings.UseLocalTopicNaming)
                    {
                        generatedTopic = MeetingTopicFallback.FromTranscript(transcript, source.StartedAt);
                        progress.Report("Naming meeting locally");
                    }
                    else
                    {
                        try
                        {
                            generatedTopic = await _minutes.CreateTopicAsync(transcript, apiKey, notesModel, progress);
                        }
                        catch
                        {
                            generatedTopic = MeetingTopicFallback.FromTranscript(transcript, source.StartedAt);
                            progress.Report("Naming meeting locally");
                        }
                    }
                }
            },
            onSuccess: () =>
            {
                var result = MeetingArtifactStore.SaveTranscript(
                    source,
                    transcript,
                    model,
                    compressedAudioPath,
                    generalTerms,
                    generatedTopic);
                if (IsSelectedLibraryMeeting(source.SessionDirectory))
                {
                    LibraryTranscriptBox.Text = string.IsNullOrWhiteSpace(transcript) ? "(No text returned.)" : transcript.Trim();
                }

                ReplaceLastResultIfMatching(source.SessionDirectory, result);
                RefreshLibraryAfterJob(source.SessionDirectory, result.SessionDirectory);
            });
    }

    private async void LibraryCreateNotesButton_Click(object sender, RoutedEventArgs e)
    {
        var item = SelectedLibraryMeeting();
        var transcriptVersion = SelectedLibraryTranscriptVersion();
        if (item is null || transcriptVersion is null || !File.Exists(transcriptVersion.Path))
        {
            MessageBox.Show(this, "Create a transcript before generating notes.", "No transcript", MessageBoxButton.OK, MessageBoxImage.Information);
            return;
        }

        var source = RecordingResultFromLibraryItem(item, requireRecording: false, transcriptPath: transcriptVersion.Path);
        var transcriptPath = transcriptVersion.Path;
        var apiKey = _settings.OpenAiKey;
        var notesModel = _settings.NotesModel;
        string minutes = "";
        await RunMeetingJobAsync(
            source,
            "Creating notes",
            onStarted: () =>
            {
                if (IsSelectedLibraryMeeting(source.SessionDirectory))
                {
                    LibraryMinutesBox.Text = "Generating meeting notes...";
                }
            },
            action: async progress =>
            {
                var transcript = File.ReadAllText(transcriptPath);
                minutes = await _minutes.CreateMinutesAsync(transcript, apiKey, notesModel, progress);
            },
            onSuccess: () =>
            {
                var result = MeetingArtifactStore.SaveMinutes(source, minutes);
                if (IsSelectedLibraryMeeting(source.SessionDirectory))
                {
                    LibraryMinutesBox.Text = minutes.Trim();
                    LibraryTranscriptBox.Text = ReadTextPreview(result.TranscriptPath, "No transcript saved for this meeting.");
                }

                ReplaceLastResultIfMatching(source.SessionDirectory, result);
                RefreshLibraryAfterJob(source.SessionDirectory, result.SessionDirectory);
            });
    }

    private void LibraryOpenMinutesButton_Click(object sender, RoutedEventArgs e)
    {
        var item = SelectedLibraryMeeting();
        if (item?.MinutesPath is not null && File.Exists(item.MinutesPath))
        {
            OpenPath(item.MinutesPath);
        }
    }

    private void LibraryOpenTranscriptButton_Click(object sender, RoutedEventArgs e)
    {
        var transcriptVersion = SelectedLibraryTranscriptVersion();
        if (transcriptVersion is not null && File.Exists(transcriptVersion.Path))
        {
            OpenPath(transcriptVersion.Path);
        }
    }

    private void LibraryTranscriptVersionCombo_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_renderingLibrarySelection)
        {
            return;
        }

        RenderSelectedLibraryTranscript();
        UpdateLibrarySelectionState(SelectedLibraryMeeting());
    }

    private void DeviceCombo_SelectionChanged(object sender, SelectionChangedEventArgs e) => UpdateWarnings();

    private void Timer_Tick(object? sender, EventArgs e)
    {
        MicLevelBar.Value = Math.Min(1, Math.Sqrt(_recorder.MicrophoneLevel) * 3);
        SystemLevelBar.Value = Math.Min(1, Math.Sqrt(_recorder.SystemLevel) * 3);
        ElapsedText.Text = _recorder.Elapsed.ToString(@"mm\:ss");
    }

    private void RenderResult(RecordingResult? result)
    {
        RecordCapturePanel.SetSession(_recorder.ActiveSessionDirectory ?? result?.SessionDirectory);
        if (result is null)
        {
            ResultText.Text = "No recording yet.";
            UpdateLastRecordingButtons();
            return;
        }

        ResultText.Text =
            $"{result.Name}\n" +
            $"{result.Duration.TotalSeconds:F1}s · " +
            $"Recording: {FormatMetrics(result.Mixed)}\n" +
            $"Transcript: {SavedState(result.TranscriptPath)}\n" +
            $"Minutes: {SavedState(result.MinutesPath)}\n" +
            $"Folder: {result.SessionDirectory}";
        UpdateLastRecordingButtons();
    }

    private static string FormatMetrics(TrackMetrics metrics)
    {
        if (metrics.Path is null)
        {
            return "missing";
        }
        return $"{metrics.Duration.TotalSeconds:F1}s, peak {metrics.Peak:F3}, rms {metrics.Rms:F3}";
    }

    private static string SavedState(string? path) => !string.IsNullOrWhiteSpace(path) && File.Exists(path) ? "saved" : "not created";

    private string SelectedMicrophoneId() => ((AudioDeviceInfo?)MicrophoneCombo.SelectedItem)?.Id ?? string.Empty;

    private string SelectedOutputId() => ((AudioDeviceInfo?)OutputCombo.SelectedItem)?.Id ?? string.Empty;

    private void UpdateWarnings()
    {
        MicrophoneWarningText.Text = ((AudioDeviceInfo?)MicrophoneCombo.SelectedItem)?.Warning ?? "";
        OutputWarningText.Text = ((AudioDeviceInfo?)OutputCombo.SelectedItem)?.Warning ?? "";
    }

    private async Task RunRecorderActionAsync(Func<Task> action)
    {
        if (_isRecorderBusy || _recorder.IsRecording)
        {
            return;
        }

        _isRecorderBusy = true;
        UpdateUiState();
        try
        {
            await action();
        }
        catch (Exception ex)
        {
            MessageBox.Show(this, ex.Message, "ADsum", MessageBoxButton.OK, MessageBoxImage.Error);
        }
        finally
        {
            _isRecorderBusy = false;
            UpdateUiState();
        }
    }

    private async Task EnsureRecordingCompressedAsync(RecordingResult source)
    {
        if (source.MixedPath is null || !File.Exists(source.MixedPath))
        {
            return;
        }

        await RunMeetingJobAsync(
            source,
            "Compressing audio",
            onStarted: () =>
            {
                if (IsDisplayedLastResult(source.SessionDirectory))
                {
                    TranscriptStateText.Text = "Creating compressed MP3";
                }
            },
            action: async progress =>
            {
                await _compression.EnsureCompressedAsync(source.MixedPath, progress);
            },
            onSuccess: () =>
            {
                if (IsDisplayedLastResult(source.SessionDirectory))
                {
                    TranscriptStateText.Text = "Compressed MP3 ready";
                }
                RefreshLibraryAfterJob(source.SessionDirectory, source.SessionDirectory);
            });
    }

    private async Task RunLibraryCompressionMigrationAsync()
    {
        if (_compressionMigrationActive || _deletingMeetingDirectory is not null)
        {
            return;
        }

        _compressionMigrationActive = true;
        UpdateUiState();
        CompressionStateText.Text = "Checking saved recordings...";
        try
        {
            var acceptingProgress = 1;
            var progress = new Progress<string>(message =>
            {
                // Progress<T> posts callbacks to the WPF dispatcher. For a very fast idempotent
                // recheck, the final queued item message can otherwise run after the Ready text
                // below and make a completed migration look as though it is still active.
                if (Volatile.Read(ref acceptingProgress) == 1)
                {
                    CompressionStateText.Text = message;
                }
            });
            var result = await _compression.CompressLibraryAsync(_library.RootDirectory, progress);
            Volatile.Write(ref acceptingProgress, 0);
            CompressionStateText.Text = result.Failed == 0
                ? $"Ready: {result.Converted} MP3 files created, {result.Reused} already current, {result.Total} recordings checked."
                : $"Finished with {result.Failed} problem{(result.Failed == 1 ? "" : "s")}: {result.Converted} created, {result.Reused} already current. Originals were preserved.";
            RefreshLibrary(SelectedLibraryMeeting()?.DirectoryPath);
        }
        catch (Exception ex)
        {
            CompressionStateText.Text = $"Compression check stopped: {ex.Message}";
        }
        finally
        {
            _compressionMigrationActive = false;
            UpdateUiState();
        }
    }

    private async Task RunMeetingJobAsync(
        RecordingResult source,
        string operation,
        Action onStarted,
        Func<IProgress<string>, Task> action,
        Action onSuccess)
    {
        var key = NormalizedPath(source.SessionDirectory);
        if (_meetingJobs.TryGetValue(key, out var existingJob))
        {
            MessageBox.Show(
                this,
                $"This meeting is already busy: {existingJob.Operation}. You can start work on a different recording while it finishes.",
                "Meeting already processing",
                MessageBoxButton.OK,
                MessageBoxImage.Information);
            return;
        }

        var job = new MeetingJob(operation, "Starting");
        _meetingJobs.Add(key, job);

        try
        {
            onStarted();
            UpdateUiState();
            var progress = new Progress<string>(message =>
            {
                job.Status = message;
                UpdateUiState();
            });
            await Task.Run(() => action(progress));
            job.Status = "Done";
            UpdateUiState();
            RecordCapturePanel.Flush();
            onSuccess();
        }
        catch (OperationCanceledException)
        {
            job.Status = "Cancelled";
            UpdateUiState();
        }
        catch (Exception ex)
        {
            job.Status = "Failed";
            UpdateUiState();
            if (IsDisplayedLastResult(source.SessionDirectory))
            {
                TranscriptStateText.Text = "Failed";
            }
            MessageBox.Show(this, ex.Message, $"ADsum - {operation}", MessageBoxButton.OK, MessageBoxImage.Error);
        }
        finally
        {
            _meetingJobs.Remove(key);
            UpdateUiState();
        }
    }

    private void UpdateUiState()
    {
        UpdateHeaderState();

        var deleting = _deletingMeetingDirectory is not null;
        var recorderControlsEnabled = !deleting && !_isRecorderBusy && !_recorder.IsRecording;
        RefreshButton.IsEnabled = recorderControlsEnabled;
        TestButton.IsEnabled = recorderControlsEnabled;
        RecordButton.IsEnabled = recorderControlsEnabled;
        StopButton.IsEnabled = _recorder.IsRecording;
        SaveKeyButton.IsEnabled = true;
        SaveGeneralButton.IsEnabled = true;
        CompressLibraryButton.IsEnabled = !deleting && !_compressionMigrationActive;
        LibraryRefreshButton.IsEnabled = !deleting;
        LibraryList.IsEnabled = !deleting;

        UpdateLastRecordingButtons();
        RecordCapturePanel.SetBusy(deleting || _isRecorderBusy ||
            RecordCapturePanel.SessionDirectory is { } captureDirectory && IsMeetingJobActive(captureDirectory));
        LibraryCapturePanel.SetBusy(deleting || SelectedLibraryMeeting() is { } captureMeeting && IsMeetingJobActive(captureMeeting.DirectoryPath));
        UpdateVisibleLastJobStatus();
        UpdateLibrarySelectionState(SelectedLibraryMeeting());
    }

    private void UpdateHeaderState()
    {
        var recorderState = _recorder.IsRecording
            ? "Recording"
            : _isRecorderBusy
                ? "Testing devices"
                : "Idle";
        StateText.Text = _meetingJobs.Count switch
        {
            0 => recorderState,
            1 => $"{recorderState} - 1 background job",
            _ => $"{recorderState} - {_meetingJobs.Count} background jobs"
        };
    }

    private void UpdateLastRecordingButtons()
    {
        var result = _lastResult;
        var meetingIsBusy = _deletingMeetingDirectory is not null || result is not null && IsMeetingJobActive(result.SessionDirectory);
        TranscribeButton.IsEnabled = !meetingIsBusy && result?.MixedPath is not null && File.Exists(result.MixedPath);
        CreateNotesButton.IsEnabled = !meetingIsBusy && result?.TranscriptPath is not null && File.Exists(result.TranscriptPath);
        OpenFolderButton.IsEnabled = !meetingIsBusy && result is not null && Directory.Exists(result.SessionDirectory);
        OpenRecordingButton.IsEnabled = !meetingIsBusy && result?.MixedPath is not null && File.Exists(result.MixedPath);
        OpenTranscriptButton.IsEnabled = !meetingIsBusy && result?.TranscriptPath is not null && File.Exists(result.TranscriptPath);
        OpenMinutesButton.IsEnabled = !meetingIsBusy && result?.MinutesPath is not null && File.Exists(result.MinutesPath);
    }

    private void UpdateVisibleLastJobStatus()
    {
        if (_lastResult is not null && TryGetMeetingJob(_lastResult.SessionDirectory, out var job))
        {
            TranscriptStateText.Text = $"{job.Operation}: {job.Status}";
        }
    }

    private void ClearReviewNotes()
    {
        TranscriptStateText.Text = "Ready";
        TranscriptBox.Text = "Record audio, then create a transcript.";
        MinutesBox.Text = "Create a transcript, then create notes.";
    }

    private void RefreshLibrary(string? preferredDirectory = null)
    {
        if (_deletingMeetingDirectory is not null) return;
        var selectedDirectory = preferredDirectory ?? SelectedLibraryMeeting()?.DirectoryPath;
        var meetings = _library.GetMeetings();
        LibraryList.ItemsSource = meetings;
        LibraryCountText.Text = meetings.Count == 1 ? "1 meeting" : $"{meetings.Count} meetings";

        var selected = !string.IsNullOrWhiteSpace(selectedDirectory)
            ? meetings.FirstOrDefault(item => SamePath(item.DirectoryPath, selectedDirectory))
            : null;
        selected ??= meetings.FirstOrDefault();
        LibraryList.SelectedItem = selected;
        RenderLibrarySelection(selected);
    }

    private void RenderLibrarySelection(MeetingLibraryItem? item)
    {
        _renderingLibrarySelection = true;
        try
        {
        LibraryCapturePanel.SetSession(item?.DirectoryPath, readOnly: true);
        LibraryCapturePanel.RefreshEntries();
        if (item is null)
        {
            LibraryTitleText.Text = "No meetings found";
            LibraryDetailsText.Text = $"ADsum will list saved meetings from {_library.RootDirectory}.";
            LibraryMinutesBox.Text = "No meeting selected.";
            LibraryTranscriptBox.Text = "No meeting selected.";
            LibraryTranscriptVersionCombo.ItemsSource = null;
            SetLibraryButtons(false, false, false, false, false, false);
            UpdateLibrarySelectionState(null);
            return;
        }

        LibraryTitleText.Text = item.Topic;
        LibraryMinutesBox.Text = ReadTextPreview(item.MinutesPath, "No meeting minutes saved for this meeting.");
        LibraryTranscriptVersionCombo.ItemsSource = item.TranscriptVersions;
        LibraryTranscriptVersionCombo.SelectedItem = item.TranscriptVersions.FirstOrDefault();
        RenderSelectedLibraryTranscript();
        UpdateLibrarySelectionState(item);
        }
        finally
        {
            _renderingLibrarySelection = false;
        }
    }

    private void UpdateLibrarySelectionState(MeetingLibraryItem? item)
    {
        var blockedReason = DeletionBlockedReason(item);
        LibraryDeleteButton.IsEnabled = blockedReason is null;
        LibraryDeleteButton.ToolTip = blockedReason ?? "Move this recording and its saved files to the Recycle Bin";
        LibraryContinueNotesButton.IsEnabled = _deletingMeetingDirectory is null && item is not null && !_recorder.IsRecording && !_isRecorderBusy && !IsMeetingJobActive(item.DirectoryPath);
        if (item is null)
        {
            SetLibraryButtons(false, false, false, false, false, false);
            return;
        }

        var meetingIsBusy = _deletingMeetingDirectory is not null || IsMeetingJobActive(item.DirectoryPath);
        var selectedTranscript = SelectedLibraryTranscriptVersion();
        RenderLibraryDetails(item);
        SetLibraryButtons(
            !meetingIsBusy && Directory.Exists(item.DirectoryPath),
            !meetingIsBusy && item.RecordingPath is not null && File.Exists(item.RecordingPath),
            !meetingIsBusy && item.RecordingPath is not null && File.Exists(item.RecordingPath),
            !meetingIsBusy && selectedTranscript is not null && File.Exists(selectedTranscript.Path),
            !meetingIsBusy && item.MinutesPath is not null && File.Exists(item.MinutesPath),
            !meetingIsBusy && selectedTranscript is not null && File.Exists(selectedTranscript.Path));
    }

    private void RenderLibraryDetails(MeetingLibraryItem item)
    {
        var details =
            $"{item.DateText}\n" +
            $"{item.DurationText}\n" +
            $"{item.FileSummary}\n" +
            $"Compressed MP3: {(item.HasCompressedRecording ? Path.GetFileName(item.CompressedRecordingPath) : "pending")}\n" +
            $"{item.DirectoryPath}";
        if (TryGetMeetingJob(item.DirectoryPath, out var job))
        {
            details += $"\n\n{job.Operation}: {job.Status}";
        }

        LibraryDetailsText.Text = details;
    }

    private MeetingLibraryItem? SelectedLibraryMeeting() => (MeetingLibraryItem?)LibraryList.SelectedItem;

    private TranscriptVersion? SelectedLibraryTranscriptVersion() =>
        (TranscriptVersion?)LibraryTranscriptVersionCombo.SelectedItem;

    private void RenderSelectedLibraryTranscript()
    {
        var selected = SelectedLibraryTranscriptVersion();
        LibraryTranscriptBox.Text = ReadTextPreview(
            selected?.Path,
            "No transcript saved for this meeting. Choose a model and create one.");
    }

    private void SetLibraryButtons(bool folder, bool recording, bool transcribe, bool createNotes, bool minutes, bool transcript)
    {
        LibraryOpenFolderButton.IsEnabled = folder;
        LibraryOpenRecordingButton.IsEnabled = recording;
        LibraryTranscribeButton.IsEnabled = transcribe;
        LibraryCreateNotesButton.IsEnabled = createNotes;
        LibraryOpenMinutesButton.IsEnabled = minutes;
        LibraryOpenTranscriptButton.IsEnabled = transcript;
    }

    private bool ReplaceLastResultIfMatching(string originalDirectory, RecordingResult result)
    {
        if (!IsDisplayedLastResult(originalDirectory))
        {
            return false;
        }

        _lastResult = result;
        RecordCapturePanel.MoveSession(originalDirectory, result.SessionDirectory);
        LibraryCapturePanel.MoveSession(originalDirectory, result.SessionDirectory);
        RenderResult(result);
        return true;
    }

    private void RefreshLibraryAfterJob(string originalDirectory, string completedDirectory)
    {
        RecordCapturePanel.MoveSession(originalDirectory, completedDirectory);
        LibraryCapturePanel.MoveSession(originalDirectory, completedDirectory);
        var selectedDirectory = SelectedLibraryMeeting()?.DirectoryPath;
        var preferredDirectory = string.IsNullOrWhiteSpace(selectedDirectory) || SamePath(selectedDirectory, originalDirectory)
            ? completedDirectory
            : selectedDirectory;
        RefreshLibrary(preferredDirectory);
    }

    private bool IsDisplayedLastResult(string directory) =>
        _lastResult is not null && SamePath(_lastResult.SessionDirectory, directory);

    private bool IsSelectedLibraryMeeting(string directory) =>
        SamePath(SelectedLibraryMeeting()?.DirectoryPath, directory);

    private bool IsMeetingJobActive(string directory) =>
        _meetingJobs.ContainsKey(NormalizedPath(directory));

    private bool TryGetMeetingJob(string directory, out MeetingJob job) =>
        _meetingJobs.TryGetValue(NormalizedPath(directory), out job!);

    private static string NormalizedPath(string path) =>
        Path.GetFullPath(path).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);

    private static string ReadTextPreview(string? path, string missingText)
    {
        if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
        {
            return missingText;
        }

        try
        {
            return File.ReadAllText(path);
        }
        catch (Exception ex)
        {
            return $"Unable to read file: {ex.Message}";
        }
    }

    private static RecordingResult RecordingResultFromLibraryItem(
        MeetingLibraryItem item,
        bool requireRecording = true,
        string? transcriptPath = null)
    {
        TrackMetrics mixedMetrics;
        string? mixedPath;
        if (item.RecordingPath is not null && File.Exists(item.RecordingPath))
        {
            mixedPath = item.RecordingPath;
            mixedMetrics = MeetingRecorder.MeasureWaveFile(item.RecordingPath);
        }
        else if (requireRecording)
        {
            throw new FileNotFoundException("Saved recording was not found.", item.RecordingPath);
        }
        else
        {
            mixedPath = null;
            mixedMetrics = new TrackMetrics(null, TimeSpan.Zero, 0, 0);
        }

        return new RecordingResult(
            item.Topic,
            item.DirectoryPath,
            item.StartedAt ?? item.LastWriteTime,
            mixedMetrics.Duration,
            null,
            null,
            mixedPath,
            transcriptPath ?? item.TranscriptPath,
            item.MinutesPath,
            new TrackMetrics(null, TimeSpan.Zero, 0, 0),
            new TrackMetrics(null, TimeSpan.Zero, 0, 0),
            mixedMetrics);
    }

    private static bool SamePath(string? first, string? second)
    {
        if (string.IsNullOrWhiteSpace(first) || string.IsNullOrWhiteSpace(second))
        {
            return false;
        }

        return string.Equals(
            Path.GetFullPath(first).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar),
            Path.GetFullPath(second).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar),
            StringComparison.OrdinalIgnoreCase);
    }

    private static void OpenPath(string path)
    {
        Process.Start(new ProcessStartInfo
        {
            FileName = path,
            UseShellExecute = true
        });
    }

    protected override void OnClosed(EventArgs e)
    {
        _transcription.Dispose();
        try
        {
            _recorder.Dispose();
        }
        catch
        {
            // Closing the app should still terminate its local inference worker.
        }
        finally
        {
            _recordingResources.EndRecording();
            base.OnClosed(e);
        }
    }

    protected override void OnClosing(System.ComponentModel.CancelEventArgs e)
    {
        if (_deletingMeetingDirectory is not null || ScreenCaptureService.IsSelecting || !FlushCaptureDraft()) e.Cancel = true;
        base.OnClosing(e);
    }

    private bool FlushCaptureDraft()
    {
        try { RecordCapturePanel.Flush(); return true; }
        catch (Exception ex)
        {
            MessageBox.Show(this, $"Your note could not be saved. Your text is still in the notes box.\n\n{ex.Message}",
                "Note not saved", MessageBoxButton.OK, MessageBoxImage.Error);
            return false;
        }
    }

    private void LibraryContinueNotesButton_Click(object sender, RoutedEventArgs e)
    {
        if (SelectedLibraryMeeting() is not { } item || _recorder.IsRecording || !FlushCaptureDraft()) return;
        try
        {
            _lastResult = RecordingResultFromLibraryItem(item, requireRecording: false);
            RenderResult(_lastResult);
            MinutesBox.Text = ReadTextPreview(item.MinutesPath, "No minutes saved.");
            TranscriptBox.Text = ReadTextPreview(item.TranscriptPath, "Create a transcript to find notes in it.");
            MainTabs.SelectedIndex = 0;
            RecordReviewTabs.SelectedIndex = 0;
            UpdateUiState();
        }
        catch (Exception ex) { MessageBox.Show(this, ex.Message, "Unable to open meeting notes"); }
    }

    private void FindCaptureInTranscript(TextBox box, TabControl tabs, double seconds)
    {
        var position = SessionCaptureStore.FindTranscriptPosition(box.Text, seconds);
        if (position < 0)
        {
            MessageBox.Show(this, "Create or select a timestamped transcript for this meeting first.",
                "Transcript not available", MessageBoxButton.OK, MessageBoxImage.Information);
            return;
        }
        tabs.SelectedIndex = 2;
        box.Focus();
        var end = box.Text.IndexOf('\n', position);
        box.Select(position, (end < 0 ? box.Text.Length : end) - position);
        box.ScrollToLine(box.GetLineIndexFromCharacterIndex(position));
    }

    private sealed class MeetingJob(string operation, string status)
    {
        public string Operation { get; } = operation;

        public string Status { get; set; } = status;
    }
}
