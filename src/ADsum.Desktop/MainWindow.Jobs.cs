using System.IO;
using System.Windows;
using ADsum.Desktop.Services;

namespace ADsum.Desktop;

public partial class MainWindow
{
    private sealed class MeetingJob(string status, bool userRequested)
    {
        public string Status { get; set; } = status;
        public bool UserRequested { get; } = userRequested;
    }

    private async void TranscribeButton_Click(object sender, RoutedEventArgs e)
    {
        if (_lastResult is { } result) await TranscribeAsync(result);
    }

    private async void LibraryTranscribeButton_Click(object sender, RoutedEventArgs e)
    {
        if (SelectedMeeting is { IsReadOnly: false } item && !BrowsingPrevious) await TranscribeAsync(SourceFor(item, SelectedVersion?.Path));
    }

    private async void CreateNotesButton_Click(object sender, RoutedEventArgs e)
    {
        if (_lastResult is { } result) await CreateNotesAsync(result);
    }

    private async void LibraryCreateNotesButton_Click(object sender, RoutedEventArgs e)
    {
        if (SelectedMeeting is { IsReadOnly: false } item && !BrowsingPrevious && SelectedVersion is { } version)
        {
            await CreateNotesAsync(SourceFor(item, version.Path));
        }
    }

    private async Task TranscribeAsync(RecordingResult source)
    {
        if (source.MixedPath is not { } audioPath) return;
        var model = _settings.SelectedTranscriptionModel;
        var apiKey = model.RequiresOpenAiKey ? _settings.OpenAiKey : null;
        if (model.RequiresOpenAiKey && string.IsNullOrWhiteSpace(apiKey))
        {
            ShowKeySetup(forLive: false);
            return;
        }
        var notesModel = _settings.NotesModel;
        var generalTerms = _settings.GeneralTerms;
        var localTitle = _settings.UseLocalTopicNaming || string.IsNullOrWhiteSpace(apiKey);
        string transcript = "";
        await RunMeetingJobAsync(source, "Creating transcript", async progress =>
        {
            var run = await _transcription.TranscribeAsync(audioPath, model, generalTerms, apiKey, progress);
            transcript = run.Text;
            string? topic = null;
            if (MeetingArtifactStore.NeedsGeneratedTopic(source.Name))
            {
                if (!localTitle)
                {
                    try
                    {
                        topic = await _minutes.CreateTopicAsync(transcript, apiKey, notesModel, progress);
                    }
                    catch (Exception ex) when (ex is not OperationCanceledException)
                    {
                        progress.Report("Naming meeting locally");
                    }
                }
                topic ??= MeetingTopicFallback.FromTranscript(transcript, source.StartedAt);
            }
            return MeetingArtifactStore.SaveTranscript(source, transcript, model, run.CompressedAudioPath, generalTerms, topic);
        }, result =>
        {
            if (ReplaceLastResult(source, result))
            {
                ReviewSearch.Load(transcript.Trim(), true);
                TranscriptStateText.Text = $"Saved with {model.DisplayName}";
                ReviewTabs.SelectedIndex = 0;
            }
            if (SamePath(SelectedMeeting?.DirectoryPath, source.SessionDirectory))
            {
                LibraryTabs.SelectedIndex = 0;
                _preferredVersion = result.TranscriptPath;
            }
        });
    }

    private async Task CreateNotesAsync(RecordingResult source)
    {
        if (source.TranscriptPath is not { } transcriptPath) return;
        var apiKey = _settings.OpenAiKey;
        if (string.IsNullOrWhiteSpace(apiKey))
        {
            ShowKeySetup(forLive: false);
            return;
        }
        var notesModel = _settings.NotesModel;
        string minutes = "";
        string transcript = "";
        await RunMeetingJobAsync(source, "Creating minutes", async progress =>
        {
            transcript = await File.ReadAllTextAsync(transcriptPath);
            minutes = await _minutes.CreateMinutesAsync(transcript, apiKey, notesModel, progress);
            return MeetingArtifactStore.SaveMinutes(source, minutes);
        }, result =>
        {
            if (ReplaceLastResult(source, result))
            {
                ReviewSearch.Load(MeetingArtifactStore.TranscriptBody(transcript), true);
                MinutesBox.Text = minutes.Trim();
                TranscriptStateText.Text = "Meeting minutes saved";
                ReviewTabs.SelectedIndex = 1;
            }
            if (SamePath(SelectedMeeting?.DirectoryPath, source.SessionDirectory))
            {
                LibraryTabs.SelectedIndex = 1;
                _preferredVersion = result.TranscriptPath;
            }
        });
    }

    private bool ReplaceLastResult(RecordingResult source, RecordingResult result)
    {
        if (!SamePath(_lastResult?.SessionDirectory, source.SessionDirectory)) return false;
        _lastResult = result;
        ResultText.Text = result.Name;
        ResultText.ToolTip = result.SessionDirectory;
        return true;
    }

    private async Task EnsureRecordingCompressedAsync(RecordingResult source)
    {
        if (source.MixedPath is null) return;
        var savedMessage = TranscriptStateText.Text;
        await RunMeetingJobAsync(source, "Preparing MP3", async progress =>
        {
            await _compression.EnsureCompressedAsync(source.MixedPath, progress);
            return source;
        }, _ => { }, savedMessage);
    }

    private async Task RunMeetingJobAsync(RecordingResult source, string operation,
        Func<IProgress<string>, Task<RecordingResult>> action, Action<RecordingResult> onSuccess, string? savedMessage = null)
    {
        var key = source.SessionDirectory;
        if (!AppPaths.IsWritableMeeting(key, _library.RootDirectory) || _deleting is not null ||
            (savedMessage is null && (IsEditingBusy || _compressionMigrationActive || !FlushDraft()))) return;
        var job = new MeetingJob(operation, userRequested: savedMessage is null);
        if (!_meetingJobs.TryAdd(key, job)) return;
        if (savedMessage is null) StopPlayback();
        void Report(string message)
        {
            if (_closed || !_meetingJobs.TryGetValue(key, out var current) || current != job) return;
            job.Status = message;
            if (savedMessage is null && SamePath(_lastResult?.SessionDirectory, key))
            {
                TranscriptStateText.Text = message;
            }
            UpdateLibrarySelectionState();
        }
        try
        {
            Report(operation);
            UpdateUiState();
            var progress = new Progress<string>(Report);
            var result = await Task.Run(() => action(progress));
            if (_closed) return;
            MoveCaptureSession(key, result.SessionDirectory);
            onSuccess(result);
            RefreshLibraryAfterJob(key, result.SessionDirectory);
        }
        catch (OperationCanceledException)
        {
            Report("Cancelled");
        }
        catch (Exception ex)
        {
            if (savedMessage is not null)
            {
                if (SamePath(_lastResult?.SessionDirectory, key))
                {
                    TranscriptStateText.Text = $"{savedMessage.TrimEnd('.')} · MP3 unavailable. See General.";
                }
                CompressionStateText.Text = $"WAV saved. {ex.Message} Choose Check library to retry.";
            }
            else
            {
                Report($"{operation} failed");
                ShowError(ex.Message, operation);
            }
        }
        finally
        {
            _meetingJobs.Remove(key);
            UpdateUiState();
        }
    }
}
