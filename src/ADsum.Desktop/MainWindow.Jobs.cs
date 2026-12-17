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
        if (_lastResult is { } result) await ProcessRecordingAsync(result, RecordModelCombo);
    }

    private async void LibraryTranscribeButton_Click(object sender, RoutedEventArgs e)
    {
        if (SelectedMeeting is { IsReadOnly: false } item && !BrowsingPrevious)
            await ProcessRecordingAsync(SourceFor(item, SelectedVersion?.Path), LibraryModelCombo);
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

    private async Task ProcessRecordingAsync(RecordingResult source, System.Windows.Controls.ComboBox selector)
    {
        if (selector.SelectedItem is not TranscriptionModelOption model ||
            (selector.Tag as string) != source.LiveDraftPath) return;
        await ProcessModelAsync(source, model);
    }

    private async Task<RecordingResult> NameRecordingAsync(RecordingResult source, LiveDraft? draft, bool canRename)
    {
        var savedMessage = TranscriptStateText.Text;
        var named = source;
        var allowSamples = _settings.OpenAiSampleTitles;
        var key = source.NeedsTitle && !_settings.UseLocalTopicNaming && (draft is not null || allowSamples)
            ? _settings.OpenAiKey : null;
        var model = _settings.TitleModel;
        await RunMeetingJobAsync(source, "Naming recording", async progress =>
        {
            if (!source.NeedsTitle)
                return MeetingArtifactStore.ApplyTitle(source, new MeetingTitle(source.Name), canRename);

            var words = draft is null ? "" : string.Join('\n', draft.Lines.Select(line => line.Text));
            var fromLive = MeetingTopicFallback.HasSubject(words);
            if (!fromLive && source.MixedPath is { } path)
                words = await _transcription.ReadTitleSampleAsync(path, progress);

            var title = await _minutes.SuggestTitleAsync(words, source.StartedAt,
                fromLive || allowSamples ? key : null, model, progress, partial: fromLive && draft!.IsPartial);
            return MeetingArtifactStore.ApplyTitle(source, title, canRename);
        }, result =>
        {
            named = result;
            if (ReplaceLastResult(source, result))
                TranscriptStateText.Text = savedMessage;
        }, savedMessage, naming: true);
        return named;
    }

    private async Task ProcessModelAsync(RecordingResult source, TranscriptionModelOption model, bool automatic = false)
    {
        if (model == TranscriptionModelCatalog.LiveSpeakers)
        {
            if (source.LiveDraftPath is null) return;
            LabeledLiveText? labeled = null;
            await RunMeetingJobAsync(source, "Labeling speakers", async progress =>
            {
                labeled = await _transcription.DiarizeLiveAsync(source, progress);
                return MeetingArtifactStore.SaveLiveSpeakers(source, labeled);
            }, result =>
            {
                var message = labeled!.Partial ? "Speakers added to the partial draft" :
                    labeled.Unclear > 0 ? $"Speakers added · {labeled.Unclear} unclear passages" :
                    "Speakers added locally · Original live words kept";
                var preview = labeled.Partial ? "Partial draft. Some speech may be missing.\n\n" + labeled.Text : labeled.Text;
                ShowCompletedTranscript(source, result, preview, message);
            });
            return;
        }
        if (source.MixedPath is not { } audioPath) return;
        var apiKey = model.RequiresOpenAiKey ? _settings.OpenAiKey : null;
        if (model.RequiresOpenAiKey && string.IsNullOrWhiteSpace(apiKey))
        {
            ShowKeySetup(forLive: false);
            if (automatic)
            {
                TranscriptStateText.Text = "Audio saved. Add an OpenAI key in General, then click Transcribe.";
                _closeAfterSave = false;
                await EnsureRecordingCompressedAsync(source);
            }
            return;
        }
        if (automatic && !_hasLiveText && SamePath(_lastResult?.SessionDirectory, source.SessionDirectory))
            ReviewSearch.Load("Transcribing the saved recording…", false);
        var titleModel = _settings.TitleModel;
        var generalTerms = _settings.GeneralTerms;
        var titleKey = _settings.UseLocalTopicNaming ? null : apiKey;
        string transcript = "";
        await RunMeetingJobAsync(source, "Creating transcript", async progress =>
        {
            var run = await _transcription.TranscribeAsync(audioPath, model, generalTerms, apiKey, progress);
            transcript = run.Text;
            var titled = await _minutes.NameFromTranscriptAsync(source, transcript, titleKey, titleModel, progress);
            return MeetingArtifactStore.SaveTranscript(titled, transcript, model, run.CompressedAudioPath, generalTerms);
        }, result => ShowCompletedTranscript(source, result, transcript.Trim(), $"Saved with {model.DisplayName}"),
            newRecording: automatic);
    }

    private void ShowCompletedTranscript(RecordingResult source, RecordingResult result, string text, string message)
    {
        if (ReplaceLastResult(source, result))
        {
            ReviewSearch.Load(text, true);
            TranscriptStateText.Text = File.Exists(Path.Combine(result.SessionDirectory, MeetingArtifactStore.WarningFileName))
                ? "Transcript saved · Recording interrupted. Check the audio." : message;
            ReviewTabs.SelectedIndex = 0;
        }
        if (SamePath(SelectedMeeting?.DirectoryPath, source.SessionDirectory))
        {
            LibraryTabs.SelectedIndex = 0;
            _preferredVersion = result.TranscriptPath;
        }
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
        Func<IProgress<string>, Task<RecordingResult>> action, Action<RecordingResult> onSuccess,
        string? savedMessage = null, bool newRecording = false, bool naming = false)
    {
        var key = source.SessionDirectory;
        // A library check takes a snapshot before a new recording exists.
        // Its work on older meetings must not suppress the automatic job.
        if (!AppPaths.IsWritableMeeting(key, _library.RootDirectory) || _deleting is not null ||
            (savedMessage is null && (IsEditingBusy || (_compressionMigrationActive && !newRecording) || !FlushDraft())))
        {
            if (SamePath(_lastResult?.SessionDirectory, key))
                TranscriptStateText.Text = "Audio saved. Finish other work, then click Transcribe.";
            _closeAfterSave = false;
            return;
        }
        var job = new MeetingJob(operation, userRequested: savedMessage is null);
        if (!_meetingJobs.TryAdd(key, job)) return;
        if (savedMessage is null) StopPlayback();
        void Report(string message)
        {
            if (_closed || !_meetingJobs.TryGetValue(key, out var current) || current != job) return;
            job.Status = message;
            if ((savedMessage is null || naming) && SamePath(_lastResult?.SessionDirectory, key))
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
            if (naming)
            {
                if (SamePath(_lastResult?.SessionDirectory, key))
                    TranscriptStateText.Text = $"{savedMessage} · Title unavailable";
            }
            else if (savedMessage is not null)
            {
                if (SamePath(_lastResult?.SessionDirectory, key))
                {
                    TranscriptStateText.Text = $"{savedMessage.TrimEnd('.')} · MP3 unavailable. See General.";
                }
                CompressionStateText.Text = $"WAV saved. {ex.Message} Choose Check library to retry.";
            }
            else
            {
                _closeAfterSave = false;
                Report($"{operation} failed · Audio saved");
                if (SamePath(_lastResult?.SessionDirectory, key) && !_hasLiveText && source.TranscriptPath is null)
                    ReviewSearch.Load("The recording is saved. Click Transcribe to try again.", false);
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
