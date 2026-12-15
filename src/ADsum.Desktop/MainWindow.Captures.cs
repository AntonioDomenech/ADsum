using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using ADsum.Desktop.Services;

namespace ADsum.Desktop;

public partial class MainWindow
{
    private CapturePanel? _editor;
    private CapturePanel? _notebook;
    private string? _deleting;
    private bool BrowsingPrevious => LibrarySource.SelectedIndex == 1;
    private bool IsEditingBusy => _editor?.IsAttaching == true || ScreenCaptureService.IsSelecting;

    private CapturePanel Editor()
    {
        if (_editor is not null) return _editor;
        _editor = new CapturePanel
        {
            RecordingOffset = () => _recorder.IsRecording ? _recorder.Elapsed : null
        };
        _editor.ActivityChanged += UpdateUiState;
        _editor.EntriesChanged += InvalidateLibrary;
        _editor.FindTranscript += seconds =>
        {
            if (_phase == RecorderPhase.Recording)
            {
                var line = _liveLines.LastOrDefault(line => line.Offset.TotalSeconds <= seconds);
                if (line is not null)
                {
                    _follow = false;
                    FollowButton.Visibility = Visibility.Visible;
                    LiveList.ScrollIntoView(line);
                    LiveList.SelectedItem = line;
                }
                else ShowError("No matching live text yet. You can also use this after transcription.", "Find in transcript");
                return;
            }
            JumpToTurn(ReviewSearch, ReviewTabs, seconds);
        };
        return _editor;
    }

    private void EditMeeting(string directory, bool recording)
    {
        var editor = Editor();
        editor.SetSession(directory);
        var target = recording ? LiveCaptureHost : ReviewCaptureHost;
        var other = recording ? ReviewCaptureHost : LiveCaptureHost;
        other.Content = null;
        target.Content = editor;
    }

    private bool FlushDraft()
    {
        try { _editor?.Flush(); return true; }
        catch (Exception ex)
        {
            ShowError($"Your text is still in the notes box. Please save it before leaving this meeting.\n\n{ex.Message}",
                "Draft not saved");
            return false;
        }
    }

    private void MoveCaptureSession(string oldDirectory, string newDirectory)
    {
        _editor?.MoveSession(oldDirectory, newDirectory);
        _notebook?.MoveSession(oldDirectory, newDirectory);
    }

    private void LibraryTabs_Changed(object sender, SelectionChangedEventArgs e)
    {
        if (!IsInitialized || e.Source != LibraryTabs || _renderingLibrarySelection) return;
        UpdateLibrarySelectionState();
        RefreshNotebook();
    }

    private void RefreshNotebook()
    {
        if (LibraryTabs.SelectedIndex != 2 || SelectedMeeting is not { } item) return;
        if (_notebook is null)
        {
            _notebook = new CapturePanel();
            _notebook.FindTranscript += seconds => JumpToTurn(LibraryFind, LibraryTabs, seconds);
            LibraryCaptureHost.Content = _notebook;
        }
        // Reload on every visit, including a draft saved since this meeting was selected.
        _notebook.SetSession(null, readOnly: true);
        _notebook.SetSession(item.DirectoryPath, readOnly: true, protectedLibrary: item.IsReadOnly);
        _notebook.SetBusy(_meetingJobs.ContainsKey(item.DirectoryPath) || _deleting is not null);
    }

    private void JumpToTurn(TranscriptSearch search, TabControl tabs, double seconds)
    {
        var position = SessionCaptureStore.FindTranscriptPosition(search.Document, seconds);
        if (position < 0)
        {
            ShowError("Select a timestamped transcript for this meeting first.", "No matching turn");
            return;
        }
        tabs.SelectedIndex = 0;
        var end = search.Document.IndexOf('\n', position);
        search.JumpTo(position, (end < 0 ? search.Document.Length : end) - position);
    }

    protected override void OnPreviewKeyDown(KeyEventArgs e)
    {
        var library = MainTabs.SelectedIndex == 1 && SelectedMeeting is not null;
        var review = MainTabs.SelectedIndex == 0 && ReviewPane.Visibility == Visibility.Visible;
        if (library || review)
        {
            var tabs = library ? LibraryTabs : ReviewTabs;
            var search = library ? LibraryFind : ReviewSearch;
            if (e.Key == Key.F && Keyboard.Modifiers == ModifierKeys.Control)
            {
                tabs.SelectedIndex = 0;
                Dispatcher.InvokeAsync(search.FocusSearch, System.Windows.Threading.DispatcherPriority.Input);
                e.Handled = true;
            }
            else if (e.Key == Key.F3 && tabs.SelectedIndex == 0)
            {
                search.Navigate(Keyboard.Modifiers.HasFlag(ModifierKeys.Shift) ? -1 : 1);
                e.Handled = true;
            }
        }
        base.OnPreviewKeyDown(e);
    }

    private void LibraryContinueNotesButton_Click(object sender, RoutedEventArgs e)
    {
        if (SelectedMeeting is not { IsReadOnly: false } item || !CanEdit(item) || !FlushDraft()) return;
        var source = SourceFor(item, SelectedVersion?.Path);
        var transcript = LibraryFind.Document;
        var minutes = LibraryMinutesBox.Text;
        // Switching to the recorder must not discard a title for the next
        // meeting or refresh the library while copying the selected preview.
        MainTabs.SelectedIndex = 0;
        ShowRecording(source, null, "Editing personal notes", editingNotes: true);
        ReviewSearch.Load(transcript, source.TranscriptPath is not null);
        MinutesBox.Text = minutes;
        ReviewTabs.SelectedIndex = 2;
        UpdateUiState();
    }

    private bool CanEdit(MeetingLibraryItem item) =>
        !BrowsingPrevious && !item.IsReadOnly && _phase == RecorderPhase.Idle && !_closeAfterSave &&
        _deleting is null && !_compressionMigrationActive && !IsEditingBusy &&
        !_meetingJobs.ContainsKey(item.DirectoryPath) && AppPaths.IsWritableMeeting(item.DirectoryPath, _library.RootDirectory);

    private async void LibraryDeleteButton_Click(object sender, RoutedEventArgs e)
    {
        if (SelectedMeeting is not { } item || !CanEdit(item) || !FlushDraft()) return;
        StopPlayback();
        var deletion = new MeetingDeletionService(_library.RootDirectory);
        var dialog = new DeleteRecordingDialog(item, deletion) { Owner = this };
        if (dialog.ShowDialog() != true || dialog.Plan is not { } plan || !CanEdit(item) ||
            !SamePath(SelectedMeeting?.DirectoryPath, item.DirectoryPath) || !FlushDraft()) return;

        _deleting = item.DirectoryPath;
        _libraryScan?.Cancel();
        _previewRead?.Cancel();
        _meetingJobs.Add(_deleting, new MeetingJob("Moving to Recycle Bin…", true));
        UpdateUiState();
        try
        {
            var result = await Task.Run(() => deletion.Execute(plan));
            if (result.Moved > 0 && SamePath(_lastResult?.SessionDirectory, item.DirectoryPath))
            {
                _editor?.SetSession(null);
                BeginSessionDisplay();
            }
            var moved = $"{result.Moved} item{(result.Moved == 1 ? "" : "s")} moved to the Recycle Bin.";
            var message = result.Cancelled ? $"Stopped. {moved}" : moved;
            if (result.Error is not null) ShowError($"{moved}\n\n{result.Error}", "Deletion incomplete");
            LibraryActionStatus.Text = message;
            LibraryActionStatus.Visibility = Visibility.Visible;
        }
        catch (Exception ex) { ShowError(ex.Message, "Unable to delete recording"); }
        finally
        {
            _meetingJobs.Remove(item.DirectoryPath);
            _deleting = null;
            InvalidateLibrary();
            UpdateUiState();
        }
    }
}
