using System.IO;
using System.Windows;
using System.Windows.Controls;
using ADsum.Desktop.Services;

namespace ADsum.Desktop;

public partial class MainWindow
{
    private CancellationTokenSource? _libraryScan;
    private CancellationTokenSource? _previewRead;
    private IReadOnlyList<MeetingLibraryItem> _meetings = [];
    private bool _libraryDirty = true;
    private bool _renderingLibrarySelection;
    private string? _preferredDirectory;
    private string? _preferredVersion;
    private MeetingLibraryItem? SelectedMeeting => LibraryList.SelectedItem as MeetingLibraryItem;
    private TranscriptVersion? SelectedVersion => LibraryTranscriptVersionCombo.SelectedItem as TranscriptVersion;

    private void MainTabs_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (!ReferenceEquals(e.Source, MainTabs) || !IsInitialized) return;
        UpdateRecordingShortcut();
        if (MainTabs.SelectedIndex != 2)
        {
            _setupForLive = false;
            SaveKeyButton.Content = "Save key";
            ApiKeyBox.Clear();
        }
        if (MainTabs.SelectedIndex == 1 && _libraryDirty)
        {
            _ = RefreshLibraryAsync();
        }
        else if (MainTabs.SelectedIndex == 0)
        {
            FollowLiveIfVisible();
        }
    }

    private async void LibraryRefreshButton_Click(object sender, RoutedEventArgs e) => await RefreshLibraryAsync();

    private void RefreshLibraryAfterJob(string original, string completed)
    {
        var selected = SelectedMeeting?.DirectoryPath;
        _preferredDirectory = selected is null || SamePath(selected, original) ? completed : selected;
        InvalidateLibrary();
    }

    private void InvalidateLibrary()
    {
        _libraryDirty = true;
        if (MainTabs.SelectedIndex == 1 && !_closed)
        {
            _ = RefreshLibraryAsync();
        }
        else
        {
            _libraryScan?.Cancel();
        }
    }

    private async Task RefreshLibraryAsync()
    {
        _libraryScan?.Cancel();
        using var scan = new CancellationTokenSource();
        _libraryScan = scan;
        LibraryRefreshButton.IsEnabled = false;
        LibraryCountText.Text = "Loading meetings…";
        try
        {
            var meetings = await Task.Run(() => _library.GetMeetings(scan.Token), scan.Token);
            if (scan.IsCancellationRequested || _closed) return;
            _meetings = meetings;
            _libraryDirty = false;
            FilterLibrary(_preferredDirectory);
            _preferredDirectory = null;
        }
        catch (OperationCanceledException) { }
        catch (Exception ex)
        {
            LibraryCountText.Text = $"Could not load the library. {ex.Message}";
        }
        finally
        {
            if (_libraryScan == scan)
            {
                _libraryScan = null;
                LibraryRefreshButton.IsEnabled = true;
            }
        }
    }

    private void LibrarySearch_TextChanged(object sender, TextChangedEventArgs e)
    {
        if (IsInitialized) FilterLibrary();
    }

    private void FilterLibrary(string? preferredDirectory = null)
    {
        var query = LibrarySearch.Text.Trim();
        var rows = query.Length == 0 ? _meetings : _meetings
            .Where(item => item.Topic.Contains(query, StringComparison.CurrentCultureIgnoreCase)
                || item.DateText.Contains(query, StringComparison.OrdinalIgnoreCase)
                || item.WhenLabel.Contains(query, StringComparison.CurrentCultureIgnoreCase)).ToList();
        var directory = preferredDirectory ?? SelectedMeeting?.DirectoryPath;
        var selection = rows.FirstOrDefault(item => SamePath(item.DirectoryPath, directory)) ?? rows.FirstOrDefault();
        var version = SamePath(SelectedMeeting?.DirectoryPath, selection?.DirectoryPath) ? SelectedVersion?.Path : null;
        _renderingLibrarySelection = true;
        try
        {
            LibraryList.ItemsSource = rows;
            LibraryList.SelectedItem = selection;
            if (selection is not null) LibraryList.ScrollIntoView(selection);
            LibraryCountText.Text = $"{rows.Count} meeting{(rows.Count == 1 ? "" : "s")}";
        }
        finally
        {
            _renderingLibrarySelection = false;
        }
        RenderLibrarySelection(_preferredVersion ?? version);
        _preferredVersion = null;
    }

    private void LibraryList_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (!_renderingLibrarySelection) RenderLibrarySelection();
    }

    private void RenderLibrarySelection(string? preferredVersion = null)
    {
        var item = SelectedMeeting;
        EmptyLibrary.Visibility = item is null ? Visibility.Visible : Visibility.Collapsed;
        LibraryDetail.Visibility = item is null ? Visibility.Collapsed : Visibility.Visible;
        _previewRead?.Cancel();
        _renderingLibrarySelection = true;
        try
        {
            LibraryTranscriptVersionCombo.ItemsSource = item?.TranscriptVersions;
            if (item is null)
            {
                var searching = !string.IsNullOrWhiteSpace(LibrarySearch.Text);
                LibraryEmptyTitle.Text = searching ? "No matches" : "No recordings yet";
                LibraryEmptyDescription.Text = searching
                    ? "Try another meeting title or date."
                    : "Meetings recorded with ADsum 4 will appear here. Earlier versions have a separate library.";
                return;
            }
            LibraryTitleText.Text = item.Topic;
            LibraryTitleText.ToolTip = item.Topic;
            LibraryTranscriptVersionCombo.SelectedItem = item.TranscriptVersions
                .FirstOrDefault(version => SamePath(version.Path, preferredVersion)) ?? item.TranscriptVersions.FirstOrDefault();
            VersionSelector.Visibility = item.HasTranscript ? Visibility.Visible : Visibility.Collapsed;
            if (preferredVersion is null) LibraryTabs.SelectedIndex = item.HasMinutes && !item.HasTranscript ? 1 : 0;
        }
        finally
        {
            _renderingLibrarySelection = false;
            UpdateLibrarySelectionState();
        }
        _ = LoadPreviewsAsync(item, SelectedVersion);
    }

    private void LibraryTranscriptVersionCombo_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_renderingLibrarySelection || SelectedMeeting is not { } item) return;
        _ = LoadPreviewsAsync(item, SelectedVersion);
        UpdateLibrarySelectionState();
    }

    private async Task LoadPreviewsAsync(MeetingLibraryItem item, TranscriptVersion? version)
    {
        _previewRead?.Cancel();
        using var read = new CancellationTokenSource();
        _previewRead = read;
        LibraryMinutesBox.Text = LibraryTranscriptBox.Text = "Loading…";
        try
        {
            var previews = await Task.Run(async () => (
                Transcript: MeetingArtifactStore.TranscriptBody(await ReadPreviewAsync(version?.Path,
                    "Choose a model below to create a speaker transcript.", read.Token)),
                Minutes: await ReadPreviewAsync(item.MinutesPath, "Create notes from a saved transcript using OpenAI.", read.Token)
            ), read.Token);
            if (read.IsCancellationRequested || _closed) return;
            LibraryTranscriptBox.Text = previews.Transcript;
            LibraryMinutesBox.Text = previews.Minutes;
            LibraryTranscriptBox.ScrollToHome();
            LibraryMinutesBox.ScrollToHome();
        }
        catch (OperationCanceledException) { }
        finally
        {
            if (_previewRead == read) _previewRead = null;
        }
    }

    private static async Task<string> ReadPreviewAsync(string? path, string missing, CancellationToken token)
    {
        if (path is null) return missing;
        try
        {
            // Bound layout cost on very long transcripts. Open and Create notes
            // always read the complete selected file.
            const int limit = 128 * 1024;
            using var reader = File.OpenText(path);
            // UTF-8 needs at least one byte per UTF-16 code unit. Size small
            // previews from the file length to avoid a large allocation per click.
            var buffer = new char[(int)Math.Min(limit + 1, reader.BaseStream.Length)];
            var count = await reader.ReadBlockAsync(buffer, token);
            return count > limit ? new string(buffer, 0, limit) + "\n\nOpen the file to read the rest."
                : new string(buffer, 0, count);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            return $"Unable to read the preview. {ex.Message}";
        }
    }

    private void UpdateLibrarySelectionState()
    {
        var item = SelectedMeeting;
        if (item is null) return;
        var busy = _meetingJobs.TryGetValue(item.DirectoryPath, out var job);
        var details = $"{item.WhenLabel}   ·   {item.LengthLabel}   ·   {item.TranscriptVersions.Count} transcript{(item.TranscriptVersions.Count == 1 ? "" : "s")}";
        if (item.HasMinutes) details += "   ·   Notes";
        if (item.HasCompressedRecording) details += "   ·   MP3";
        LibraryDetailsText.Text = busy ? $"{details}\n{job!.Status}" : details;
        LibraryOpenFolderButton.IsEnabled = true;
        LibraryOpenRecordingButton.IsEnabled = item.HasRecording;
        LibraryTranscribeButton.IsEnabled = _ready && !busy && item.HasRecording;
        LibraryCreateNotesButton.IsEnabled = _ready && !busy && SelectedVersion is not null;
        LibraryOpenMinutesButton.IsEnabled = item.HasMinutes;
        LibraryOpenTranscriptButton.IsEnabled = SelectedVersion is not null;
    }

    private static RecordingResult SourceFor(MeetingLibraryItem item, string? transcriptPath)
    {
        // The list already has the WAV header duration. Avoid a full scan of
        // every sample on the dispatcher when the user asks for notes.
        var duration = item.RecordingDuration ?? TimeSpan.Zero;
        var empty = new TrackMetrics(null, TimeSpan.Zero, 0, 0);
        return new RecordingResult(item.Topic, item.DirectoryPath, item.StartedAt ?? item.LastWriteTime, duration,
            null, null, item.RecordingPath, transcriptPath, item.MinutesPath, empty, empty,
            new TrackMetrics(item.RecordingPath, duration, 0, 0));
    }

    private void LibraryOpenFolderButton_Click(object sender, RoutedEventArgs e) => OpenPath(SelectedMeeting?.DirectoryPath);
    private void LibraryOpenRecordingButton_Click(object sender, RoutedEventArgs e) => OpenPath(SelectedMeeting?.RecordingPath);
    private void LibraryOpenMinutesButton_Click(object sender, RoutedEventArgs e) => OpenPath(SelectedMeeting?.MinutesPath);
    private void LibraryOpenTranscriptButton_Click(object sender, RoutedEventArgs e) => OpenPath(SelectedVersion?.Path);

    private static bool SamePath(string? first, string? second) =>
        first is not null && second is not null && string.Equals(first, second, StringComparison.OrdinalIgnoreCase);
}
