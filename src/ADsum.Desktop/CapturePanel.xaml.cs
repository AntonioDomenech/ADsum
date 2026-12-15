using System.Diagnostics;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Threading;
using ADsum.Desktop.Services;

namespace ADsum.Desktop;

public partial class CapturePanel : UserControl
{
    private string? _directory;
    private SessionCapture? _draft;
    private bool _loading;
    private bool _dirty;
    private bool _readOnly;
    private bool _busy;
    private readonly DispatcherTimer _autosave;
    public Func<TimeSpan?>? RecordingOffset { get; set; }
    public event Action<double>? FindTranscript;
    public string? SessionDirectory => _directory;

    public CapturePanel()
    {
        InitializeComponent();
        _autosave = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(500) };
        _autosave.Tick += (_, _) => { _autosave.Stop(); TryFlush(); };
        UpdateControls();
    }

    public void SetSession(string? directory, bool readOnly = false)
    {
        if (string.Equals(_directory, directory, StringComparison.OrdinalIgnoreCase) && _readOnly == readOnly) return;
        Flush();
        _directory = directory;
        _readOnly = readOnly;
        _loading = true;
        try
        {
            _draft = directory is not null && !readOnly ? SessionCaptureStore.LoadDraft(directory) : null;
            DraftBox.Text = _draft?.Text ?? "";
            CapturePreview.Text = "Select a note or screenshot to review it.";
            RefreshEntries();
        }
        finally { _loading = false; UpdateControls(); }
    }

    public void MoveSession(string original, string completed)
    {
        if (string.Equals(_directory, original, StringComparison.OrdinalIgnoreCase)) _directory = completed;
    }

    public void SetBusy(bool busy) { _busy = busy; UpdateControls(); }

    public void RefreshEntries(string? preferredId = null)
    {
        if (_directory is null) { CaptureList.ItemsSource = null; return; }
        var selectedId = preferredId ?? (CaptureList.SelectedItem as SessionCapture)?.Id;
        try
        {
            var entries = SessionCaptureStore.Load(_directory);
            CaptureList.ItemsSource = entries;
            CaptureList.SelectedItem = entries.FirstOrDefault(entry => entry.Id == selectedId) ?? entries.LastOrDefault();
            CaptureStatus.Text = entries.Count == 0 ? "Your notes and screenshots will appear here." : $"{entries.Count} saved item{(entries.Count == 1 ? "" : "s")} · times match the recording";
        }
        catch (Exception ex) { CaptureStatus.Text = ex.Message; }
    }

    public void Flush()
    {
        _autosave.Stop();
        if (!_dirty || _directory is null || _readOnly) return;
        if (_draft is { } draft && !string.IsNullOrWhiteSpace(DraftBox.Text))
            SessionCaptureStore.SaveDraft(_directory, draft with { Text = DraftBox.Text });
        else SessionCaptureStore.ClearDraft(_directory);
        _dirty = false;
        CaptureStatus.Text = "Draft saved";
    }

    private bool TryFlush()
    {
        try { Flush(); return true; }
        catch (Exception ex) { CaptureStatus.Text = $"Draft not saved: {ex.Message} Your text is still here. Retry Save note."; return false; }
    }

    private void DraftBox_TextChanged(object sender, TextChangedEventArgs e)
    {
        if (_loading || _readOnly || _directory is null) return;
        if (string.IsNullOrWhiteSpace(DraftBox.Text)) _draft = null;
        else _draft ??= SessionCapture.Create("", RecordingOffset?.Invoke());
        _dirty = true;
        CaptureStatus.Text = $"{_draft?.TimeLabel} · saving draft...";
        _autosave.Stop();
        _autosave.Start();
    }

    private void DraftBox_PreviewKeyDown(object sender, KeyEventArgs e)
    {
        if (e.Key == Key.Enter && Keyboard.Modifiers.HasFlag(ModifierKeys.Control))
        { AddNoteButton_Click(sender, e); e.Handled = true; }
    }

    private void AddNoteButton_Click(object sender, RoutedEventArgs e)
    {
        if (_directory is null || _busy || _readOnly || string.IsNullOrWhiteSpace(DraftBox.Text)) return;
        try
        {
            _draft ??= SessionCapture.Create("", RecordingOffset?.Invoke());
            SessionCaptureStore.SaveNote(_directory, _draft with { Text = DraftBox.Text });
            var savedId = _draft.Id;
            SessionCaptureStore.ClearDraft(_directory);
            _loading = true;
            DraftBox.Clear();
            _draft = null;
            _dirty = false;
            _autosave.Stop();
            RefreshEntries(savedId);
        }
        catch (Exception ex) { CaptureStatus.Text = $"Note not saved: {ex.Message} Your text is still here."; }
        finally { _loading = false; }
    }

    private async void ScreenshotButton_Click(object sender, RoutedEventArgs e)
    {
        if (_directory is null || _readOnly || _busy || ScreenCaptureService.IsSelecting) return;
        var directory = _directory;
        var offset = RecordingOffset?.Invoke();
        if (!TryFlush()) return;
        try
        {
            var image = await ScreenCaptureService.SelectRegionAsync(Window.GetWindow(this));
            if (image is null) { CaptureStatus.Text = "Screenshot cancelled"; return; }
            // A completed background job may have renamed this same folder during selection.
            directory = _directory ?? directory;
            var saved = SessionCaptureStore.SaveScreenshot(directory, image, offset);
            RefreshEntries(saved.Id);
        }
        catch (Exception ex) { CaptureStatus.Text = $"Screenshot not saved: {ex.Message}"; }
    }

    private void CaptureList_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        var selected = CaptureList.SelectedItem as SessionCapture;
        CapturePreview.Text = selected is null ? "Select an item to review it." : $"{selected.TimeLabel}\n{selected.CreatedAt:yyyy-MM-dd HH:mm:ss}\n\n{selected.Text}";
        FindTranscriptButton.IsEnabled = selected?.OffsetSeconds is not null;
        OpenImageButton.Visibility = selected?.ImageFile is null ? Visibility.Collapsed : Visibility.Visible;
    }

    private void FindTranscriptButton_Click(object sender, RoutedEventArgs e)
    {
        if ((CaptureList.SelectedItem as SessionCapture)?.OffsetSeconds is { } seconds) FindTranscript?.Invoke(seconds);
    }

    private void OpenImageButton_Click(object sender, RoutedEventArgs e)
    {
        if (_directory is not null && (CaptureList.SelectedItem as SessionCapture)?.ImageFile is { } image)
            TryOpen(Path.Combine(_directory, image));
    }

    private void OpenNotebookButton_Click(object sender, RoutedEventArgs e)
    {
        if (_directory is null || !TryFlush()) return;
        try { TryOpen(SessionCaptureStore.ExportNotebook(_directory)); }
        catch (Exception ex) { CaptureStatus.Text = $"Unable to open notes: {ex.Message}"; }
    }

    private void TryOpen(string path)
    {
        try { Process.Start(new ProcessStartInfo(path) { UseShellExecute = true }); }
        catch (Exception ex) { CaptureStatus.Text = $"Unable to open file: {ex.Message}"; }
    }

    private void UpdateControls()
    {
        Composer.Visibility = _readOnly ? Visibility.Collapsed : Visibility.Visible;
        Composer.IsEnabled = _directory is not null && !_busy;
        OpenNotebookButton.IsEnabled = _directory is not null && !_busy;
    }
}
