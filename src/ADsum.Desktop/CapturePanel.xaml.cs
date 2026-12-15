using System.Diagnostics;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Threading;
using System.Windows.Media.Imaging;
using Microsoft.Win32;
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
    private bool _protected;
    private bool _compact;
    private bool _showDetail;
    private Task<SessionCapture>? _attachment;
    public bool IsAttaching => _attachment is not null;
    public event Action? ActivityChanged;
    public event Action? EntriesChanged;
    public Task PendingAttachment => (Task?)_attachment ?? Task.CompletedTask;
    private SessionCapture? _recoveredDraft;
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

    public void SetSession(string? directory, bool readOnly = false, bool protectedLibrary = false)
    {
        protectedLibrary |= directory is not null && AppPaths.IsPrevious(directory);
        readOnly |= protectedLibrary;
        if (string.Equals(_directory, directory, StringComparison.OrdinalIgnoreCase) && _readOnly == readOnly && _protected == protectedLibrary) return;
        Flush();
        _directory = directory;
        _readOnly = readOnly;
        _protected = protectedLibrary;
        _showDetail = false;
        _recoveredDraft = null;
        _draft = null;
        CaptureList.ItemsSource = null;
        CaptureStatus.Text = "";

        _loading = true;
        try
        {
            DraftBox.Clear();
            _recoveredDraft = directory is null ? null : SessionCaptureStore.LoadDraft(directory);
            _draft = readOnly ? null : _recoveredDraft;
            DraftBox.Text = _draft?.Text ?? "";
            CaptureStamp.Text = "";
            CapturePreview.Text = "Select a note, screenshot or file to review it.";
            RefreshEntries();
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or System.Text.Json.JsonException or InvalidDataException)
        {
            _readOnly = true;
            _protected = true;
            CaptureStatus.Text = "Could not read the draft. The original has been kept.";
        }
        finally { _loading = false; UpdateControls(); FitColumns(); }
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
            var entries = SessionCaptureStore.Load(_directory).ToList();
            if (_readOnly && _recoveredDraft is { } draft && entries.All(e => e.Id != draft.Id))
                entries.Add(draft with { Text = $"Draft · {draft.Text}" });
            CaptureList.ItemsSource = entries;
            CaptureList.SelectedItem = entries.FirstOrDefault(entry => entry.Id == selectedId) ?? entries.LastOrDefault();
            CaptureStatus.Text = entries.Count == 0 ? "No personal notes yet." :
                $"{entries.Count} saved item{(entries.Count == 1 ? "" : "s")}";
            if (CaptureList.SelectedItem is not null) CaptureList.ScrollIntoView(CaptureList.SelectedItem);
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
            EntriesChanged?.Invoke();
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
            EntriesChanged?.Invoke();
        }
        catch (Exception ex) { CaptureStatus.Text = $"Screenshot not saved: {ex.Message}"; }
    }

    private async void AttachButton_Click(object sender, RoutedEventArgs e)
    {
        if (_directory is null || _readOnly || _busy || IsAttaching || !TryFlush()) return;
        var dialog = new OpenFileDialog
        {
            Title = "Attach a copy to this meeting",
            Filter = "Documents and images|*.pdf;*.docx;*.xlsx;*.pptx;*.txt;*.md;*.csv;*.jpg;*.jpeg;*.png;*.webp",
            CheckFileExists = true
        };
        if (dialog.ShowDialog(Window.GetWindow(this)) != true || _directory is null || _busy) return;
        try
        {
            CaptureStatus.Text = "Copying attachment…";
            _attachment = SessionCaptureStore.SaveAttachmentAsync(_directory, dialog.FileName, RecordingOffset?.Invoke());
            ActivityChanged?.Invoke();
            UpdateControls();
            var saved = await _attachment;
            RefreshEntries(saved.Id);
            EntriesChanged?.Invoke();
        }
        catch (Exception ex) { CaptureStatus.Text = $"Could not attach the file. {ex.Message}"; }
        finally { _attachment = null; UpdateControls(); ActivityChanged?.Invoke(); }
    }

    private void Panel_SizeChanged(object sender, SizeChangedEventArgs e)
    {
        _compact = e.NewSize.Width < 465;
        FitColumns();
    }

    private void FitColumns()
    {
        if (!IsInitialized) return;
        ShotLabel.Visibility = AttachLabel.Visibility = NotebookLabel.Visibility = _compact ? Visibility.Collapsed : Visibility.Visible;
        var compactDetail = _compact && _showDetail;
        CaptureList.Visibility = compactDetail ? Visibility.Collapsed : Visibility.Visible;
        Detail.Visibility = _compact && !_showDetail ? Visibility.Collapsed : Visibility.Visible;
        ListColumn.Width = compactDetail ? new GridLength(0) : new GridLength(2, GridUnitType.Star);
        DetailColumn.Width = _compact && !_showDetail ? new GridLength(0) : new GridLength(3, GridUnitType.Star);
        Detail.Margin = _compact ? default : new Thickness(12, 0, 0, 0);
        BackButton.Visibility = _compact ? Visibility.Visible : Visibility.Collapsed;
        BackButton.Content = compactDetail ? "Back" : "Read";
        FindTranscriptButton.Content = _compact ? "Find" : "Find in transcript";
        if ((!_compact || compactDetail) && CaptureList.SelectedItem is SessionCapture entry) LoadImage(entry);
        DraftBox.MinHeight = ActualHeight < 300 ? 48 : 70;
        DraftBox.MaxHeight = ActualHeight < 300 ? 64 : 110;
    }

    private void BackButton_Click(object sender, RoutedEventArgs e)
    {
        _showDetail = !_showDetail;
        FitColumns();
        if (!_showDetail) CaptureList.Focus();
    }

    private void CaptureList_KeyDown(object sender, KeyEventArgs e)
    {
        if (!_compact || e.Key != Key.Enter || CaptureList.SelectedItem is null) return;
        _showDetail = true;
        FitColumns();
        BackButton.Focus();
        e.Handled = true;
    }

    private void CaptureList_DoubleClick(object sender, MouseButtonEventArgs e)
    {
        if (_compact && CaptureList.SelectedItem is not null) { _showDetail = true; FitColumns(); }
    }

    private void CaptureList_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        var selected = CaptureList.SelectedItem as SessionCapture;
        CaptureStamp.Text = selected is null ? "" : $"{selected.TimeLabel}  ·  {selected.CreatedAt:MMM d, yyyy   HH:mm}";
        CapturePreview.Text = selected is null ? "Select an item to review it." : selected.Text;
        FindTranscriptButton.IsEnabled = selected?.OffsetSeconds is not null;
        ItemActions.Visibility = selected is null ? Visibility.Collapsed : Visibility.Visible;
        OpenImageButton.Visibility = (selected?.ImageFile ?? selected?.AttachmentFile) is null ? Visibility.Collapsed : Visibility.Visible;
        OpenImageButton.Content = selected?.ImageFile is not null ? "Open image" : "Open file";
        ScreenshotPreview.Source = null;
        ScreenshotPreview.Visibility = Visibility.Collapsed;
        CapturePreview.Visibility = Visibility.Visible;
        if (selected is not null && (!_compact || _showDetail)) LoadImage(selected);
    }

    private void LoadImage(SessionCapture selected)
    {
        if (ScreenshotPreview.Source is not null) return;
        if (_directory is not null && selected.ImageFile is { } imageFile)
        {
            try
            {
                var path = Path.Combine(_directory, imageFile);
                if (AppPaths.HasLink(path)) return;
                using var input = File.OpenRead(path);
                var bitmap = new BitmapImage();
                bitmap.BeginInit();
                bitmap.StreamSource = input;
                bitmap.CacheOption = BitmapCacheOption.OnLoad;
                bitmap.DecodePixelWidth = 640;
                bitmap.EndInit();
                bitmap.Freeze();
                ScreenshotPreview.Source = bitmap;
                ScreenshotPreview.Visibility = Visibility.Visible;
                CapturePreview.Visibility = Visibility.Collapsed;
            }
            catch (Exception) { CaptureStatus.Text = "Preview unavailable. The note is still saved."; }
        }
    }

    private void FindTranscriptButton_Click(object sender, RoutedEventArgs e)
    {
        if ((CaptureList.SelectedItem as SessionCapture)?.OffsetSeconds is { } seconds) FindTranscript?.Invoke(seconds);
    }

    private void OpenImageButton_Click(object sender, RoutedEventArgs e)
    {
        if (_directory is not null && CaptureList.SelectedItem is SessionCapture entry &&
            (entry.ImageFile ?? entry.AttachmentFile) is { } file)
            TryOpen(Path.Combine(_directory, file));
    }

    private void OpenNotebookButton_Click(object sender, RoutedEventArgs e)
    {
        if (_directory is null || _protected || _busy || !TryFlush()) return;
        try { TryOpen(SessionCaptureStore.ExportNotebook(_directory)); }
        catch (Exception ex) { CaptureStatus.Text = $"Unable to open notes: {ex.Message}"; }
    }

    private void TryOpen(string path)
    {
        try
        {
            if (AppPaths.HasLink(path) || !File.Exists(path)) throw new IOException("File unavailable.");
            Process.Start(new ProcessStartInfo(path) { UseShellExecute = true });
        }
        catch (Exception ex) { CaptureStatus.Text = $"Unable to open file: {ex.Message}"; }
    }

    private void UpdateControls()
    {
        Composer.Visibility = _readOnly ? Visibility.Collapsed : Visibility.Visible;
        Composer.IsEnabled = _directory is not null && !_busy && !IsAttaching;
        OpenNotebookButton.Visibility = _protected ? Visibility.Collapsed : Visibility.Visible;
        OpenNotebookButton.IsEnabled = _directory is not null && !_busy && !_protected && !IsAttaching;
    }
}
