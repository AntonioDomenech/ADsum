using System.IO;
using System.Windows;
using ADsum.Desktop.Services;

namespace ADsum.Desktop;

public partial class DeleteRecordingDialog : Window
{
    private readonly MeetingDeletionService _deletion;
    private readonly MeetingLibraryItem _meeting;
    private bool _ready;
    public MeetingDeletionPlan? Plan { get; private set; }

    public DeleteRecordingDialog(MeetingLibraryItem meeting, MeetingDeletionService deletion)
    {
        _meeting = meeting;
        _deletion = deletion;
        InitializeComponent();
        MeetingText.Text = $"{meeting.Topic}\n{meeting.DateText}";
        _ready = true;
        UpdatePreview();
        Loaded += (_, _) => WindowPlacement.FitToCurrentWorkArea(this);
    }

    private void Selection_Changed(object sender, RoutedEventArgs e)
    {
        if (_ready) UpdatePreview();
    }

    private void UpdatePreview()
    {
        var everything = EverythingRadio.IsChecked == true;
        PartsPanel.IsEnabled = !everything;
        var parts = MeetingFileParts.None;
        if (AudioCheck.IsChecked == true) parts |= MeetingFileParts.Audio;
        if (TranscriptsCheck.IsChecked == true) parts |= MeetingFileParts.Transcripts;
        if (MinutesCheck.IsChecked == true) parts |= MeetingFileParts.Minutes;
        if (PersonalNotesCheck.IsChecked == true) parts |= MeetingFileParts.PersonalNotes;
        Plan = null;
        try
        {
            Plan = _deletion.Plan(_meeting.DirectoryPath, parts, everything || CopiesCheck.IsChecked == true, everything);
            var count = Plan.Targets.Count;
            PreviewText.Text = count == 0 ? "No matching files to delete." :
                everything ? $"{count} meeting folder{(count == 1 ? "" : "s")} will be moved to the Recycle Bin:" :
                $"{count} file{(count == 1 ? "" : "s")} will be moved to the Recycle Bin:";
            PathsText.Text = string.Join("\n", Plan.Targets.Select(target => target.Path));
            ConfirmButton.IsEnabled = count > 0;
        }
        catch (Exception ex)
        {
            PreviewText.Text = ex.Message;
            PathsText.Text = "";
            ConfirmButton.IsEnabled = false;
        }
    }

    private void ConfirmButton_Click(object sender, RoutedEventArgs e)
    {
        if (Plan?.Targets.Count > 0) DialogResult = true;
    }
}
