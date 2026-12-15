using System.Windows;
using System.Windows.Controls;

namespace ADsum.Desktop;

public partial class MainWindow
{
    private PlaybackBar? _playback;

    private void PlayTurn_Click(object sender, RoutedEventArgs e)
    {
        if (sender is Button button && TranscriptSearch.TimeForTurn(button.DataContext) is { } offset)
            PlaySelected(offset);
    }

    private void PlaySelected(TimeSpan? at = null)
    {
        if (_phase != RecorderPhase.Idle || _closed || _deleting is not null) return;
        var library = MainTabs.SelectedIndex == 1;
        if (!(library ? LibraryOpenRecordingButton : OpenRecordingButton).IsEnabled) return;
        var path = library ? SelectedMeeting?.RecordingPath ?? SelectedMeeting?.CompressedRecordingPath : _lastResult?.MixedPath;
        if (path is null) return;
        if (_playback is null)
        {
            _playback = new PlaybackBar();
            _playback.Closed += StopPlayback;
            _playback.TimeChanged += (library ? LibraryFind : ReviewSearch).HighlightAt;
            _playback.OpenExternal += OpenPath;
            _playback.Failed += message => ShowError(message, "Audio playback unavailable");
        }
        var host = library ? LibraryPlayer : ReviewPlayer;
        host.Content = _playback;
        _playback.Play(path, at);
    }

    private void StopPlayback()
    {
        if (_playback is null) return;
        _playback.Stop();
        ReviewPlayer.Content = null;
        LibraryPlayer.Content = null;
        _playback = null;
    }
}
