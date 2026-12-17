using System.Collections.ObjectModel;
using System.Windows;
using System.Windows.Controls;
using ADsum.Desktop.Services;

namespace ADsum.Desktop;

public partial class MainWindow
{
    private readonly ObservableCollection<LiveLine> _liveLines = [];
    private OpenAiLiveTranscription? _live;
    private CaptionsWindow? _captions;
    private LiveStatus? _shownStatus;
    private bool _shownGaps;
    private bool _follow = true;
    private bool RecorderVisible => WindowState != WindowState.Minimized && MainTabs.SelectedIndex == 0;

    private void LiveToggle_Click(object sender, RoutedEventArgs e) =>
        SetLiveEnabled(LiveToggle.IsChecked == true);

    private void LiveSetupButton_Click(object sender, RoutedEventArgs e) => SetLiveEnabled(true);

    private void SetLiveEnabled(bool enabled)
    {
        if (!_ready || _phase != RecorderPhase.Idle) return;
        if (enabled && !_hasKey)
        {
            LiveToggle.IsChecked = false;
            ShowKeySetup(forLive: true);
            return;
        }
        try
        {
            _settings.SetLiveTranscription(enabled);
        }
        catch (Exception ex)
        {
            ShowError(ex.Message, "Could not save live transcription setting");
        }
        LiveToggle.IsChecked = _hasKey && _settings.LiveTranscription;
        UpdateAfterStopHint();
        UpdateLivePane();
    }

    private void BeginSessionDisplay()
    {
        _lastResult = null;
        _hasLiveText = false;
        _liveLines.Clear();
        _follow = true;
        _shownStatus = null;
        _shownGaps = false;
        _displayedSecond = 0;
        ElapsedText.Text = "00:00:00";
        Signal.Reset();
        if (_phase != RecorderPhase.Idle) Signal.Push(0);
        LiveList.Visibility = CopyLiveButton.Visibility = FollowButton.Visibility = Visibility.Collapsed;
        LiveEmpty.Visibility = LivePane.Visibility = Visibility.Visible;
        ReviewPane.Visibility = Visibility.Collapsed;
        UpdateLivePane();
    }

    private void UpdateLivePane()
    {
        var idle = _phase == RecorderPhase.Idle;
        var test = _phase == RecorderPhase.Testing;
        var enabled = !test && LiveToggle.IsChecked == true;
        var status = _live?.Status;
        _shownStatus = status;
        _shownGaps = _live?.HasGaps == true;
        var saving = _phase == RecorderPhase.Saving;
        var issue = status?.Phase is LivePhase.Unavailable or LivePhase.Reconnecting;
        CaptionsButton.Visibility = enabled && _phase == RecorderPhase.Recording ? Visibility.Visible : Visibility.Collapsed;
        if (_phase == RecorderPhase.Recording && _recorder.IsPaused)
        {
            LiveState.Text = "Paused";
            PrivacyText.Text = "Microphone and system audio paused.";
            EmptyHeading.Text = "Recording paused";
            EmptyDescription.Text = "Resume to continue this meeting or Stop to finish.";
            return;
        }
        LiveState.Text = !enabled ? "Off" : saving ? "Finishing" : status?.Phase switch
        {
            LivePhase.Connecting => "Connecting",
            LivePhase.Listening => "Live",
            LivePhase.Reconnecting => "Reconnecting",
            LivePhase.Unavailable => "Offline",
            _ => "Ready"
        };
        LiveBadge.Background = BrushFor(enabled ? "TintBrush" : "AppBackgroundBrush");
        LiveState.Foreground = BrushFor(issue ? "DangerBrush" : enabled ? "AccentBrush" : "MutedBrush");
        LiveSetupButton.Visibility = idle && !enabled ? Visibility.Visible : Visibility.Collapsed;
        LiveSetupCaption.Text = _hasKey ? "Turn on live transcription" : "Add OpenAI key";
        PrivacyIcon.Data = (System.Windows.Media.Geometry)FindResource(enabled ? "AudioIcon" : "LockIcon");
        PrivacyText.Text = enabled
            ? (status?.Phase == LivePhase.Listening
                ? "Sending audio to OpenAI · API charges apply · Saved locally"
                : "OpenAI receives audio when connected. API charges apply.")
            : "Your audio stays on this computer while recording.";

        if (test)
        {
            EmptyHeading.Text = "Testing audio";
            EmptyDescription.Text = "Speak into your microphone and listen for the tone. The test stops after six seconds.";
        }
        else if (saving)
        {
            EmptyHeading.Text = "Saving your meeting";
            EmptyDescription.Text = "Finishing the audio and saving it to your library.";
        }
        else if (idle && !enabled)
        {
            EmptyHeading.Text = "Follow the conversation live";
            EmptyDescription.Text = _hasKey
                ? "Turn on live transcription to see words appear here as you record."
                : "Add your OpenAI API key to see the transcript here as you record.";
        }
        else if (!enabled)
        {
            EmptyHeading.Text = "Recording locally";
            EmptyDescription.Text = "Live transcription is off. The setting above controls what happens when you stop.";
        }
        else if (idle)
        {
            EmptyHeading.Text = "Ready to transcribe";
            EmptyDescription.Text = "Start recording to follow the conversation here. ADsum will save a live draft with your audio.";
        }
        else if (issue)
        {
            EmptyHeading.Text = "Recording continues locally";
            EmptyDescription.Text = status!.Message;
            PrivacyText.Text = $"{status.Message} Audio is still being recorded.";
        }
        else
        {
            EmptyHeading.Text = status?.Phase == LivePhase.Listening ? "Listening for speech" : "Connecting to OpenAI";
            EmptyDescription.Text = "Your microphone and system audio will appear in the same transcript.";
        }
        if (_shownGaps && !issue)
        {
            PrivacyText.Text = "Sending audio to OpenAI · API charges apply · Draft may have gaps.";
        }
    }

    private void RefreshLiveText()
    {
        if (_live is null) return;
        var changed = _live.Status != _shownStatus || _live.HasGaps != _shownGaps;
        if (changed)
        {
            UpdateLivePane();
        }
        var changes = _live.Transcript.TakeChanges();
        if (changes.Lines.Count == 0)
        {
            if (changed) _captions?.Update(_live.Status, _liveLines);
            return;
        }
        var index = changes.From;
        foreach (var line in changes.Lines)
        {
            if (index < _liveLines.Count) _liveLines[index] = line;
            else _liveLines.Add(line);
            index++;
        }
        if (LiveList.Visibility != Visibility.Visible && changes.Lines.Any(line => !string.IsNullOrWhiteSpace(line.Text)))
        {
            LiveEmpty.Visibility = Visibility.Collapsed;
            LiveList.Visibility = CopyLiveButton.Visibility = Visibility.Visible;
        }
        FollowLiveIfVisible();
        _captions?.Update(_live.Status, _liveLines);
    }

    private void FollowLiveIfVisible()
    {
        if (_follow && RecorderVisible && _live is not null && _liveLines.Count > 0)
        {
            LiveList.ScrollIntoView(_liveLines[^1]);
        }
    }

    private void CaptionsButton_Click(object sender, RoutedEventArgs e)
    {
        if (_live is null || _phase != RecorderPhase.Recording) return;
        if (_captions is null)
        {
            // Deliberately independent of the owner window so minimizing ADsum
            // keeps captions on screen during a call.
            _captions = new CaptionsWindow(this, () =>
            {
                if (WindowState == WindowState.Minimized) WindowState = WindowState.Normal;
                MainTabs.SelectedIndex = 0;
                Activate();
            });
            _captions.Closed += (_, _) => { _captions = null; SetDisplayCadence(); };
            SetDisplayCadence();
            _captions.Update(_live.Status, _liveLines, _recorder.IsPaused);
            _captions.Show();
        }
        else
        {
            _captions.Activate();
        }
    }

    private void LiveScrollChanged(object sender, ScrollChangedEventArgs e)
    {
        if (!LiveList.IsVisible || e.VerticalChange == 0 || e.ExtentHeightChange != 0) return;
        _follow = e.VerticalOffset + e.ViewportHeight >= e.ExtentHeight - 24;
        FollowButton.Visibility = _follow ? Visibility.Collapsed : Visibility.Visible;
    }

    private void FollowButton_Click(object sender, RoutedEventArgs e)
    {
        _follow = true;
        FollowButton.Visibility = Visibility.Collapsed;
        FollowLiveIfVisible();
    }

    private async void CopyLiveButton_Click(object sender, RoutedEventArgs e)
    {
        if (_live is null) return;
        await CopyTextAsync(_live.Transcript.Snapshot().ToText(), caption => CopyCaption.Text = caption);
    }

    private async void CopyReviewButton_Click(object sender, RoutedEventArgs e) =>
        await CopyTextAsync(ReviewTabs.SelectedIndex == 1 ? MinutesBox.Text : ReviewSearch.Document,
            caption => CopyReviewButton.Content = caption);

    private async Task CopyTextAsync(string text, Action<string> display)
    {
        if (string.IsNullOrWhiteSpace(text)) return;
        try
        {
            Clipboard.SetText(text);
            display("Copied");
            await Task.Delay(1500);
            display("Copy");
        }
        catch (System.Runtime.InteropServices.COMException)
        {
            ShowError("Windows clipboard is busy. Try copying again.", "Copy transcript");
        }
    }
}
