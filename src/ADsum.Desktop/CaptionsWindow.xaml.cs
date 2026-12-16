using System.Windows;
using System.Windows.Controls;
using System.Windows.Data;
using System.Windows.Documents;
using System.Windows.Input;
using ADsum.Desktop.Services;

namespace ADsum.Desktop;

/// <summary>A second view of the existing recording. It owns no timer or network connection.</summary>
public partial class CaptionsWindow : Window
{
    private readonly Action _returnToRecorder;

    internal CaptionsWindow(MainWindow recorder, Action returnToRecorder)
    {
        InitializeComponent();
        _returnToRecorder = returnToRecorder;
        Clock.SetBinding(TextBlock.TextProperty, new Binding("Text") { Source = recorder.ElapsedText });
        Left = recorder.Left + recorder.ActualWidth - Width - 24;
        Top = recorder.Top + recorder.ActualHeight - Height - 24;
    }

    internal void Update(LiveStatus status, IReadOnlyList<LiveLine> lines, bool paused = false)
    {
        Connection.Text = paused ? "Paused" : status.Phase switch
        {
            LivePhase.Reconnecting => "Reconnecting…",
            LivePhase.Unavailable => "Offline",
            LivePhase.Connecting => "Connecting…",
            _ => "Recording"
        };
        var latest = lines.Count - 1;
        while (latest >= 0 && string.IsNullOrWhiteSpace(lines[latest].Text)) latest--;
        var previous = latest - 1;
        while (previous >= 0 && string.IsNullOrWhiteSpace(lines[previous].Text)) previous--;
        Previous.Text = previous < 0 ? "" : lines[previous].Text.Trim();
        Current.Text = latest >= 0 ? lines[latest].Text.Trim()
            : paused ? "Recording paused" : status.Phase == LivePhase.Listening ? "Listening for speech…" : status.Message;
    }

    private void Words_ScrollChanged(object sender, ScrollChangedEventArgs e)
    {
        if (e.ExtentHeightChange != 0 || e.ViewportHeightChange != 0) Words.ScrollToEnd();
    }

    private void ChangeSize(int delta)
    {
        var size = Math.Clamp(TextElement.GetFontSize(Body) + delta, 16, 36);
        TextElement.SetFontSize(Body, size);
        Smaller.IsEnabled = size > 16;
        Larger.IsEnabled = size < 36;
    }

    private void Smaller_Click(object sender, RoutedEventArgs e) => ChangeSize(-2);
    private void Larger_Click(object sender, RoutedEventArgs e) => ChangeSize(2);
    private void Close_Click(object sender, RoutedEventArgs e) => Close();

    private void Recorder_Click(object sender, RoutedEventArgs e)
    {
        Close();
        _returnToRecorder();
    }

    private void Window_KeyDown(object sender, KeyEventArgs e)
    {
        if (e.Key == Key.Escape) Close();
    }
}
