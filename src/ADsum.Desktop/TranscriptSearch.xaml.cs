using System.Text.RegularExpressions;
using System.Windows;
using System.Windows.Media;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Threading;

namespace ADsum.Desktop;

// Keep WPF's layout cost bounded while searching the entire selected document.
public partial class TranscriptSearch : UserControl
{
    private const int PageSize = 48_000;
    private readonly List<int> _matches = [];
    private readonly List<int> _starts = [0];
    private int _match;
    private int _page;
    private TextBox? _reader;
    private ListBox? _list;
    private bool _plainText;
    private IReadOnlyList<Turn> _turns = [];
    private sealed record Turn(int Offset, int Seconds, string At, string Range, string Speaker, string Body, Brush Ink)
    {
        public Visibility LabelVisibility => Speaker.Length > 0 ? Visibility.Visible : Visibility.Collapsed;
    }
    private static readonly Brush[] Palette = MakePalette();

    private static Brush[] MakePalette()
    {
        Color[] colors = [Color.FromRgb(92, 63, 206), Color.FromRgb(0, 121, 105),
            Color.FromRgb(185, 51, 101), Color.FromRgb(30, 95, 169), Color.FromRgb(164, 83, 16)];
        return colors.Select(color =>
        {
            var brush = new SolidColorBrush(color);
            brush.Freeze();
            return (Brush)brush;
        }).ToArray();
    }

    // Reformat only complete, timestamped lines. Keep provider warnings
    // and partial drafts exactly as supplied in the selectable text reader.
    [GeneratedRegex(@"^\[(?<from>\d{1,3}:\d\d:\d\d)(?:\.\d{3} - \d{1,3}:\d\d:\d\d\.\d{3})?\] +(?<text>.+)$", RegexOptions.CultureInvariant)]
    private static partial Regex LiveLine();
    [GeneratedRegex(@"^(?<from>\d{1,3}:\d\d(?::\d\d)?) - (?<to>\d{1,3}:\d\d(?::\d\d)?) +(?<label>Speaker [A-Z]{1,5}|Unclear): +(?<text>.+)$", RegexOptions.CultureInvariant)]
    private static partial Regex SpeakerLine();

    private static IReadOnlyList<Turn> ParseTurns(string text)
    {
        if (text.Length > 2_000_000) return [];
        var turns = new List<Turn>();
        for (var start = 0; start < text.Length;)
        {
            var end = text.IndexOf('\n', start);
            if (end < 0) end = text.Length;
            if (end - start > 4000) return [];
            var line = text[start..end].TrimEnd('\r');
            if (!string.IsNullOrWhiteSpace(line))
            {
                var match = (line.StartsWith('[') ? LiveLine() : SpeakerLine()).Match(line);
                if (!match.Success) return [];
                var at = match.Groups["from"].Value;
                var seconds = 0;
                foreach (var part in at.Split(':'))
                {
                    if (!int.TryParse(part, out var value)) return [];
                    seconds = seconds * 60 + value;
                }
                if (turns.Count > 0 && seconds < turns[^1].Seconds) return [];
                var speaker = match.Groups["label"].Value;
                var range = speaker.Length == 0 ? at : at + " – " + match.Groups["to"].Value;
                var brush = speaker == "Unclear" ? Brushes.DimGray : speaker.Length == 0 ? Palette[0] : Palette[(speaker[^1] - 'A') % Palette.Length];
                turns.Add(new Turn(start, seconds, at, range, speaker, match.Groups["text"].Value, brush));
            }
            start = end + 1;
        }
        return turns;
    }

    internal static TimeSpan? TimeForTurn(object? value) =>
        value is Turn turn ? TimeSpan.FromSeconds(turn.Seconds) : null;

    internal void HighlightAt(double elapsed)
    {
        if (_list?.IsVisible != true || _turns.Count == 0) return;
        var left = 0;
        var right = _turns.Count;
        while (left < right)
        {
            var middle = (left + right) / 2;
            if (_turns[middle].Seconds <= elapsed) left = middle + 1;
            else right = middle;
        }
        // Highlight without taking focus or pulling the reader away
        // from text they have deliberately scrolled to.
        if (_list.SelectedIndex != left - 1) _list.SelectedIndex = left - 1;
    }

    public string Document { get; private set; } = "";

    public TranscriptSearch() => InitializeComponent();

    public void Attach(TextBox reader, ListBox list)
    {
        _reader = reader;
        _list = list;
        reader.IsInactiveSelectionHighlightEnabled = true;
    }

    public void Load(string text, bool searchable)
    {
        Document = text;
        _turns = searchable ? ParseTurns(text) : [];
        if (_list is not null)
        {
            _list.ItemsSource = _turns;
            if (_turns.Count > 0) _list.ScrollIntoView(_turns[0]);
        }
        Visibility = searchable ? Visibility.Visible : Visibility.Collapsed;
        _starts.Clear();
        _starts.Add(0);
        // Prefer complete paragraphs. Never split a surrogate pair or CRLF.
        for (var start = 0; start + PageSize < text.Length;)
        {
            var end = start + PageSize;
            var line = text.LastIndexOf('\n', end - 1, PageSize / 3);
            if (line >= 0) end = line + 1;
            else if (char.IsHighSurrogate(text[end - 1]) || text[end - 1] == '\r') end--;
            _starts.Add(end);
            start = end;
        }
        ApplyView();
        DisplayPage(0);
        if (!searchable) Query.Clear();
        else Search();
    }

    private void ApplyView()
    {
        if (_list is null || _reader is null) return;
        var available = _turns.Count > 0 && Query.Text.Length == 0;
        var useTurns = available && !_plainText;
        SwitchView.Content = useTurns ? "Text" : _turns.FirstOrDefault()?.Speaker.Length == 0 ? "Times" : "Speakers";
        SwitchView.Visibility = available ? Visibility.Visible : Visibility.Collapsed;
        _list.Visibility = useTurns ? Visibility.Visible : Visibility.Collapsed;
        _reader.Visibility = useTurns ? Visibility.Collapsed : Visibility.Visible;
        PageControls.Visibility = !useTurns && _starts.Count > 1 ? Visibility.Visible : Visibility.Collapsed;
    }

    private void SwitchView_Click(object sender, RoutedEventArgs e)
    {
        _plainText = !_plainText;
        var selection = _list?.SelectedItem as Turn;
        ApplyView();
        if (_plainText && selection is not null) JumpTo(selection.Offset, selection.Range.Length);
    }

    public void FocusSearch()
    {
        if (!IsVisible) return;
        Query.Focus();
        Query.SelectAll();
    }

    public void JumpTo(int offset, int length)
    {
        if (_reader is null || offset < 0 || offset >= Document.Length) return;
        if (_list?.Visibility == Visibility.Visible &&
            _turns.LastOrDefault(turn => turn.Offset <= offset) is { } turn)
        {
            _list.SelectedItem = turn;
            _list.ScrollIntoView(turn);
            return;
        }
        var index = _starts.BinarySearch(offset);
        DisplayPage(index >= 0 ? index : ~index - 1, offset + length);
        var relative = offset - _starts[_page];
        _reader.Select(relative, length);
        var current = Document;
        Dispatcher.InvokeAsync(() =>
        {
            if (current != Document || !_reader.IsVisible || _reader.SelectionStart != relative) return;
            var line = _reader.GetLineIndexFromCharacterIndex(relative);
            if (line >= 0) _reader.ScrollToLine(Math.Max(0, line - 2));
        }, DispatcherPriority.Loaded);
    }

    private void DisplayPage(int index, int requiredEnd = 0)
    {
        if (_reader is null) return;
        _page = Math.Clamp(index, 0, _starts.Count - 1);
        var end = _page + 1 < _starts.Count ? _starts[_page + 1] : Document.Length;
        var stop = Math.Min(Document.Length, Math.Max(requiredEnd, end));
        _reader.Text = Document[_starts[_page]..stop];
        _reader.Select(0, 0);
        _reader.ScrollToHome();
        Page.Text = $"{_page + 1}/{_starts.Count}";
    }

    private void Query_Changed(object sender, TextChangedEventArgs e)
    {
        if (IsInitialized) Search();
    }

    private void Search()
    {
        ApplyView();
        var query = Query.Text;
        _matches.Clear();
        if (query.Length > 0)
        {
            for (int i = 0; (i = Document.IndexOf(query, i, StringComparison.OrdinalIgnoreCase)) >= 0; i += query.Length)
                _matches.Add(i);
        }
        Next.IsEnabled = Previous.IsEnabled = _matches.Count > 0;
        Clear.Visibility = query.Length > 0 ? Visibility.Visible : Visibility.Collapsed;
        _reader?.Select(0, 0);
        _match = 0;
        if (_matches.Count > 0) Navigate(0);
        else Counter.Text = query.Length > 0 ? "No matches" : "";
    }

    public void Navigate(int step)
    {
        if (_matches.Count == 0) return;
        _match = (_match + step + _matches.Count) % _matches.Count;
        Counter.Text = $"{_match + 1} of {_matches.Count}";
        JumpTo(_matches[_match], Query.Text.Length);
    }

    private void Query_KeyDown(object sender, KeyEventArgs e)
    {
        if (e.Key == Key.Escape) Query.Clear();
        else if (e.Key == Key.Enter) Navigate(Keyboard.Modifiers.HasFlag(ModifierKeys.Shift) ? -1 : 1);
        else return;
        e.Handled = true;
    }

    private void Previous_Click(object sender, RoutedEventArgs e) => Navigate(-1);
    private void Next_Click(object sender, RoutedEventArgs e) => Navigate(1);
    private void Clear_Click(object sender, RoutedEventArgs e) { Query.Clear(); Query.Focus(); }
    private void PageBack(object sender, RoutedEventArgs e) => DisplayPage(_page - 1);
    private void PageForward(object sender, RoutedEventArgs e) => DisplayPage(_page + 1);
}
