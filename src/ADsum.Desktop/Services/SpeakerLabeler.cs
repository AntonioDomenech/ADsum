using System.Text;

namespace ADsum.Desktop.Services;

internal sealed class SpeakerLabeler
{
    private readonly Dictionary<string, string> _labels = new(StringComparer.OrdinalIgnoreCase);
    private int _nextLabelIndex;

    public string DisplayName(string rawSpeaker)
    {
        if (string.IsNullOrWhiteSpace(rawSpeaker)) return "Unassigned";
        var key = rawSpeaker.Trim();
        if (!_labels.TryGetValue(key, out var label))
        {
            label = $"Speaker {NextLabel()}";
            _labels[key] = label;
        }
        return label;
    }

    private string NextLabel()
    {
        var index = _nextLabelIndex++;
        var label = new StringBuilder();
        do
        {
            label.Insert(0, (char)('A' + (index % 26)));
            index = (index / 26) - 1;
        }
        while (index >= 0);
        return label.ToString();
    }
}
