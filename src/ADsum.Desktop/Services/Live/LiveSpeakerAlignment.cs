using System.Globalization;
using System.IO;
using System.Text;
using System.Text.RegularExpressions;

namespace ADsum.Desktop.Services;

internal sealed record SpeakerInterval(double Start, double End, string Speaker);
internal sealed record OverlapInterval(double Start, double End);
internal sealed record SpeakerTimeline(double Duration, List<SpeakerInterval> Turns, List<OverlapInterval> Overlaps);
internal sealed record DraftPassage(double Start, double? End, string Words);
internal sealed record SavedLiveText(List<DraftPassage> Passages, bool Partial);
internal sealed record LabeledLiveText(string Text, bool Partial, int Unclear);

/// <summary>
/// Match the existing live captions to local, exclusive speaker turns. There
/// are no recognized words in the speaker result. Only slice the original text
/// at whitespace, never regenerate it. Mixed passages with no defensible
/// boundary are explicitly marked for review.
/// </summary>
internal static partial class LiveSpeakerAlignment
{
    [GeneratedRegex(@"^\[(?<start>\d{1,3}:[0-5]\d:[0-5]\d(?:\.\d{3})?)(?: - (?<end>\d{1,3}:[0-5]\d:[0-5]\d(?:\.\d{3})?))?\][ \t]+",
        RegexOptions.Multiline | RegexOptions.CultureInvariant)]
    private static partial Regex Timestamp();

    [GeneratedRegex(@"\S+")]
    private static partial Regex Word();

    internal static SavedLiveText Read(string markdown)
    {
        const string marker = "\n## Transcript";
        var header = markdown.StartsWith("# Live transcript — ", StringComparison.Ordinal)
            ? markdown.IndexOf(marker, StringComparison.Ordinal) : -1;
        var partial = header >= 0 && markdown.AsSpan(0, header).Contains("\nPartial draft.", StringComparison.Ordinal);
        var body = (header < 0 ? markdown : markdown[(header + marker.Length)..]).Trim();
        var times = Timestamp().Matches(body);
        var lines = new List<DraftPassage>();
        if (times.Count == 0 || times[0].Index != 0) throw InvalidDraft();
        for (var i = 0; i < times.Count; ++i)
        {
            var match = times[i];
            var start = Seconds(match.Groups["start"].Value);
            double? end = match.Groups["end"].Success ? Seconds(match.Groups["end"].Value) : null;
            var until = i + 1 < times.Count ? times[i + 1].Index : body.Length;
            var text = body[(match.Index + match.Length)..until].Trim();
            if (text.Length == 0 || end <= start || (lines.Count > 0 && start < lines[^1].Start))
                throw InvalidDraft();
            lines.Add(new DraftPassage(start, end, text));
        }
        return new(lines, partial);
    }

    private static InvalidDataException InvalidDraft() => new(
        "This live draft needs timestamped text. Check the original draft. Nothing was retranscribed.");

    private static double Seconds(string value)
    {
        var parts = value.Split(':');
        return int.Parse(parts[0], CultureInfo.InvariantCulture) * 3600 +
            int.Parse(parts[1], CultureInfo.InvariantCulture) * 60 +
            double.Parse(parts[2], CultureInfo.InvariantCulture);
    }

    private static string Time(double seconds)
    {
        var t = TimeSpan.FromSeconds(Math.Max(0, seconds));
        return FormattableString.Invariant($"{(int)t.TotalHours:00}:{t.Minutes:00}:{t.Seconds:00}");
    }

    internal static LabeledLiveText Label(SavedLiveText draft, SpeakerTimeline timeline)
    {
        if (!double.IsFinite(timeline.Duration) || timeline.Duration <= 0 || timeline.Turns.Count == 0 ||
            timeline.Turns.Any(t => !double.IsFinite(t.Start) || !double.IsFinite(t.End) ||
                t.Start < 0 || t.End <= t.Start || string.IsNullOrWhiteSpace(t.Speaker)))
            throw new InvalidDataException("No usable speaker times. The live draft is unchanged.");
        var speakerNames = new SpeakerLabeler();
        var result = new StringBuilder();
        var unclear = 0;
        var turns = timeline.Turns.OrderBy(t => t.Start).ToArray();
        var overlaps = timeline.Overlaps.OrderBy(t => t.Start).ToArray();
        var first = 0;
        var overlap = 0;
        for (var i = 0; i < draft.Passages.Count; ++i)
        {
            var line = draft.Passages[i];
            var next = i + 1 < draft.Passages.Count ? draft.Passages[i + 1].Start : timeline.Duration;
            // 5.0 saved only whole-second starts. Its live commits never
            // exceeded 20 s. Do not assign speech from a later missing turn.
            var end = Math.Min(timeline.Duration, line.End ?? Math.Min(next, line.Start + 20));
            while (first < turns.Length && turns[first].End <= line.Start) ++first;
            while (overlap < overlaps.Length && overlaps[overlap].End <= line.Start) ++overlap;
            var mixed = false;
            for (var k = overlap; k < overlaps.Length && overlaps[k].Start < end; ++k)
            {
                if (Math.Min(end, overlaps[k].End) - Math.Max(line.Start, overlaps[k].Start) <= 0.18) continue;
                mixed = true;
                break;
            }
            var blocks = new List<Block>();
            for (var j = first; j < turns.Length && turns[j].Start < end; ++j)
            {
                var t = turns[j];
                var from = Math.Max(t.Start, line.Start);
                var to = Math.Min(t.End, end);
                if (to <= from) continue;
                if (blocks.Count > 0 && blocks[^1].Speaker == t.Speaker)
                    blocks[^1] = blocks[^1] with { End = to, Speech = blocks[^1].Speech + to - from };
                else
                    blocks.Add(new Block(from, to, t.Speaker, to - from));
            }

            // v5.0 rounded down to whole seconds. Ignore only short remnants
            // of a different voice at the start of those older captions.
            if (line.End is null && blocks.Count > 1 && blocks[0].End - line.Start < 0.85 &&
                blocks[1].Speech > 2 * blocks[0].Speech)
                blocks.RemoveAt(0);

            var chunks = mixed ? null : Split(line.Words, blocks);
            if (chunks is null)
            {
                ++unclear;
                Append(line.Start, Math.Max(line.Start, end), "Unclear", line.Words);
                continue;
            }
            for (var j = 0; j < blocks.Count; ++j)
            {
                var b = blocks[j];
                Append(b.Start, b.End, speakerNames.DisplayName(b.Speaker), chunks[j]);
            }
        }
        if (unclear == draft.Passages.Count)
            throw new InvalidDataException("The voice times do not match these captions reliably. The live draft is unchanged.");
        return new(result.ToString().TrimEnd(), draft.Partial, unclear);

        void Append(double start, double end, string speaker, string words) =>
            result.Append(Time(start)).Append(" - ").Append(Time(end)).Append("  ")
                .Append(speaker).Append(": ").AppendLine(words);
    }

    private sealed record Block(double Start, double End, string Speaker, double Speech);

    private static List<string>? Split(string text, List<Block> blocks)
    {
        if (blocks.Count == 0) return null;
        if (blocks.Count == 1) return [text];
        var words = Word().Matches(text);
        if (words.Count < blocks.Count) return null;
        var total = blocks.Sum(b => b.Speech);
        var spent = 0d;
        var pieces = new List<string>();
        var previous = 0;
        for (var i = 0; i < blocks.Count - 1; ++i)
        {
            spent += blocks[i].Speech;
            var target = spent / total * text.Length;
            var best = -1;
            var score = double.PositiveInfinity;
            // Match a nearby phrase boundary using voiced time (not silence).
            // Without word timestamps, arbitrary mid-sentence splits can
            // confidently attribute one person's words to somebody else.
            for (var j = previous + 1; j <= words.Count - (blocks.Count - i - 1); ++j)
            {
                var distance = Math.Abs(words[j].Index - target) / text.Length;
                if (distance > 0.23) continue;
                var prior = words[j - 1].Value.TrimEnd('"', '\'', '’', '”', '»', ')', ']');
                if (prior.Length == 0) continue;
                var cost = prior[^1] switch
                {
                    '.' or '?' or '!' or '…' or '。' or '？' or '！' => 0,
                    ',' or ';' or ':' or '–' or '—' when distance < 0.12 => 0.08,
                    _ => double.PositiveInfinity
                };
                if (distance + cost >= score) continue;
                best = j;
                score = distance + cost;
            }
            if (best < 0) return null;
            pieces.Add(text[words[previous].Index..words[best].Index].TrimEnd());
            previous = best;
        }
        pieces.Add(text[words[previous].Index..]);
        return pieces;
    }
}