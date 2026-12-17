using System.Text.RegularExpressions;

namespace ADsum.Desktop.Services;

/// <summary>Offline fallback. Choose a phrase actually spoken, never a bag of frequent words.</summary>
public static partial class MeetingTopicFallback
{
    private static readonly HashSet<string> Fillers = new(
        ("""
        a about after again all already also am an and any are as at do because been before being but by can
        could did didn does doing don don't down each else everyone first for from get give going good great
        had has have hello here hey hi how i if in into is it it's its just kind know let let's like look
        lot maybe me mean meeting more much my need no not now of oh ok okay on one or other our out please
        really recording right said same say see should so some something sorry speaker still than thank
        thanks that that's the their then there these they thing things think this those through to today too
        transcript try um uh up use very want was we well were what when where which who will with would yeah
        yes you your basically actually exactly sure fine perfect anything everything everyone
        another around ask away back be become between bit both bye came cannot care certain come comes coming day
        definitely different done during each else even every few forward give go goes got getting having here
        hope important keep later less little look looking lot make makes making many may might much must myself
        new next now number once only other overall over people point pretty probably provide put question really
        reason same saying see send since someone sometimes start starting still stuff take taking talk talking
        tell time times together trying two under understand until using via way whatever while why without working
        general discussion update chat call summary conversation topic title untitled unknown unavailable
        ahora aquí bien bueno como con cuando de del donde el en entonces es esta este esto gracias hacer hay
        hemos hola la las lo los más muy no nos para pero por porque pues que qué se si sin sobre son sus
        también tiene todos un una uno vamos ya yo vale sí és amb com els per això gràcies
        aber auch also das dass der die ein eine es für haben hallo ich in ist ja mit nicht noch oder so
        und wir zu genau dann danke schon mal gut jetzt
        """).Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries), StringComparer.OrdinalIgnoreCase);

    [GeneratedRegex(@"(?im)^[ \t]*(?:\[[\d:. \-]+\][ \t]*|(?:[\d:.]+ - [\d:.]+[ \t]+)?Speaker [\w?]+:[ \t]*|Partial draft\. Some speech may be missing\.[ \t]*$|Note: the compressed MP3 was split[^\n]*|Note: The two passes disagreed[^\n]*|GPT Transcribe wording without speaker labels:|Original speaker turns from the speaker pass:)")]
    private static partial Regex Markers();

    [GeneratedRegex(@"[\p{L}\p{N}]+(?:[-'’][\p{L}\p{N}]+)*")]
    private static partial Regex Words();

    internal static string Speech(string text) =>
        Markers().Replace(MeetingArtifactStore.TranscriptBody(text), "").Trim();

    private static bool Useful(string word) =>
        word.Length is >= 2 and <= 40 && !Fillers.Contains(word) && char.IsLetter(word[0]) &&
        !word.Contains('\'') && !word.Contains('’');

    internal static bool HasSubject(string text) =>
        Words().Matches(text).Any(match => Useful(match.Value));

    internal static bool IsGrounded(string title, string speech)
    {
        // Require a recognizable term from the evidence. Allow spacing and
        // plural differences in spoken names and acronyms.
        var source = string.Concat(Words().Matches(speech).Select(w => w.Value));
        return Words().Matches(title).Select(w => w.Value).Where(Useful)
            .Any(w => source.Contains(w.Length > 5 ? w[..^1] : w, StringComparison.OrdinalIgnoreCase));
    }

    internal static string DatedName(DateTime startedAt) => $"Recording · {startedAt:yyyy-MM-dd HH:mm}";

    public static string FromTranscript(string transcript, DateTime startedAt)
    {
        // Score contiguous phrases by recurrence and distinctive spelling.
        // Never join unrelated words across turns, punctuation or hesitations.
        var text = Speech(transcript);
        var counts = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        var tail = new List<string>(5);
        var end = 0;
        foreach (Match match in Words().Matches(text))
        {
            var word = match.Value;
            if (match.Index > end && text.AsSpan(end, match.Index - end).ContainsAnyExcept(' ', '\t'))
                tail.Clear();
            end = match.Index + match.Length;
            if (!Useful(word)) { tail.Clear(); continue; }
            if (tail.Count == 5) tail.RemoveAt(0);
            tail.Add(word);
            var phrase = word;
            for (var i = tail.Count - 1; i >= 0; --i)
            {
                if (i < tail.Count - 1) phrase = tail[i] + " " + phrase;
                counts[phrase] = counts.GetValueOrDefault(phrase) + 1;
            }
        }

        double Score(string word) => Math.Log2(1 + counts[word]) +
            (word.Skip(1).Any(char.IsUpper) ? 2.25 : 0) + Math.Min(word.Length, 10) * 0.1;
        string? best = null;
        double highest = 0;
        foreach (var (candidate, occurrences) in counts)
        {
            if (candidate.Length > 75 || !candidate.Contains(' ')) continue;
            if (text.Length > 2000 && occurrences == 1) continue;
            var chunk = candidate.Split(' ');
            if (chunk.Distinct(StringComparer.OrdinalIgnoreCase).Count() != chunk.Length) continue;
            // An expression repeated as a unit beats a one-off string of
            // individually common words. Prefer subjects over a list of names.
            var score = chunk.Sum(Score) / Math.Sqrt(chunk.Length) + Math.Log2(occurrences) * 2.65
                - 0.25 * Math.Max(chunk.Length - 3, 0)
                - 2 * chunk.Skip(1).Count(w => char.IsUpper(w[0]) && w.Skip(1).All(char.IsLower));
            if (score <= highest) continue;
            highest = score;
            best = candidate;
        }
        best ??= counts.Where(x => x.Value >= 3 && !x.Key.Contains(' ') && x.Key.Length >= 4)
            .OrderByDescending(x => Score(x.Key)).Select(x => x.Key).FirstOrDefault();
        return best is null ? DatedName(startedAt) : char.ToUpperInvariant(best[0]) + best[1..];
    }
}
