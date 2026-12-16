using System.IO;
using System.Text.RegularExpressions;
using ADsum.Desktop.Services;

internal static class SpeakerOnlyChecks
{
    internal static void Run(string root)
    {
        static void Check(bool ok, string detail)
        {
            if (!ok) throw new InvalidOperationException(detail);
        }

        static string Words(string labeled) =>
            Regex.Replace(labeled, @"(?m)^\d+:\d\d:\d\d - \d+:\d\d:\d\d  (Speaker [A-Z]+|Unclear): ", "")
                .ReplaceLineEndings(" ");

        var folder = Directory.CreateDirectory(Path.Combine(root, "new-library", "20261214-1010-weekly")).FullName;
        var empty = new TrackMetrics(null, TimeSpan.Zero, 0, 0);
        var source = new RecordingResult("Weekly", folder, DateTime.Today, TimeSpan.FromSeconds(18),
            null, null, null, null, null, empty, empty, empty);
        var live = new LiveDraft([
            new LiveLine(TimeSpan.FromSeconds(0.15), "Hola, Anna. Ja hi som?", true, TimeSpan.FromSeconds(3.35)),
            new LiveLine(TimeSpan.FromSeconds(4.5), "Yes, we are. Danke schön!", true, TimeSpan.FromSeconds(11)),
            new LiveLine(TimeSpan.FromSeconds(14), "See you on Friday.", true, TimeSpan.FromSeconds(17))
        ], true);
        source = MeetingArtifactStore.SaveLiveDraft(source, live);
        var path = source.LiveDraftPath!;
        var original = File.ReadAllBytes(path);
        var parsed = LiveSpeakerAlignment.Read(File.ReadAllText(path));
        Check(parsed.Partial && parsed.Passages[0].Start == 0.15 && parsed.Passages[0].End == 3.35, "lost timing or partial status");
        var times = new SpeakerTimeline(18, [
            new(0, 1, "X"), new(1.2, 3.3, "X"), new(3.4, 4.4, "other"),
            new(4.8, 7.6, "Y"), new(8, 10.8, "X"), new(14.1, 16.9, "Y")
        ], []);
        var result = LiveSpeakerAlignment.Label(parsed, times);
        Check(result.Partial && result.Unclear == 0 && result.Text.Contains("Speaker B: Yes, we are.") &&
            result.Text.Contains("Speaker A: Danke schön!") && result.Text.Contains("Speaker B: See you"),
            "diarization missed a change of speaker or a returning voice");
        Check(Words(result.Text) == string.Join(" ", live.Lines.Select(l => l.Text)), "changed live words");
        var first = MeetingArtifactStore.SaveLiveSpeakers(source, result);
        var second = MeetingArtifactStore.SaveLiveSpeakers(first, result);
        Check(first.TranscriptPath != second.TranscriptPath && File.ReadAllBytes(path).SequenceEqual(original),
            "overwrote a draft or previous version");
        Check(MeetingArtifactStore.TranscriptBody(File.ReadAllText(first.TranscriptPath!)).StartsWith("Partial draft."),
            "lost partial warning");
        var item = new MeetingLibraryService(Path.GetDirectoryName(folder)).GetMeetings().Single();
        Check(item.TranscriptVersions.Count == 3 &&
            item.TranscriptVersions.Count(v => v.ModelId == TranscriptionModelCatalog.LiveSpeakersId) == 2,
            "missing labeled copies in library");
        Check(!TranscriptionModelCatalog.All.Contains(TranscriptionModelCatalog.LiveSpeakers),
            "a live-only action became a general model");

        var old = LiveSpeakerAlignment.Read("[00:00:00] Good day.\r\n\r\n[00:00:04] Hello.\n\n[00:00:08] Not sure.");
        var earlier = LiveSpeakerAlignment.Label(old, new SpeakerTimeline(14,
            [new(0.4, 3.1, "X"), new(4.7, 7.5, "Y"), new(9.2, 12.1, "X")], [new(9.5, 11.1)]));
        Check(earlier.Unclear == 1 && earlier.Text.Contains("Unclear: Not sure.") &&
            Words(earlier.Text) == "Good day. Hello. Not sure.", "old draft or overlapping voices");
        var ambiguous = LiveSpeakerAlignment.Label(
            LiveSpeakerAlignment.Read("[00:00:00] one unbroken phrase\n[00:00:08] still here"),
            new SpeakerTimeline(12, [new(0, 4, "X"), new(4, 8, "Y"), new(8, 12, "X")], []));
        Check(ambiguous.Unclear == 1 && ambiguous.Text.Contains("Unclear: one unbroken phrase"),
            "guessed a boundary without evidence");

        foreach (var bad in new[] { "", "missing stamps", "[00:00:12] Late\n[00:00:01] Early",
                     "preamble\n[00:00:01] Good day.", "[00:00:30.000 - 00:00:04.000] Invalid" })
        {
            try { LiveSpeakerAlignment.Read(bad); throw new Exception("Invalid draft accepted."); }
            catch (InvalidDataException) { }
        }
        Console.WriteLine("PASS speaker-only labeling: exact words, legacy live text, timing, uncertainty, revisions, invalid drafts");
    }
}