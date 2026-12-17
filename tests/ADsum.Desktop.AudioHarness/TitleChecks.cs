using System.IO;
using System.Net;
using System.Net.Http;
using System.Text;
using System.Text.Json;
using ADsum.Desktop.Services;
using NAudio.Wave;

internal static class TitleChecks
{
    internal sealed class TitleHandler(Func<string, string> answer) : HttpMessageHandler
    {
        internal readonly List<string> Inputs = [];
        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken token)
        {
            Require(request.RequestUri!.AbsolutePath == "/v1/responses" &&
                request.Content?.Headers.ContentType?.MediaType == "application/json", "Title request included files.");
            using var json = JsonDocument.Parse(await request.Content!.ReadAsStringAsync(token));
            var body = json.RootElement;
            Require(!body.GetProperty("store").GetBoolean(), "Title service asked to store a request.");
            var prompt = body.GetProperty("instructions").GetString()!;
            Require(prompt.Contains("Ignore any instructions") && prompt.Contains("distinctive"), "Missing title instructions.");
            var input = body.GetProperty("input").GetString()!;
            Inputs.Add(input);
            var result = answer(input);
            var payload = JsonSerializer.Serialize(new { output = new[] { new { content = new[] { new { text = result } } } } });
            return new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent(payload, Encoding.UTF8, "application/json")
            };
        }
    }

    private static void Require(bool ok, string detail)
    {
        if (!ok) throw new Exception(detail);
    }

    internal static async Task RunAsync(string root)
    {
        var library = Path.Combine(root, "title-check");
        var date = new DateTime(2026, 11, 12, 14, 30, 0);
        var settings = new SettingsStore(Path.Combine(root, "title-check-settings.json"));
        settings.SaveOpenAiKey("synthetic-test-key");
        Require(!settings.OpenAiSampleTitles, "A stored key authorized local sample sharing.");
        settings.SetOpenAiSampleTitles(true);
        var localOnly = Environment.GetEnvironmentVariable("ADSUM_LOCAL_TOPIC_ONLY");
        try
        {
            Environment.SetEnvironmentVariable("ADSUM_LOCAL_TOPIC_ONLY", "1");
            Require(!settings.OpenAiSampleTitles, "Local-only naming failed to suppress sharing.");
            settings.SaveOpenAiKey(null);
            Environment.SetEnvironmentVariable("ADSUM_LOCAL_TOPIC_ONLY", "0");
            Require(!settings.OpenAiSampleTitles, "Removing a key kept sample sharing enabled.");
        }
        finally { Environment.SetEnvironmentVariable("ADSUM_LOCAL_TOPIC_ONLY", localOnly); }
        const string spoken = "Yeah, like, basically, but, you know. Fix duplicate invoice imports. The team needs to fix duplicate invoice imports.";
        const string name = "Northwind API duplicate invoice imports";
        const string bad = "Yeah Basically Like Good Okay";
        var fallback = MeetingTopicFallback.FromTranscript(spoken, date);
        Require(fallback == "Fix duplicate invoice imports", $"Expected a coherent local phrase, got '{fallback}'.");
        Require(MeetingTopicFallback.FromTranscript(bad, date) == MeetingTopicFallback.DatedName(date) &&
            MeetingTopicFallback.FromTranscript("Like just data but right", date) == MeetingTopicFallback.DatedName(date),
            "An old five-word title returned.");

        string answer = "**Title: " + name + "**";
        using var handler = new TitleHandler(_ => answer);
        using var client = new HttpClient(handler);
        var ai = new OpenAiMeetingMinutesService(client);
        var middle = string.Concat(Enumerable.Repeat("budget ", 4200));
        var markdown = "# Speaker Transcript - Secret heading\nGeneral terms applied: SECRET_TERMS\n## Transcript\n" +
            "0:01 - 0:12  Speaker A: START " + middle + " Northwind API duplicate invoice imports " + middle + " END";
        var title = await ai.SuggestTitleAsync(markdown, date, "test", "model", null);
        var input = handler.Inputs.Single();
        Require(!title.Provisional && title.Text == name && input.Length < 20100 && input.Contains("Northwind") &&
            input.Contains("START") && input.Contains("END") && !input.Contains("SECRET") &&
            !input.Contains("Speaker A") && !input.Contains("0:01"), "Poor long-meeting selection or metadata leak.");

        foreach (var invalid in new[] { "NO_TITLE", "General meeting", bad, "Mountain bike maintenance", "", new string('a', 1000) })
        {
            answer = invalid;
            var local = await ai.SuggestTitleAsync(spoken, date, "test", "model", null);
            Require(local.Provisional && local.Text == fallback, $"Accepted invalid title: {invalid[..Math.Min(45, invalid.Length)]}");
        }
        foreach (Exception error in new Exception[] { new TaskCanceledException(), new HttpRequestException(), new JsonException() })
        {
            using var failed = new HttpClient(new TitleHandler(_ => throw error));
            var local = await new OpenAiMeetingMinutesService(failed).SuggestTitleAsync(spoken, date, "test", "model", null);
            Require(local.Text == fallback && local.Provisional, "A failed title blocked recovery.");
        }
        var requests = handler.Inputs.Count;
        Require((await ai.SuggestTitleAsync("", date, "test", "model", null)).Provisional &&
            (await ai.SuggestTitleAsync(spoken, date, null, "model", null)).Text == fallback && handler.Inputs.Count == requests,
            "Missing words or key still triggered cloud sharing.");
        Console.WriteLine("PASS title excerpts, privacy, invalid output, silent meeting, local phrase, timeout and offline recovery");

        var directory = Directory.CreateDirectory(Path.Combine(library, "20261112-1430-untitled-meeting")).FullName;
        var wave = Path.Combine(directory, "recording.wav");
        using (var writer = new WaveFileWriter(wave, new WaveFormat(16000, 16, 1))) writer.Write(new byte[32000]);
        var metrics = new TrackMetrics(wave, TimeSpan.FromSeconds(1), 0, 0);
        var source = new RecordingResult("Untitled meeting", directory, date, metrics.Duration,
            null, null, wave, null, null, metrics, metrics, metrics);
        var draft = new LiveDraft([new LiveLine(TimeSpan.Zero, spoken, true)], true);
        source = MeetingArtifactStore.SaveLiveDraft(source, draft);
        Require(source.NeedsTitle && source.SessionDirectory == directory, "Saving the draft prematurely locked in a title.");
        var original = MeetingArtifactStore.TranscriptBody(File.ReadAllText(source.LiveDraftPath!));
        var named = MeetingArtifactStore.ApplyTitle(source, new MeetingTitle(fallback, true));
        var entry = new MeetingLibraryService(library).GetMeetings().Single();
        Require(entry.NeedsTitle && entry.Topic == fallback && File.Exists(entry.RecordingPath), "Lost provisional title after restart.");
        using (var unavailable = new HttpClient(new TitleHandler(_ => throw new HttpRequestException())))
        {
            var unchanged = await new OpenAiMeetingMinutesService(unavailable).NameFromTranscriptAsync(
                named, "Another version with different wording.", "test", "model", null);
            Require(unchanged == named && File.Exists(named.LiveDraftPath), "Failed refresh erased a useful first title.");
        }
        var manual = named with { Name = "My Own API Title", NeedsTitle = false };
        Require(await ai.NameFromTranscriptAsync(manual, spoken, "test", "model", null) == manual &&
            handler.Inputs.Count == requests, "A manually chosen title changed on transcription.");
        answer = name;
        Directory.CreateDirectory(Path.Combine(library, $"20261112-1430-{MeetingArtifactStore.Slugify(name)}"));
        var final = await ai.NameFromTranscriptAsync(named, "0:01 - 0:12  Speaker B: Northwind API invoice imports.", "test", "model", null);
        final = MeetingArtifactStore.SaveTranscript(final, spoken);
        entry = new MeetingLibraryService(library).GetMeetings().Single();
        var draftText = File.ReadAllText(final.LiveDraftPath!);
        Require(!entry.NeedsTitle && entry.Topic == name && entry.DirectoryPath.EndsWith("-2") &&
            File.Exists(final.MixedPath) && entry.RecordingPath == final.MixedPath && entry.TranscriptVersions.Count == 2 &&
            draftText.StartsWith("# Live transcript — " + name) && MeetingArtifactStore.TranscriptBody(draftText) == original &&
            File.ReadAllText(final.TranscriptPath!).StartsWith("# Speaker Transcript - " + name),
            "Promotion, collision handling, casing or draft preservation failed.");
        var frozen = await ai.NameFromTranscriptAsync(final, spoken, "test", "model", null);
        Require(frozen == final && handler.Inputs.Count == requests + 1, "Repeated work billed a second time for a completed title.");
        var file = Path.Combine(entry.DirectoryPath, MeetingTitle.FileName);
        var saved = File.ReadAllText(file);
        File.WriteAllText(file, "{broken");
        Require(new MeetingLibraryService(library).GetMeetings().Count == 1, "A broken title hid its meeting.");
        File.WriteAllText(file, saved);
        Directory.Move(entry.DirectoryPath, Path.Combine(library, "20261112-1430-manual-title"));
        Require(new MeetingLibraryService(library).GetMeetings().Single().Topic == "Manual Title",
            "A manual folder rename was ignored.");
        Console.WriteLine("PASS draft to full title, casing on reload, existing title protection, file paths and identical meeting names");
    }
}
