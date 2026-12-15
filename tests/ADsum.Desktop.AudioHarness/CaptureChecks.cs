using System.IO;
using System.Windows;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using ADsum.Desktop.Services;

internal static class CaptureChecks
{
    public static void Run(string root)
    {
        Exception? failure = null;
        var thread = new Thread(() => { try { Check(root); } catch (Exception ex) { failure = ex; } });
        thread.SetApartmentState(ApartmentState.STA);
        thread.Start();
        thread.Join();
        if (failure is not null) throw new InvalidOperationException("Capture checks failed", failure);
    }

    private static void Check(string root)
    {
        var libraryRoot = Path.Combine(root, "captures");
        var folder = Path.Combine(libraryRoot, "20260908-1300-untitled-meeting");
        Directory.CreateDirectory(folder);
        var text = "Idea: café, 日本語 & NORTHWIND\n\n- Follow up on the budget\n- Ask why";
        var note = SessionCapture.Create(text, TimeSpan.FromSeconds(4525));
        SessionCaptureStore.SaveDraft(folder, note);
        Assert(SessionCaptureStore.LoadDraft(folder) == note, "draft did not survive reopening");
        var path = SessionCaptureStore.SaveNote(folder, note);
        Assert(File.ReadAllText(path).Contains("# 01:15:25"), "note file is missing a readable recording timestamp");
        SessionCaptureStore.SaveNote(folder, note);
        Assert(SessionCaptureStore.Load(folder).Count == 1, "retry duplicated the same note");
        Assert(SessionCaptureStore.Load(folder)[0].Text == text, "multiline Unicode note changed");
        ExpectFailure(() => SessionCaptureStore.SaveNote(folder, note with { Text = "different text" }));
        Assert(SessionCaptureStore.Load(folder)[0].Text == text, "saved note was overwritten");
        SessionCaptureStore.ClearDraft(folder);
        Assert(SessionCaptureStore.LoadDraft(folder) is null, "committed draft was not cleared");

        var pixels = Enumerable.Repeat((byte)128, 64 * 32 * 4).ToArray();
        var bitmap = BitmapSource.Create(64, 32, 96, 96, PixelFormats.Bgra32, null, pixels, 64 * 4);
        bitmap.Freeze();
        var screenshot = SessionCaptureStore.SaveScreenshot(folder, bitmap, TimeSpan.FromSeconds(61));
        var screenshotPath = Path.Combine(folder, screenshot.ImageFile!);
        using (var stream = File.OpenRead(screenshotPath))
        {
            var saved = BitmapDecoder.Create(stream, BitmapCreateOptions.None, BitmapCacheOption.OnLoad).Frames[0];
            Assert(saved.PixelWidth == 64 && saved.PixelHeight == 32, "PNG dimensions changed");
        }
        var originalBytes = File.ReadAllBytes(screenshotPath);
        SessionCaptureStore.SaveScreenshot(folder, bitmap, TimeSpan.FromSeconds(61));
        Assert(Directory.GetFiles(folder, "screenshot-*.png").Length == 2, "same-second screenshots collided");
        Assert(SessionCaptureStore.Load(folder).Count == 3, "screenshot not listed with notes");
        ExpectFailure(() => SessionCaptureStore.SaveNote(folder, note with { Id = Guid.NewGuid().ToString("N"), ImageFile = "../outside.png" }));
        ExpectFailure(() => SessionCaptureStore.SaveNote(folder, note with { Id = "../bad" }));

        var after = SessionCapture.Create("Review after recording", null);
        SessionCaptureStore.SaveNote(folder, after);
        Assert(after.TimeLabel == "After recording", "post-recording note invented an audio timestamp");
        SessionCaptureStore.SaveDraft(folder, SessionCapture.Create("Unfinished thought", TimeSpan.FromSeconds(72)));
        var metrics = new TrackMetrics(null, TimeSpan.Zero, 0, 0);
        var source = new RecordingResult("Untitled meeting", folder, new DateTime(2026, 9, 8, 13, 0, 0),
            TimeSpan.FromMinutes(80), null, null, null, null, null, metrics, metrics, metrics);
        var renamed = MeetingArtifactStore.SaveTranscript(source, "1:00 - 1:10  Speaker A: budget", "Budget review");
        Assert(renamed.SessionDirectory != folder && !Directory.Exists(folder), "topic rename did not move the folder");
        Assert(SessionCaptureStore.Load(renamed.SessionDirectory).Count == 4, "rename lost captures");
        Assert(SessionCaptureStore.LoadDraft(renamed.SessionDirectory)?.Text == "Unfinished thought", "rename lost the draft");
        Assert(File.ReadAllBytes(Path.Combine(renamed.SessionDirectory, screenshot.ImageFile!)).SequenceEqual(originalBytes), "rename changed screenshot bytes");
        ExpectFailure(() => SessionCaptureStore.SaveDraft(folder, after));
        Assert(!Directory.Exists(folder), "draft save recreated stale folder");
        var notebook = File.ReadAllText(SessionCaptureStore.ExportNotebook(renamed.SessionDirectory));
        Assert(notebook.Contains(text) && notebook.Contains(screenshot.ImageFile!) && notebook.Contains("transcription-") && notebook.Contains("Unfinished thought"), "notebook lost notes, links or draft");
        var meeting = new MeetingLibraryService(libraryRoot).GetMeetings().Single();
        Assert(!meeting.HasMinutes, "personal notes were mistaken for AI minutes");
        Assert(Directory.EnumerateFiles(renamed.SessionDirectory, "*.tmp").Count() == 0, "temporary capture files remain");

        var transcript = "# Transcript\n\n0:00 - 0:59  Speaker A: first\n1:00 - 1:40  Speaker B: second\n1:15:00 - 1:16:00  Speaker A: later";
        Assert(transcript[SessionCaptureStore.FindTranscriptPosition(transcript, 70)..].TrimStart().StartsWith("1:00"), "cloud timestamp lookup failed");
        Assert(transcript[SessionCaptureStore.FindTranscriptPosition(transcript, 4525)..].TrimStart().StartsWith("1:15:00"), "hour timestamp lookup failed");
        Assert(SessionCaptureStore.FindTranscriptPosition("[00:05 - 00:10] Speaker A: hi", 6) == 0, "bracket timestamp lookup failed");
        Assert(SessionCaptureStore.FindTranscriptPosition("No timestamp", 70) == -1, "invented transcript position");
        Assert(SessionCaptureStore.FindTranscriptPosition(transcript, 0) == transcript.IndexOf("0:00", StringComparison.Ordinal), "transcript navigation selected a blank line");
        var rect = ScreenCaptureService.SelectionPixels(new Point(500, 300), new Point(100, 50), new Size(1000, 600), 2000, 1200);
        Assert(rect == new Int32Rect(200, 100, 800, 500), "reverse drag or scaled screen crop failed");
        var clipped = ScreenCaptureService.SelectionPixels(new Point(-10, -10), new Point(1100, 700), new Size(1000, 600), 2000, 1200);
        Assert(clipped == new Int32Rect(0, 0, 2000, 1200), "screen edge crop failed");
        Console.WriteLine("PASS captures: draft recovery, Unicode, retries, PNGs, unique names, folder rename, export, transcript navigation, DPI crop");
    }

    private static void Assert(bool condition, string message) { if (!condition) throw new InvalidOperationException(message); }
    private static void ExpectFailure(Action action)
    {
        try { action(); } catch (Exception ex) when (ex is IOException or InvalidDataException) { return; }
        throw new InvalidOperationException("Expected unsafe or conflicting write to fail");
    }
}
