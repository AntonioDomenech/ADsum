using System.Diagnostics;
using System.IO;
using ADsum.Desktop.Services;

internal static class DeletionChecks
{
    public static void Run(string root)
    {
        var testRoot = Path.Combine(root, "deletion");
        var library = Path.Combine(testRoot, "Recordings");
        var documents = Path.Combine(testRoot, "Documents", "Transcripts");
        var oneDrive = Path.Combine(testRoot, "OneDrive", "Documents", "Transcripts");
        var trash = Path.Combine(testRoot, "Trash");
        Directory.CreateDirectory(trash);
        var movedPaths = new List<string>();
        void MoveToTestTrash(string path, bool directory)
        {
            var destination = Path.Combine(trash, Guid.NewGuid().ToString("N"));
            if (directory) Directory.Move(path, destination);
            else File.Move(path, destination);
            movedPaths.Add(path);
        }
        var service = new MeetingDeletionService(library, [documents, oneDrive], MoveToTestTrash);
        var name = "20260923-0900-delete-check";
        var meeting = CreateMeeting(library, name);
        var mirror = CreateMeeting(documents, name);
        var cloudMirror = CreateMeeting(oneDrive, name);
        var neighbour = CreateMeeting(library, "20260923-1000-keep-me");

        var audio = service.Plan(meeting, MeetingFileParts.Audio, false);
        Assert(audio.Targets.Count == 5, "audio selection omitted a raw/original/compressed/legacy track");
        var result = service.Execute(audio);
        Assert(result.Error is null && result.Moved == 5, "partial audio deletion failed");
        Assert(File.Exists(Path.Combine(meeting, "transcription-gpt-transcribe-check.md")), "audio deletion removed transcript");
        Assert(File.Exists(Path.Combine(meeting, "personal-note-123.md")), "audio deletion removed notes");
        Assert(File.Exists(Path.Combine(mirror, "recording.wav")), "local-only deletion touched a copy");
        Assert(File.Exists(Path.Combine(neighbour, "recording.wav")), "deletion touched another meeting");

        var transcripts = service.Plan(meeting, MeetingFileParts.Transcripts, true);
        Assert(transcripts.Targets.Count == 6, "all transcript versions and copies were not selected");
        result = service.Execute(transcripts);
        Assert(result.Error is null && result.Moved == 6, "transcript deletion failed");
        Assert(!File.Exists(Path.Combine(cloudMirror, "transcription.md")), "OneDrive transcript copy survived");
        Assert(File.Exists(Path.Combine(cloudMirror, "personal-note-123.md")), "transcript deletion removed a personal note");

        result = service.Execute(service.Plan(meeting, MeetingFileParts.PersonalNotes, false));
        Assert(result.Moved == 4 && result.Error is null, "personal notes/draft/notebook/screenshot selection is incomplete");
        Assert(File.Exists(Path.Combine(meeting, "notes-check.md")), "personal-note deletion removed generated minutes");
        result = service.Execute(service.Plan(meeting, MeetingFileParts.Minutes, false));
        Assert(result.Moved == 2 && result.Error is null, "modern and legacy minutes were not selected");
        Assert(File.Exists(Path.Combine(meeting, "keep.txt")), "partial deletion removed an unrelated file");

        var calls = movedPaths.Count;
        ExpectFailure(() => service.Plan(library, MeetingFileParts.All, true, true));
        ExpectFailure(() => service.Plan(testRoot, MeetingFileParts.All, true, true));
        ExpectFailure(() => service.Plan(Path.Combine(library, "..", "outside"), MeetingFileParts.All, true, true));
        ExpectFailure(() => service.Plan(Path.Combine(meeting, "nested"), MeetingFileParts.All, true, true));
        ExpectFailure(() => service.Plan(meeting, MeetingFileParts.None, false));
        ExpectFailure(() => service.Plan(Path.Combine(library, "missing"), MeetingFileParts.All, false, true));
        Assert(movedPaths.Count == calls, "invalid selections reached the recycler");

        var linked = Path.Combine(meeting, "linked");
        CreateJunction(linked, neighbour);
        try { ExpectFailure(() => service.Plan(meeting, MeetingFileParts.All, true, true)); }
        finally { Directory.Delete(linked); }
        Assert(File.Exists(Path.Combine(neighbour, "keep.txt")), "link traversal touched another meeting");

        var everything = service.Plan(meeting, MeetingFileParts.None, true, true);
        Assert(everything.Targets.Count == 3 && everything.Targets.All(t => t.IsDirectory), "delete everything did not cover three matching folders");
        Assert(everything.Targets[0].Path == meeting && everything.Targets[1].Path == mirror,
            "copies would be deleted before their upstream sources");
        // Replacing a planned folder with a junction must be caught before the first move.
        var savedMirror = mirror + "-saved";
        Directory.Move(mirror, savedMirror);
        CreateJunction(mirror, neighbour);
        try { ExpectFailure(() => service.Execute(everything)); }
        finally { Directory.Delete(mirror); Directory.Move(savedMirror, mirror); }
        Assert(Directory.Exists(meeting), "preflight partially deleted the source before rejecting a linked copy");

        var failing = new MeetingDeletionService(library, [documents, oneDrive], (_, _) => throw new IOException("locked fixture"));
        result = failing.Execute(everything);
        Assert(result.Moved == 0 && result.Error?.Contains("locked fixture") == true, "recycle failure was reported as success");
        Assert(Directory.Exists(cloudMirror), "a source failure deleted a later copy");
        var cancelled = new MeetingDeletionService(library, [documents, oneDrive], (_, _) => throw new OperationCanceledException());
        result = cancelled.Execute(everything);
        Assert(result.Cancelled && result.Moved == 0 && Directory.Exists(meeting), "cancellation was not preserved");
        var noOp = new MeetingDeletionService(library, [documents, oneDrive], (_, _) => { });
        result = noOp.Execute(everything);
        Assert(result.Moved == 0 && result.Error is not null, "a silent recycle failure was accepted");

        result = service.Execute(everything);
        Assert(result.Error is null && result.Moved == 3, "whole meeting deletion failed");
        Assert(!Directory.Exists(meeting) && !Directory.Exists(mirror) && !Directory.Exists(cloudMirror), "whole meeting deletion left a copy");
        Assert(Directory.Exists(neighbour), "whole meeting deletion touched a neighbour");
        Assert(new MeetingLibraryService(library).GetMeetings().Count == 1, "deleted meeting remained in the library");
        Console.WriteLine("PASS deletion: individual parts, all versions, local-only, exported copies, whole folders, neighbours, path boundaries, junctions, revalidation, failures, cancellation, library refresh");
    }

    public static void RunRecycleBinCheck(string root)
    {
        var library = Path.Combine(root, "actual-recycle-check");
        var meeting = Path.Combine(library, "20260923-0900-adsum-disposable-recycle-test");
        Directory.CreateDirectory(meeting);
        File.WriteAllText(Path.Combine(meeting, "transcription.md"), "Disposable ADsum deletion test. No user recording.");
        var service = new MeetingDeletionService(library, []);
        var result = service.Execute(service.Plan(meeting, MeetingFileParts.All, false, true));
        Assert(result.Moved == 1 && result.Error is null && !result.Cancelled && !Directory.Exists(meeting), "Windows Recycle Bin operation failed");
        Console.WriteLine($"PASS Windows Recycle Bin: disposable test folder moved from {meeting}");
    }

    public static void RunDialogChecks(string root)
    {
        Exception? failure = null;
        var thread = new Thread(() =>
        {
            try
            {
                var app = new ADsum.Desktop.App();
                app.InitializeComponent();
                var library = Path.Combine(root, "dialog", "Recordings");
                var documents = Path.Combine(root, "dialog", "Documents");
                var meeting = CreateMeeting(library, "20260923-0900-dialog-check");
                CreateMeeting(documents, Path.GetFileName(meeting));
                var item = new MeetingLibraryService(library).GetMeetings().Single();
                var dialog = new ADsum.Desktop.DeleteRecordingDialog(item, new MeetingDeletionService(library, [documents]));
                Assert(dialog.Plan!.Targets.Count == 5 && dialog.Plan.Targets.All(t => !t.IsDirectory), "default dialog did not select audio only");
                ((System.Windows.Controls.CheckBox)dialog.FindName("CopiesCheck")).IsChecked = true;
                Assert(dialog.Plan!.Targets.Count == 10, "copy option did not update the preview");
                ((System.Windows.Controls.RadioButton)dialog.FindName("EverythingRadio")).IsChecked = true;
                Assert(dialog.Plan!.Targets.Count == 2 && dialog.Plan.Targets.All(t => t.IsDirectory), "whole meeting mode did not update the preview");
                ((System.Windows.Controls.RadioButton)dialog.FindName("ChoosePartsRadio")).IsChecked = true;
                ((System.Windows.Controls.CheckBox)dialog.FindName("AudioCheck")).IsChecked = false;
                Assert(!((System.Windows.Controls.Button)dialog.FindName("ConfirmButton")).IsEnabled, "empty selection can be confirmed");
                ((System.Windows.Controls.CheckBox)dialog.FindName("TranscriptsCheck")).IsChecked = true;
                Assert(dialog.Plan!.Targets.Count == 4, "transcript-only dialog selection is wrong");
                dialog.Close();
                Assert(Directory.GetFiles(meeting).Length == 14, "opening/changing/cancelling the dialog deleted data");

                var window = new ADsum.Desktop.MainWindow(new MeetingLibraryService(library));
                var update = typeof(ADsum.Desktop.MainWindow).GetMethod("UpdateLibrarySelectionState", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!;
                var deleteButton = window.LibraryDeleteButton;
                window.LibraryList.ItemsSource = new[] { item };
                window.LibraryList.SelectedItem = item;
                update.Invoke(window, null);
                Assert(deleteButton.IsEnabled, "idle meeting cannot be deleted");
                foreach (var (fieldName, state) in new[] { ("_phase", "Recording"), ("_phase", "Saving"), ("_compressionMigrationActive", "true") })
                {
                    var field = typeof(ADsum.Desktop.MainWindow).GetField(fieldName, System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!;
                    var saved = field.GetValue(window);
                    field.SetValue(window, field.FieldType.IsEnum ? Enum.Parse(field.FieldType, state) : bool.Parse(state));
                    update.Invoke(window, null);
                    Assert(!deleteButton.IsEnabled, "busy state permits deletion: " + state);
                    field.SetValue(window, saved);
                }
                var frozen = item with { IsReadOnly = true };
                window.LibraryList.ItemsSource = new[] { frozen };
                window.LibraryList.SelectedItem = frozen;
                update.Invoke(window, null);
                Assert(!deleteButton.IsEnabled && !window.LibraryContinueNotesButton.IsEnabled &&
                    !window.LibraryTranscribeButton.IsEnabled && !window.LibraryCreateNotesButton.IsEnabled,
                    "earlier library permits a change");
                window.LibraryList.SelectedItem = null;
                update.Invoke(window, null);
                Assert(!deleteButton.IsEnabled, "missing selection permits deletion");
                window.Close();
                Console.WriteLine("PASS deletion dialog: audio default, parts, copies, everything, empty selection, cancel, idle/busy/missing selection");
            }
            catch (Exception ex) { failure = ex; }
        });
        thread.SetApartmentState(ApartmentState.STA);
        thread.Start();
        thread.Join();
        if (failure is not null) throw new InvalidOperationException("Deletion UI checks failed", failure);
    }

    private static string CreateMeeting(string root, string name)
    {
        var directory = Path.Combine(root, name);
        Directory.CreateDirectory(directory);
        foreach (var file in new[] { "recording.wav", "recording-compressed.mp3", "microphone.wav", "system.wav", "mixed.wav",
            "transcription.md", "transcription-gpt-transcribe-check.md", "notes-check.md", "meeting-minutes.md",
            "personal-note-123.md", "personal-note-draft.json", "personal-notes.md", "screenshot-001.png", "keep.txt" })
        {
            if (file.EndsWith(".wav", StringComparison.Ordinal))
            {
                using var writer = new NAudio.Wave.WaveFileWriter(Path.Combine(directory, file), new NAudio.Wave.WaveFormat(16000, 16, 1));
                writer.Write(new byte[320], 0, 320);
            }
            else File.WriteAllText(Path.Combine(directory, file), "disposable " + file);
        }
        return directory;
    }

    private static void CreateJunction(string link, string target)
    {
        var start = new ProcessStartInfo("cmd.exe") { UseShellExecute = false, CreateNoWindow = true, RedirectStandardOutput = true, RedirectStandardError = true };
        foreach (var argument in new[] { "/c", "mklink", "/J", link, target }) start.ArgumentList.Add(argument);
        using var process = Process.Start(start)!;
        var output = process.StandardOutput.ReadToEnd() + process.StandardError.ReadToEnd();
        process.WaitForExit();
        Assert(process.ExitCode == 0, "could not create junction fixture: " + output);
    }

    private static void Assert(bool condition, string message)
    {
        if (!condition) throw new InvalidOperationException(message);
    }

    private static void ExpectFailure(Action action)
    {
        try { action(); }
        catch (Exception ex) when (ex is InvalidOperationException or ArgumentException or IOException) { return; }
        throw new InvalidOperationException("Unsafe or invalid delete request was accepted.");
    }
}
