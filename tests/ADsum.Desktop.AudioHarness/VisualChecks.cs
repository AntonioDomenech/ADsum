using System.Collections.ObjectModel;
using System.IO;
using System.Reflection;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Threading;
using ADsum.Desktop;
using ADsum.Desktop.Services;
using NAudio.Wave;

/// <summary>Render the actual controls off screen. No desktop capture, microphone or network.</summary>
internal static class VisualChecks
{
    private const BindingFlags Instance = BindingFlags.Instance | BindingFlags.NonPublic;

    internal static void Run(string root, string output, bool checkPlayback)
    {
        Exception? error = null;
        var thread = new Thread(() =>
        {
            var dispatcher = Dispatcher.CurrentDispatcher;
            dispatcher.UnhandledException += (_, e) =>
            {
                error = e.Exception;
                e.Handled = true;
                dispatcher.BeginInvokeShutdown(DispatcherPriority.Send);
            };
            dispatcher.InvokeAsync(async () =>
            {
                try { await RenderAsync(root, output, checkPlayback); }
                catch (Exception ex) { error = ex; }
                finally { dispatcher.BeginInvokeShutdown(DispatcherPriority.Background); }
            });
            Dispatcher.Run();
        }) { IsBackground = true };
        thread.SetApartmentState(ApartmentState.STA);
        thread.Start();
        if (!thread.Join(TimeSpan.FromSeconds(60))) throw new TimeoutException("WPF render timeout.");
        if (error is not null) throw new InvalidOperationException("WPF check failed", error);
    }

    private static void CheckDropdownToolTip(ComboBox combo)
    {
        // Lay out the real menu off screen so its items already have a visual parent.
        combo.ApplyTemplate();
        var menu = (System.Windows.Controls.Primitives.Popup)combo.Template.FindName("PART_Popup", combo);
        var bounds = new Size(420, 310);
        menu.Child.Measure(bounds);
        menu.Child.Arrange(new Rect(menu.Child.DesiredSize));
        if (combo.SelectedItem is ComboBoxItem item && VisualTreeHelper.GetParent(item) is null)
            throw new Exception($"{combo.Name} did not render its selected item.");

        var tip = new ToolTip { Content = ToolTipService.GetToolTip(combo) };
        tip.Measure(bounds);
        if (tip.Content is not string label || string.IsNullOrWhiteSpace(label) || label != combo.Text)
            throw new Exception($"{combo.Name} tooltip should show the selected text.");
        Console.WriteLine($"PASS {combo.Name} tooltip: {label}");
    }

    private static void ShowOffScreen(Window w, int width, int height)
    {
        w.ShowActivated = false;
        w.ShowInTaskbar = false;
        w.WindowStartupLocation = WindowStartupLocation.Manual;
        w.Left = -24000;
        w.Top = -23000;
        w.Opacity = 0;
        w.WindowStyle = WindowStyle.None;
        w.ResizeMode = ResizeMode.NoResize;
        w.Width = width;
        w.Height = height;
        w.Show();
    }

    private static async Task RenderAsync(string root, string output, bool checkPlayback)
    {
        Directory.CreateDirectory(output);
        var library = Path.Combine(root, "Recordings");
        var old = Path.Combine(root, "Originals");
        var meeting = Path.Combine(library, "20261214-1030-studio-planning");
        var transcript = """
            0:00 - 0:08  Speaker A: Shall we start with the spring collection? I'd like to see the new colours in daylight.

            0:08 - 0:18  Speaker B: The photographer can come on Friday. The samples should arrive at the studio on Thursday afternoon.

            0:18 - 0:28  Speaker A: Perfect. Let's set aside the first hour for the portraits and then move to the courtyard.

            0:28 - 0:35  Speaker B: I'll check the forecast and reserve the indoor space as a backup.
            """;
        foreach (var name in new[] { "20261214-1030-studio-planning", "20261213-0930-design-review", "20261211-1600-launch-checklist",
            "20261210-1130-spring-collection", "20261209-1415-creative-team", "20261208-1000-website-updates", "20261207-0900-weekly-catch-up" })
        {
            var folder = Directory.CreateDirectory(Path.Combine(library, name)).FullName;
            File.WriteAllText(Path.Combine(folder, "transcription-local-whisper-pyannote-sample.md"), transcript);
            using var wave = new WaveFileWriter(Path.Combine(folder, "recording.wav"), new WaveFormat(16000, 16, 1));
            wave.Write(new byte[32000 * 35], 0, 32000 * 35);
        }
        var interrupted = Path.Combine(library, "20261213-0930-design-review");
        MeetingArtifactStore.TryRecordWarning(interrupted, "Recording interrupted. Some audio may be missing.");
        var archived = Directory.CreateDirectory(Path.Combine(old, "20261201-0930-studio-brief")).FullName;
        File.Copy(Path.Combine(meeting, "recording.wav"), Path.Combine(archived, "recording.wav"));
        File.WriteAllText(Path.Combine(archived, "transcription-local-whisper-pyannote-brief.md"), transcript);
        var earlierVersion = Path.Combine(archived, "transcription.md");
        File.WriteAllText(earlierVersion, "Original studio transcript.");
        File.SetLastWriteTimeUtc(earlierVersion, DateTime.UtcNow.AddDays(-1));
        var earlierWrite = File.GetLastWriteTimeUtc(earlierVersion);
        var previous = Directory.CreateDirectory(Path.Combine(old, "20260101-0900-synthetic-archive")).FullName;
        var note = Path.Combine(previous, "transcription.md");
        File.WriteAllText(note, new string('a', 150000) + "\n2:01 - 2:05  Speaker A: Needle beyond the first page.");
        var original = File.GetLastWriteTimeUtc(note);
        File.WriteAllText(Path.Combine(meeting, "meeting-minutes.md"), "# Studio schedule\n\nFriday at 9 am. Bring the spring samples.");
        File.WriteAllText(Path.Combine(meeting, "transcription-live-draft.md"), "[00:00:00] Shall we start with the spring collection?");
        File.SetLastWriteTimeUtc(Path.Combine(meeting, "transcription-live-draft.md"), DateTime.UtcNow.AddMinutes(-3));
        var origin = new DateTimeOffset(2026, 12, 14, 10, 30, 0, TimeSpan.Zero);
        foreach (var (time, text) in new[] { (3, "Compare the swatches by the window."), (12, "Confirm delivery on Thursday afternoon."),
            (14, "Confirm studio access on Friday and check the weather forecast the day before.") })
            SessionCaptureStore.SaveNote(meeting, SessionCapture.Create(text, TimeSpan.FromSeconds(time)) with { CreatedAt = origin.AddSeconds(time) });
        var settings = new SettingsStore(Path.Combine(root, "settings.json"));
        if (!settings.AutoTranscribe || settings.DesktopModel.Id != TranscriptionModelCatalog.GptTranscribeId)
            throw new Exception("New profile must automatically transcribe with GPT and speaker labels.");
        var ephemeral = Guid.NewGuid().ToString("N");
        settings.SaveOpenAiKey(ephemeral);
        if (settings.LiveTranscription || settings.OpenAiKey != ephemeral ||
            File.ReadAllText(Path.Combine(root, "settings.json")).Contains(ephemeral))
            throw new Exception("Test key not protected or live enabled without consent.");
        settings.SetCaptionDelay("minimal");
        settings.SaveGeneralSettings(TranscriptionModelCatalog.HybridId, ["Meetings", "Meetings", "NORTHWIND"]);
        var reopened = new SettingsStore(Path.Combine(root, "settings.json"));
        if (reopened.CaptionDelay != "minimal" || reopened.SelectedTranscriptionModel.Id != TranscriptionModelCatalog.HybridId ||
            reopened.GeneralTerms.Count != 2 || reopened.LiveTranscription || reopened.OpenAiKey != ephemeral)
            throw new Exception("Protected settings did not survive a new instance.");
        settings.SaveOpenAiKey(null);
        settings.SetCaptionDelay("low");
        settings.SaveGeneralSettings(TranscriptionModelCatalog.LocalWhisperPyannoteId, []);
        Console.WriteLine("PASS disposable DPAPI key, opt-in and saved model, spelling and caption settings");
        var app = new App { ResourcesOnly = true, ShutdownMode = ShutdownMode.OnExplicitShutdown };
        app.InitializeComponent();
        var w = new MainWindow(new MeetingLibraryService(library),
            new SettingsStore(Path.Combine(root, "settings.json")), new MeetingLibraryService(old, true));
        ShowOffScreen(w, 1220, 820);
        object? Call(string method, params object?[] values) => typeof(MainWindow).GetMethod(method, Instance)!.Invoke(w, values);
        FieldInfo Field(string name) => typeof(MainWindow).GetField(name, Instance)!;
        void SetPhase(string name) => Field("_phase").SetValue(w, Enum.Parse(Field("_phase").FieldType, name));

        async Task Shot(string name, Window? target = null, double scale = 1)
        {
            var window = target ?? w;
            await Task.Delay(80);
            await window.Dispatcher.InvokeAsync(() => window.UpdateLayout(), DispatcherPriority.ApplicationIdle);
            var view = (FrameworkElement)window.Content;
            var bounds = new Rect(0, 0, view.ActualWidth, view.ActualHeight);
            var visual = new DrawingVisual();
            using (var ctx = visual.RenderOpen())
            {
                ctx.DrawRectangle(window.Background, null, bounds);
                ctx.DrawRectangle(new VisualBrush(view) { Stretch = Stretch.None, AlignmentX = AlignmentX.Left,
                    AlignmentY = AlignmentY.Top, ViewboxUnits = BrushMappingMode.Absolute, Viewbox = bounds }, null, bounds);
            }
            var bitmap = new RenderTargetBitmap((int)Math.Ceiling(bounds.Width * scale), (int)Math.Ceiling(bounds.Height * scale),
                96 * scale, 96 * scale, PixelFormats.Pbgra32);
            bitmap.Render(visual);
            var encoder = new PngBitmapEncoder();
            encoder.Frames.Add(BitmapFrame.Create(bitmap));
            using var file = File.Create(Path.Combine(output, name + ".png"));
            encoder.Save(file);
            Console.WriteLine($"PASS {name} {bitmap.PixelWidth}x{bitmap.PixelHeight}");
        }

        for (var i = 0; i < 200 && (!(bool)Field("_ready").GetValue(w)! || (bool)Field("_refreshingDevices").GetValue(w)!); i++)
            await Task.Delay(20);
        if (!(bool)Field("_ready").GetValue(w)!) throw new InvalidOperationException("Startup failed.");
        // Never render machine-specific endpoint or profile details in screenshots.
        w.MicrophoneCombo.ItemsSource = new[] { new AudioDeviceInfo("test-mic", "Microphone array (default)", true, null) };
        if (w.OutputCombo.SelectedValue is not AudioDeviceService.FollowWindows)
            throw new Exception("Startup pinned the output to a physical device.");
        w.OutputCombo.ItemsSource = AudioDeviceService.OutputChoices([new("test-output", "Speakers (default)", true, null)]);
        w.MicrophoneCombo.SelectedIndex = 0;
        w.OutputCombo.SelectedIndex = 1;
        SetPhase("Testing");
        Call("FinishCapture");
        if (w.OutputCombo.SelectedValue as string != "test-output") throw new Exception("Audio test reset the manual output.");
        SetPhase("Saving");
        Call("FinishCapture");
        if (w.OutputCombo.SelectedValue is not AudioDeviceService.FollowWindows)
            throw new Exception("Manual output carried into the next meeting.");
        Console.WriteLine("PASS automatic Windows output at startup and after a manual meeting");
        w.DeviceStatus.Text = "";
        Field("_hasKey").SetValue(w, false);
        Call("UpdateKeyState");
        Call("UpdateLivePane");
        Call("UpdateUiState");
        if (!w.RecordButton.IsEnabled || w.LiveToggle.IsChecked == true) throw new Exception("Unsafe initial recording state.");
        await Shot("Record");
        w.Width = 860; w.Height = 570;
        await Shot("Compact");
        w.MinWidth = 720; w.MinHeight = 440;
        w.Width = 760; w.Height = 460;
        await Shot("Scaled", scale: 1.5);
        var corner = w.LiveExplanation.TranslatePoint(
            new Point(w.LiveExplanation.ActualWidth, w.LiveExplanation.ActualHeight), w);
        if (corner.Y > w.ActualHeight || corner.X > w.ActualWidth || w.AppWorkspace.ActualHeight < 568)
            throw new Exception("Scaled desktop cropped the live consent panel.");
        w.Width = 1220; w.Height = 820;
        w.MainTabs.SelectedIndex = 1;
        await WaitForPreview();
        if (w.LibraryTurns.Visibility != Visibility.Visible || w.LibraryTurns.Items.Count != 4)
            throw new Exception("Speaker transcript view missing.");
        if (w.LibraryModelCombo.SelectedItem != (object)TranscriptionModelCatalog.LiveSpeakers ||
            !Equals(w.LibraryTranscribeButton.Content, "Diarize only") || !w.LibraryTranscribeButton.IsEnabled)
            throw new Exception("A live meeting did not default to local diarization.");
        await Shot("Library");
        w.LibraryModelCombo.SelectedItem = TranscriptionModelCatalog.Resolve(TranscriptionModelCatalog.GptTranscribeId);
        if (!Equals(w.LibraryTranscribeButton.Content, "Transcribe") ||
            w.GeneralModelCombo.SelectedItem != (object)TranscriptionModelCatalog.Default)
            throw new Exception("A one-off transcription changed the normal saved model.");
        async Task SelectMeeting(string path)
        {
            w.LibraryList.SelectedItem = w.LibraryList.Items.Cast<MeetingLibraryItem>()
                .Single(item => item.DirectoryPath == path);
            await WaitForPreview();
        }
        await SelectMeeting(interrupted);
        if (!Equals(w.LibraryTranscribeButton.Content, "Transcribe") ||
            w.LibraryModelCombo.Items.Contains(TranscriptionModelCatalog.LiveSpeakers) ||
            w.LibraryModelCombo.SelectedItem != (object)TranscriptionModelCatalog.Default)
            throw new Exception("A meeting without a draft inherited the wrong action.");
        if (!w.LibraryDetailsText.Text.Contains("Recording interrupted", StringComparison.Ordinal))
            throw new Exception("Missing warning for an interrupted meeting.");
        await Shot("Interrupted");
        await SelectMeeting(meeting);
        if (!Equals(w.LibraryTranscribeButton.Content, "Diarize only"))
            throw new Exception("Returning to a live meeting retained a paid action.");
        if (w.LibraryDetailsText.Text.Contains("Recording interrupted", StringComparison.Ordinal))
            throw new Exception("An interruption warning carried over to a different recording.");
        await w.Dispatcher.InvokeAsync(w.UpdateLayout, DispatcherPriority.ApplicationIdle);
        if (checkPlayback)
        {
            // The test WAV above contains only zeros. Never touch system volume.
            static Button? Timestamp(DependencyObject? element)
            {
                if (element is null) return null;
                if (element is Button button) return button;
                for (var index = 0; index < VisualTreeHelper.GetChildrenCount(element); index++)
                    if (Timestamp(VisualTreeHelper.GetChild(element, index)) is { } found) return found;
                return null;
            }
            var stamp = Timestamp(w.LibraryTurns.ItemContainerGenerator.ContainerFromIndex(2));
            if (stamp?.IsEnabled != true) throw new Exception("Test playback button unavailable.");
            stamp.RaiseEvent(new RoutedEventArgs(Button.ClickEvent));
            await Task.Delay(350);
            if (w.LibraryPlayer.Content is not PlaybackBar bar || bar.Position.Value is < 18 or > 20)
                throw new Exception("Turn did not start silent playback at the expected time.");
            bar.Toggle.RaiseEvent(new RoutedEventArgs(Button.ClickEvent));
            bar.Position.Value = 20;
            await Shot("Playback");
            if (w.LibraryTurns.SelectedIndex != 2) throw new Exception("Playing turn not highlighted.");
            if (bar.CurrentTime.Text != "0:20") throw new Exception("Seeking in a paused recording failed.");
            bar.Toggle.RaiseEvent(new RoutedEventArgs(Button.ClickEvent));
            await Task.Delay(400);
            if (bar.Position.Value <= 20) throw new Exception("Resume failed.");
            w.LibraryList.SelectedIndex = 1;
            if (bar.FilePath is not null || w.LibraryPlayer.Content is not null)
                throw new Exception("Switching meetings left playback active.");
            using (File.Open(Path.Combine(meeting, "recording.wav"), FileMode.Open, FileAccess.Read, FileShare.None)) { }
            w.LibraryList.SelectedIndex = 0;
            await WaitForPreview();
            await Task.Delay(70);
            Console.WriteLine("PASS silent Windows playback, speaker time links, pause, seek, resume and file release");
        }
        w.LibraryTranscriptVersionCombo.SelectedIndex = 1;
        await WaitForPreview();
        CheckDropdownToolTip(w.LibraryTranscriptVersionCombo);
        if (w.LibraryTurns.Items.Count != 1 || TranscriptSearch.TimeForTurn(w.LibraryTurns.Items[0]) != TimeSpan.Zero ||
            w.LibraryFind.Document.Contains("Speaker")) throw new Exception("Live draft times or speaker labels changed.");
        w.LibraryTranscriptVersionCombo.SelectedIndex = 0;
        await WaitForPreview();
        CheckDropdownToolTip(w.LibraryTranscriptVersionCombo);
        await Task.Delay(70);
        // Exercise the same PNG and attachment stores with a synthetic WPF
        // region. This test never reads the desktop or opens a user file.
        var bounds = new Rect(0, 0, w.LibraryTurns.ActualWidth, Math.Min(w.LibraryTurns.ActualHeight, 270));
        var visual = new DrawingVisual();
        using (var ctx = visual.RenderOpen())
        {
            ctx.DrawRectangle(Brushes.White, null, bounds);
            ctx.DrawRectangle(new VisualBrush(w.LibraryTurns)
                { ViewboxUnits = BrushMappingMode.Absolute, Viewbox = bounds }, null, bounds);
        }
        var preview = new RenderTargetBitmap((int)bounds.Width, (int)bounds.Height, 96, 96, PixelFormats.Pbgra32);
        preview.Render(visual);
        var fixture = Path.Combine(root, "Studio schedule.txt");
        File.WriteAllText(fixture, "Reserve the courtyard on Friday.");
        var file = await SessionCaptureStore.SaveAttachmentAsync(meeting, fixture, TimeSpan.FromSeconds(15));
        var shot = SessionCaptureStore.SaveScreenshot(meeting, preview, TimeSpan.FromSeconds(20));
        var deletion = new DeleteRecordingDialog((MeetingLibraryItem)w.LibraryList.SelectedItem,
            new MeetingDeletionService(library, []));
        if (deletion.Plan?.Targets.Count != 1 || !deletion.PathsText.Text.EndsWith("recording.wav"))
            throw new Exception("Incorrect default deletion scope.");
        // Display a portable example path, never the tester's profile name.
        deletion.PathsText.Text = deletion.PathsText.Text.Replace(library, @"%LOCALAPPDATA%\ADsum5\Recordings");
        ShowOffScreen(deletion, 680, 710);
        await Shot("Delete", deletion);
        deletion.Close();
        w.LibraryFind.SwitchView.RaiseEvent(new RoutedEventArgs(Button.ClickEvent));
        if (w.LibraryTranscriptBox.Visibility != Visibility.Visible || !w.LibraryTranscriptBox.Text.Contains("Speaker B:"))
            throw new Exception("Selectable transcript view failed.");
        w.LibraryFind.SwitchView.RaiseEvent(new RoutedEventArgs(Button.ClickEvent));
        w.SessionNameBox.Text = "Next meeting";
        w.LibraryTabs.SelectedIndex = 2;
        var notebook = (CapturePanel)w.LibraryCaptureHost.Content;
        notebook.CaptureList.SelectedItem = notebook.CaptureList.Items.Cast<SessionCapture>().Single(e => e.Id == shot.Id);
        if (notebook.ScreenshotPreview.Source is null || notebook.OpenImageButton.Visibility != Visibility.Visible)
            throw new Exception("Screenshot preview missing.");
        await Shot("Notes");
        notebook.FindTranscriptButton.RaiseEvent(new RoutedEventArgs(Button.ClickEvent));
        if (w.LibraryTabs.SelectedIndex != 0 || w.LibraryTurns.SelectedIndex != 2)
            throw new Exception("Screenshot did not select the correct turn.");
        w.LibraryTabs.SelectedIndex = 2;
        notebook.CaptureList.SelectedItem = notebook.CaptureList.Items.Cast<SessionCapture>().Single(e => e.Id == file.Id);
        if (notebook.OpenImageButton.Visibility != Visibility.Visible || !notebook.CapturePreview.Text.Contains("Studio schedule.txt"))
            throw new Exception("Attachment could not be reviewed.");
        Console.WriteLine("PASS saved screenshot, preview, attachment and transcript jump");
        w.LibraryContinueNotesButton.RaiseEvent(new RoutedEventArgs(Button.ClickEvent));
        if (w.SessionNameBox.Text != "Next meeting" || w.ReviewTurns.Items.Count != 4)
            throw new Exception("The next title or the previous transcript was lost.");
        w.SessionNameBox.Clear();
        var editor = (CapturePanel)w.ReviewCaptureHost.Content;
        editor.CaptureList.SelectedIndex = 2;
        await Shot("Edit-notes");
        w.ReviewTabs.SelectedIndex = 0;
        await Shot("Review");
        w.MainTabs.SelectedIndex = 1;
        w.LibrarySource.SelectedIndex = 1;
        await WaitForPreview();
        await SelectMeeting(archived);
        CheckDropdownToolTip(w.LibrarySource);
        if (w.LibraryDeleteButton.IsEnabled || w.LibraryTranscribeButton.IsEnabled || w.LibraryCreateNotesButton.IsEnabled ||
            w.LibraryContinueNotesButton.IsEnabled || w.ReadOnlyBanner.Visibility != Visibility.Visible)
            throw new Exception("Earlier meeting is writable.");
        await Shot("Read-only");
        w.LibraryTranscriptVersionCombo.SelectedIndex = 1;
        await WaitForPreview();
        CheckDropdownToolTip(w.LibraryTranscriptVersionCombo);
        if (!w.LibraryFind.Document.Contains("Original studio transcript.") ||
            File.GetLastWriteTimeUtc(earlierVersion) != earlierWrite)
            throw new Exception("Could not read the older transcript version without modifying it.");
        Console.WriteLine("PASS earlier transcript version opened read-only");
        await SelectMeeting(previous);
        w.LibraryFind.Query.Text = "needle";
        await Task.Delay(60);
        if (!w.LibraryTranscriptBox.SelectedText.Equals("Needle", StringComparison.Ordinal)) throw new Exception("Long transcript search failed.");
        if (File.GetLastWriteTimeUtc(note) != original || Directory.GetFiles(previous).Length != 1)
            throw new Exception("Read-only profile changed.");
        Console.WriteLine("PASS read-only library and search beyond 128 KiB");
        w.LibrarySource.SelectedIndex = 0;
        await WaitForPreview();
        CheckDropdownToolTip(w.LibrarySource);
        w.LibraryFind.Query.Text = "studio";
        if (w.LibraryTurns.Visibility != Visibility.Collapsed || w.LibraryTranscriptBox.SelectedText != "studio")
            throw new Exception("Search needs to switch to selectable text.");
        await Shot("Search");
        w.LibraryFind.Query.Clear();
        if (w.LibraryTurns.Visibility != Visibility.Visible) throw new Exception("Turns did not return after search.");
        Console.WriteLine("PASS speaker turns, text view, search, and title preservation");
        w.Width = 860; w.Height = 570;
        await Shot("Library-compact", scale: 1.5);
        w.Width = 1220; w.Height = 820;
        w.MainTabs.SelectedIndex = 2;
        await Shot("General");
        CheckDropdownToolTip(w.LiveModelChoice);
        w.GeneralModelCombo.SelectedItem = TranscriptionModelCatalog.Resolve(TranscriptionModelCatalog.HybridId);
        w.Width = 860; w.Height = 570;
        await Shot("General-compact", scale: 1.25);
        w.GeneralModelCombo.SelectedItem = TranscriptionModelCatalog.Default;
        w.Width = 1220; w.Height = 820;

        w.MainTabs.SelectedIndex = 0;
        w.LiveToggle.IsChecked = true;
        SetPhase("Recording");
        Call("BeginSessionDisplay");
        Call("EditMeeting", meeting, true);
        Call("UpdateUiState");
        w.ElapsedText.Text = "00:00:35";
        w.MicLevelBar.Value = 0.72;
        w.SystemLevelBar.Value = 0.47;
        w.LiveState.Text = "Live";
        w.PrivacyText.Text = "Sending audio to OpenAI · API charges apply · Saved locally";
        w.LiveEmpty.Visibility = Visibility.Collapsed;
        w.LiveList.Visibility = w.CopyLiveButton.Visibility = Visibility.Visible;
        var lines = (ObservableCollection<LiveLine>)Field("_liveLines").GetValue(w)!;
        foreach (var text in transcript.Split('\n', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries))
        {
            var start = TimeSpan.ParseExact(text[..text.IndexOf(' ')], @"m\:ss", System.Globalization.CultureInfo.InvariantCulture);
            lines.Add(new LiveLine(start, text[(text.IndexOf(": ", StringComparison.Ordinal) + 2)..], lines.Count != 3));
        }
        if (lines.Count != 4 || lines[^1].Offset != TimeSpan.FromSeconds(28) || lines.Any(line => string.IsNullOrWhiteSpace(line.Text)))
            throw new Exception("Live examples no longer match their audio.");
        var random = new Random(7);
        for (var i = 0; i < 160; i++) w.Signal.Push((.07 + .8 * Math.Pow(Math.Sin(i / 10.0), 2)) * (.15 + random.NextDouble() * .85));
        await Shot("Recording");
        editor.BackButton.RaiseEvent(new RoutedEventArgs(Button.ClickEvent));
        if (editor.Detail.Visibility != Visibility.Visible) throw new Exception("Compact notes cannot be reviewed.");
        editor.BackButton.RaiseEvent(new RoutedEventArgs(Button.ClickEvent));
        if (editor.CaptureList.Visibility != Visibility.Visible) throw new Exception("Cannot return to the compact list.");
        var captions = new CaptionsWindow(w, () => { });
        if (!captions.Topmost || captions.ResizeMode != ResizeMode.CanResize) throw new Exception("Caption window style changed.");
        captions.Topmost = false;
        ShowOffScreen(captions, 620, 280);
        captions.Update(new LiveStatus(LivePhase.Listening, "Listening"), lines);
        await Shot("Captions", captions);
        w.Width = 860; w.Height = 570;
        await Shot("Recording-compact", scale: 1.25);
        var timer = (DispatcherTimer)Field("_timer").GetValue(w)!;
        w.WindowState = WindowState.Minimized;
        Call("SetDisplayCadence");
        if (timer.IsEnabled) throw new Exception("Hidden recorder still draws meters.");
        Field("_captions").SetValue(w, captions);
        Call("SetDisplayCadence");
        if (!timer.IsEnabled || timer.Interval.TotalMilliseconds > 120)
            throw new Exception("Minimizing the recorder stopped floating captions.");
        Field("_captions").SetValue(w, null);
        captions.Close();
        w.WindowState = WindowState.Normal;
        Call("SetDisplayCadence");
        if (!timer.IsEnabled) throw new Exception("Recorder did not restart meters when restored.");
        SetPhase("Idle");
        Call("SetDisplayCadence");
        if (timer.IsEnabled) throw new Exception("Idle recorder should not draw frames.");
        Console.WriteLine("PASS minimized recorder sleeps, floating captions update and restored meters resume");

        var item = new MeetingLibraryService(library).GetMeetings().Single(m => m.DirectoryPath == meeting);
        var source = (RecordingResult)typeof(MainWindow).GetMethod("SourceFor",
            BindingFlags.Static | BindingFlags.NonPublic)!.Invoke(null, [item, item.TranscriptPath])!;
        var liveSource = source with { TranscriptPath = source.LiveDraftPath };
        Call("ShowRecording", liveSource, new LiveDraft(lines.ToList(), false),
            "Live draft saved. Choose Diarize only to label speakers.", false);
        Call("UpdateUiState");
        if (!Equals(w.TranscribeButton.Content, "Diarize only") || !w.TranscribeButton.IsEnabled ||
            w.RecordModelCombo.SelectedItem != (object)TranscriptionModelCatalog.LiveSpeakers)
            throw new Exception("The saved live review did not default to Diarize only.");
        await Shot("Diarize-compact", scale: 1.5);
        w.Width = 1220; w.Height = 820;
        await Shot("Diarize");
        Console.WriteLine("PASS live review and library default to Diarize only. No draft restores the saved transcription model.");

        if (Environment.GetEnvironmentVariable("ADSUM_TEST_SPEAKERS") == "1")
        {
            // Use the ordinary processing command, a disposable recording and
            // the shipped worker in mock mode. Never load a model or use a key.
            var mock = Environment.GetEnvironmentVariable("ADSUM_LOCAL_SPEECH_MOCK_INFERENCE");
            try
            {
                Environment.SetEnvironmentVariable("ADSUM_LOCAL_SPEECH_MOCK_INFERENCE", "1");
                var originalDraft = File.ReadAllText(liveSource.LiveDraftPath!);
                await (Task)Call("ProcessRecordingAsync", liveSource, w.RecordModelCombo)!;
                var updated = (RecordingResult)Field("_lastResult").GetValue(w)!;
                if (updated.TranscriptPath == liveSource.TranscriptPath ||
                    !w.ReviewSearch.Document.Contains("Speaker A: Shall we start with the spring collection?") ||
                    !File.Exists(updated.TranscriptPath) || File.ReadAllText(liveSource.LiveDraftPath!) != originalDraft ||
                    !Equals(w.TranscribeButton.Content, "Diarize only"))
                    throw new Exception("Diarize only did not save a separate speaker version.");
                w.MainTabs.SelectedIndex = 1;
                await WaitForPreview();
                if (w.LibraryTranscriptVersionCombo.SelectedItem is not TranscriptVersion
                    { ModelId: TranscriptionModelCatalog.LiveSpeakersId } ||
                    !w.LibraryFind.Document.Contains("Speaker A: Shall we start with the spring collection?"))
                    throw new Exception("The library failed to select the newly labeled version.");
                await (Task)Call("ProcessRecordingAsync", updated, w.LibraryModelCombo)!;
                await WaitForPreview();
                if (Directory.GetFiles(meeting, "transcription-live-speakers-*.md").Length != 2 ||
                    File.ReadAllText(liveSource.LiveDraftPath!) != originalDraft)
                    throw new Exception("The library overwrote the earlier transcript.");
                w.MainTabs.SelectedIndex = 0;
                Console.WriteLine("PASS WPF review and library ran the local speaker-only worker, kept the draft and created two versions");
            }
            finally { Environment.SetEnvironmentVariable("ADSUM_LOCAL_SPEECH_MOCK_INFERENCE", mock); }
        }
        // Run Stop on disposable audio through the real MP3 encoder, HTTP
        // request builder and transcript writer. Stub both network transports.
        var devices = new RouteChecks.Endpoints();
        using var recorder = new MeetingRecorder(devices, library);
        Field("_recorder").SetValue(w, recorder);
        var router = Field("_transcription").GetValue(w)!;
        var models = new System.Collections.Concurrent.ConcurrentQueue<string>();
        using var http = new System.Net.Http.HttpClient(new OpenAiTranscriptionChecks.ResponseHandler((model, _) =>
        {
            models.Enqueue(model);
            return OpenAiTranscriptionChecks.Speech(model);
        }));
        typeof(TranscriptionRouter).GetField("_openAi", Instance)!.SetValue(router, new OpenAiTranscriptionService(http));
        const string liveTitle = "Northwind API renewal and invoice import deadlines";
        const string sampleTitle = "Mock transcription trial";
        const string finalTitle = "ADsum and NORTHWIND introduction";
        var rejectDraft = false;
        using var titles = new TitleChecks.TitleHandler(input =>
            input.Contains("Mock transcription") ? sampleTitle :
            input.Contains("invoice") ? (rejectDraft ? "NO_TITLE" : liveTitle) : finalTitle);
        using var titleClient = new System.Net.Http.HttpClient(titles);
        Field("_minutes").SetValue(w, new OpenAiMeetingMinutesService(titleClient));
        var profile = (SettingsStore)Field("_settings").GetValue(w)!;
        profile.SaveOpenAiKey(ephemeral);
        Field("_hasKey").SetValue(w, true);
        w.AfterStopModel.SelectedItem = TranscriptionModelCatalog.Resolve(TranscriptionModelCatalog.GptTranscribeId);
        w.LiveToggle.IsChecked = false;
        async Task TogglePause()
        {
            w.PauseButton.RaiseEvent(new RoutedEventArgs(System.Windows.Controls.Primitives.ButtonBase.ClickEvent));
            for (int i = 0; i < 200 && (bool)Field("_changingPause").GetValue(w)!; i++) await Task.Delay(10);
        }
        for (var pass = 0; pass < 3; pass++)
        {
            if (pass == 1) w.AfterStopModel.SelectedItem = TranscriptionModelCatalog.Resolve(TranscriptionModelCatalog.Gpt4oTranscribeDiarizeId);
            if (pass == 2)
            {
                w.AutoToggle.IsChecked = false;
                Call("AutoToggle_Click", w.AutoToggle, new RoutedEventArgs());
            }
            w.SessionNameBox.Text = $"Synthetic meeting {pass}";
            await (Task)Call("StartAsync", false)!;
            foreach (var device in devices.Opened.TakeLast(2)) device.Packet(2000)();
            if (pass == 0)
            {
                await TogglePause();
                if (!recorder.IsPaused || !Equals(w.PauseButton.Content, "Resume") || !w.StopButton.IsEnabled || models.Count != 0)
                    throw new Exception("Pause finished or transcribed the recording.");
                await Shot("Paused");
                await TogglePause();
                if (recorder.IsPaused || !Equals(w.PauseButton.Content, "Pause")) throw new Exception("Resume failed.");
                foreach (var device in devices.Opened.TakeLast(2)) device.Packet(2000)();
                await TogglePause();
                var live = new OpenAiLiveTranscription(new LiveAudioFeed(), _ => throw new InvalidOperationException());
                for (int i = 0; i < 100 && live.Status.Phase != LivePhase.Unavailable; i++) await Task.Delay(10);
                live.Transcript.StartTurn(TimeSpan.Zero);
                using var msg = System.Text.Json.JsonDocument.Parse(
                    """{"type":"conversation.item.input_audio_transcription.completed","item_id":"a","transcript":"Original draft"}""");
                live.Transcript.Apply(msg.RootElement);
                Field("_live").SetValue(w, live);
            }
            await (Task)Call("StopRecordingAsync")!;
            var saved = (RecordingResult)Field("_lastResult").GetValue(w)!;
            if (!File.Exists(saved.MixedPath) || !File.Exists(Path.Combine(saved.SessionDirectory, AudioCompressionService.CompressedFileName)) ||
                (pass != 2) != File.Exists(saved.TranscriptPath) || models.Count != (pass == 0 ? 2 : 3))
                throw new Exception("Stop did not use the selected automatic action.");
            if (pass == 0 && (!File.Exists(saved.LiveDraftPath) || saved.LiveDraftPath == saved.TranscriptPath ||
                !File.ReadAllText(saved.LiveDraftPath).Contains("Original draft") ||
                !w.ReviewSearch.Document.Contains("Speaker A: Welcome to ADsum and NORTHWIND.")))
                throw new Exception("Automatic transcript replaced the draft or lost speakers.");
        }
        var finalSettings = new SettingsStore(Path.Combine(root, "settings.json"));
        if (finalSettings.AutoTranscribe || finalSettings.DesktopModel.Id != TranscriptionModelCatalog.Gpt4oTranscribeDiarizeId ||
            models.Take(2).Distinct().Count() != 2 || !models.Contains(TranscriptionModelCatalog.GptTranscribeId) ||
            models.Count(id => id == TranscriptionModelCatalog.Gpt4oTranscribeDiarizeId) != 2) throw new Exception("Wrong model sequence or saved selection.");
        Console.WriteLine("PASS WPF Stop with live draft, two GPT passes, changed model, disabled automation and saved settings");
        if (titles.Inputs.Count != 0 || finalSettings.OpenAiSampleTitles)
            throw new Exception("Typed titles used the API or saving a key enabled sample sharing.");

        async Task<RecordingResult> SaveUntitled(bool withLive)
        {
            w.SessionNameBox.Clear();
            await (Task)Call("StartAsync", false)!;
            foreach (var device in devices.Opened.TakeLast(2)) device.Packet(2000)();
            if (withLive)
            {
                var live = new OpenAiLiveTranscription(new LiveAudioFeed(), _ => throw new InvalidOperationException());
                for (int i = 0; i < 200 && live.Status.Phase != LivePhase.Unavailable; i++) await Task.Delay(10);
                live.Transcript.StartTurn(TimeSpan.Zero);
                using var msg = System.Text.Json.JsonDocument.Parse(
                    """{"type":"conversation.item.input_audio_transcription.completed","item_id":"a","transcript":"Like basically but good already. The Northwind API renewal and invoice import deadlines moved to June."}""");
                live.Transcript.Apply(msg.RootElement);
                Field("_live").SetValue(w, live);
            }
            await (Task)Call("StopRecordingAsync")!;
            var saved = (RecordingResult)Field("_lastResult").GetValue(w)!;
            if (w.ResultText.Text != saved.Name || !File.Exists(saved.MixedPath) ||
                !File.Exists(Path.Combine(saved.SessionDirectory, AudioCompressionService.CompressedFileName)))
                throw new Exception("Title processing lost the review screen or audio.");
            return saved;
        }

        var draftOnly = await SaveUntitled(true);
        if (draftOnly.Name != liveTitle || titles.Inputs.Count != 1 || draftOnly.TranscriptPath != draftOnly.LiveDraftPath ||
            !File.ReadAllText(draftOnly.LiveDraftPath!).StartsWith("# Live transcript — " + liveTitle) || models.Count != 3)
            throw new Exception("Live only did not create an AI title independently of full transcription.");
        w.MainTabs.SelectedIndex = 1;
        await WaitForPreview();
        w.LibrarySearch.Text = "Northwind API";
        await WaitForPreview();
        if (w.LibraryList.Items.Count != 1 || w.LibraryTitleText.Text != liveTitle)
            throw new Exception("The saved AI title is missing from Library search.");
        await Shot("AI-title");
        w.Width = 860; w.Height = 570;
        await Shot("AI-title-compact");
        w.Width = 1220; w.Height = 820;
        w.LibrarySearch.Clear();
        w.MainTabs.SelectedIndex = 0;
        rejectDraft = true;
        w.AutoToggle.IsChecked = true;
        Call("AutoToggle_Click", w.AutoToggle, new RoutedEventArgs());
        var repaired = await SaveUntitled(true);
        if (titles.Inputs.Count != 3 || repaired.Name != finalTitle || !File.Exists(repaired.TranscriptPath) ||
            !File.ReadAllText(repaired.LiveDraftPath!).StartsWith("# Live transcript — " + finalTitle) ||
            !File.ReadAllText(repaired.TranscriptPath!).StartsWith("# Speaker Transcript - " + finalTitle))
            throw new Exception("The full transcript failed to replace an unhelpful draft title.");
        Console.WriteLine("PASS WPF manual names, live-only AI title, Library search and automatic title recovery from the full transcript");

        if (Environment.GetEnvironmentVariable("ADSUM_TEST_SPEAKERS") == "1")
        {
            w.AutoToggle.IsChecked = false;
            Call("AutoToggle_Click", w.AutoToggle, new RoutedEventArgs());
            var mock = Environment.GetEnvironmentVariable("ADSUM_LOCAL_SPEECH_MOCK_INFERENCE");
            try
            {
                Environment.SetEnvironmentVariable("ADSUM_LOCAL_SPEECH_MOCK_INFERENCE", "1");
                var local = await SaveUntitled(false);
                if (titles.Inputs.Count != 3 || local.TranscriptPath is not null || !local.NeedsTitle)
                    throw new Exception("Local recording shared text without consent or created a transcript.");
                w.SampleTitlesToggle.IsChecked = true;
                Call("SampleTitlesToggle_Click", w.SampleTitlesToggle, new RoutedEventArgs());
                var sample = await SaveUntitled(false);
                if (!new SettingsStore(Path.Combine(root, "settings.json")).OpenAiSampleTitles || models.Count != 4 ||
                    titles.Inputs.Count != 4 || !titles.Inputs.Last().EndsWith("Mock transcription") ||
                    sample.Name != sampleTitle || sample.TranscriptPath is not null ||
                    Directory.GetFiles(sample.SessionDirectory, "transcription*.md").Length != 0)
                    throw new Exception("Audio-only title did not use only the opted-in Whisper sample.");
                Console.WriteLine("PASS WPF both toggles off, explicit sample consent, text-only title and no extra transcript");
            }
            finally { Environment.SetEnvironmentVariable("ADSUM_LOCAL_SPEECH_MOCK_INFERENCE", mock); }
        }

        var encode = new TaskCompletionSource<RecordingResult>(TaskCreationOptions.RunContinuationsAsynchronously);
        Func<IProgress<string>, Task<RecordingResult>> wait = _ => encode.Task;
        var saving = (Task)Call("RunMeetingJobAsync", source, "Preparing MP3", wait,
            (Action<RecordingResult>)(_ => { }), "Recording saved", false, false)!;
        var closing = new System.ComponentModel.CancelEventArgs();
        Call("OnClosing", closing);
        if (saving.IsCompleted || !closing.Cancel || Field("_closeAfterSave").GetValue(w) is not true)
            throw new Exception("Closing could interrupt an unfinished background MP3.");
        encode.SetResult(source);
        await saving;
        Console.WriteLine("PASS close waits for completion of automatic MP3 processing");
        w.Close();
        app.Shutdown();

        async Task WaitForPreview()
        {
            for (var i = 0; i < 200; i++)
            {
                await Task.Delay(20);
                if (Field("_libraryScan").GetValue(w) is null && Field("_previewRead").GetValue(w) is null && w.LibraryList.SelectedItem is not null) return;
            }
            throw new Exception("Library never finished loading.");
        }
    }
}
