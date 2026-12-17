using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Threading;
using ADsum.Desktop.Services;

namespace ADsum.Desktop;

public partial class MainWindow
{
    private bool _hasKey;
    private bool _setupForLive;
    private bool _syncingModelSelection;
    private bool _localTitlesOnly;

    private void ShowKeySetup(bool forLive)
    {
        _setupForLive = forLive;
        SaveKeyButton.Content = forLive ? "Save and enable live" : "Save key";
        MainTabs.SelectedIndex = 2;
        Dispatcher.InvokeAsync(() => ApiKeyBox.Focus(), DispatcherPriority.Input);
    }

    private void UpdateKeyState()
    {
        _localTitlesOnly = _settings.UseLocalTopicNaming;
        SampleTitlesToggle.IsEnabled = _phase == RecorderPhase.Idle && _ready && _hasKey && !_localTitlesOnly;
        SampleTitlesToggle.IsChecked = _settings.OpenAiSampleTitles;
        if (_localTitlesOnly)
            SampleTitlesHint.Text = "OpenAI titles are disabled by ADSUM_LOCAL_TOPIC_ONLY.";
        UpdateAfterStopHint();
        PreviousKeyButton.Visibility = _settings.HasSavedKey ? Visibility.Collapsed : Visibility.Visible;
        RemoveKeyButton.Visibility = _settings.HasSavedKey ? Visibility.Visible : Visibility.Collapsed;
        KeyStateText.Text = !_hasKey ? "No key configured" : _settings.HasSavedKey
            ? "Key saved for this account" : "Using a key from the environment";
    }

    private void SaveKeyButton_Click(object sender, RoutedEventArgs e)
    {
        var key = ApiKeyBox.Password.Trim();
        if (string.IsNullOrWhiteSpace(key))
        {
            KeyStateText.Text = "Enter an OpenAI API key to save it.";
            ApiKeyBox.Focus();
            return;
        }
        try
        {
            _settings.SaveOpenAiKey(key, enableLive: _setupForLive);
            ApiKeyBox.Clear();
            _hasKey = _settings.HasOpenAiKey;
            UpdateKeyState();
            LiveToggle.IsChecked = _hasKey && _settings.LiveTranscription;
            if (_setupForLive)
            {
                MainTabs.SelectedIndex = 0;
            }
            UpdateLivePane();
        }
        catch (Exception)
        {
            KeyStateText.Text = "Could not encrypt or save the key. Check your Windows account and storage.";
        }
    }

    private void RemoveKeyButton_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            _settings.SaveOpenAiKey(null);
            ApiKeyBox.Clear();
            _hasKey = _settings.HasOpenAiKey;
            LiveToggle.IsChecked = false;
            UpdateKeyState();
            UpdateLivePane();
        }
        catch (Exception)
        {
            KeyStateText.Text = "Could not remove the saved key.";
        }
    }

    private void InitializeGeneralSettings()
    {
        AutoToggle.IsChecked = _settings.AutoTranscribe;
        AfterStopModel.ItemsSource = GeneralModelCombo.ItemsSource = TranscriptionModelCatalog.All;
        RecordModelCombo.ItemsSource = LibraryModelCombo.ItemsSource = TranscriptionModelCatalog.All;
        SelectModel(_settings.DesktopModel);
        LiveModelChoice.SelectedIndex = _settings.LiveModel == OpenAiLiveTranscription.WhisperModel ? 1 : 0;
        LiveDelayChoice.SelectedIndex = DelayIndex(_settings.CaptionDelay);
        SpeechRuntimeHint.Text = AppPaths.SpeechAssets == AppPaths.SpeechRuntime
            ? "Local speech uses the ADsum 5 runtime."
            : "Local speech can reuse the installed 4.1 models without copying them.";
        GeneralTermsBox.Text = string.Join(Environment.NewLine, _settings.GeneralTerms);
    }

    private void ConfigureProcessing(ComboBox selector, string? draft)
    {
        if (!_ready || _syncingModelSelection || (selector.Tag as string) == draft) return;
        _syncingModelSelection = true;
        try
        {
            selector.Tag = draft;
            selector.ItemsSource = draft is null ? TranscriptionModelCatalog.All : TranscriptionModelCatalog.WithLiveDraft;
            selector.SelectedItem = draft is null ? _settings.DesktopModel : TranscriptionModelCatalog.LiveSpeakers;
            ShowProcessingChoice(selector);
        }
        finally { _syncingModelSelection = false; }
    }

    private void ShowProcessingChoice(ComboBox selector)
    {
        if (selector.SelectedItem is not TranscriptionModelOption option) return;
        var review = selector == RecordModelCombo;
        var action = review ? TranscribeButton : LibraryTranscribeButton;
        var description = review ? RecordModelDescription : LibraryModelDescription;
        var labelOnly = option == TranscriptionModelCatalog.LiveSpeakers;
        action.Content = labelOnly ? "Diarize only" : "Transcribe";
        action.ToolTip = labelOnly
            ? "Use the saved live words and label speakers locally. No new transcription or upload."
            : option.Description;
        description.Text = option.Description;
    }

    private void SelectModel(TranscriptionModelOption model)
    {
        _syncingModelSelection = true;
        try
        {
            AfterStopModel.SelectedItem = GeneralModelCombo.SelectedItem = model;
            UpdateAfterStopHint();
            foreach (var selector in new[] { RecordModelCombo, LibraryModelCombo })
            {
                if (selector.Tag is null) selector.SelectedItem = model;
                ShowProcessingChoice(selector);
            }
            GeneralModelDescription.Text = $"{model.CapabilitySummary}. {model.Description}";
        }
        finally
        {
            _syncingModelSelection = false;
        }
    }

    private void SampleTitlesToggle_Click(object sender, RoutedEventArgs e)
    {
        try { _settings.SetOpenAiSampleTitles(SampleTitlesToggle.IsChecked == true); }
        catch (Exception ex) { ShowError(ex.Message, "Could not save automatic title setting"); }
        UpdateKeyState();
    }

    private void AutoToggle_Click(object sender, RoutedEventArgs e)
    {
        try { _settings.SetAutoTranscribe(AutoToggle.IsChecked == true); }
        catch (Exception ex)
        {
            AutoToggle.IsChecked = _settings.AutoTranscribe;
            ShowError(ex.Message, "Could not save automatic transcription");
        }
        UpdateAfterStopHint();
    }

    private void UpdateAfterStopHint()
    {
        var model = _settings.DesktopModel;
        var onlineTitle = _hasKey && !_localTitlesOnly && (_settings.LiveTranscription || _settings.OpenAiSampleTitles);
        AfterStopHint.Text = !_settings.AutoTranscribe ? (onlineTitle ? "OpenAI title · No full transcript" : "Save audio and a local title.") :
            !model.RequiresOpenAiKey ? (onlineTitle ? "Local transcript · OpenAI title" : "Runs on this PC.") :
            !_hasKey ? "Add an OpenAI key in General." :
            model.Id == TranscriptionModelCatalog.GptTranscribeId ? "Uploads to OpenAI · Two paid passes" :
            "Uploads to OpenAI · API charges apply";
        AfterStopHint.ToolTip = onlineTitle
            ? "An automatic title can send speech text to OpenAI. API charges apply. Enter a meeting title to skip this step."
            : AfterStopHint.Text;
        AfterStopModel.ToolTip = model.Description;
    }

    private void TranscriptionModelCombo_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (!_ready || _syncingModelSelection || sender is not ComboBox { SelectedItem: TranscriptionModelOption selected }) return;
        // Reviewing an old meeting must never change where future audio goes.
        if (sender is ComboBox selector && (selector == RecordModelCombo || selector == LibraryModelCombo))
        {
            ShowProcessingChoice(selector);
            UpdateUiState();
            return;
        }
        try
        {
            _settings.SaveGeneralSettings(selected.Id, _settings.GeneralTerms);
            SelectModel(selected);
            GeneralSettingsStateText.Text = "Default model saved";
        }
        catch (Exception ex)
        {
            SelectModel(_settings.DesktopModel);
            ShowError(ex.Message, "Could not change the default model");
        }
    }

    private void SaveGeneralButton_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            var terms = SettingsStore.ParseGeneralTerms(GeneralTermsBox.Text);
            _settings.SaveGeneralSettings(_settings.DesktopModel.Id, terms);
            GeneralTermsBox.Text = string.Join(Environment.NewLine, terms);
            GeneralSettingsStateText.Text = $"Saved {terms.Count} spelling term{(terms.Count == 1 ? "" : "s")}";
        }
        catch (Exception ex)
        {
            ShowError(ex.Message, "Unable to save settings");
        }
    }

    private void LiveModelChoice_Changed(object sender, SelectionChangedEventArgs e)
    {
        if (!_ready || _phase != RecorderPhase.Idle) return;
        var choice = LiveModelChoice.SelectedIndex == 1 ? OpenAiLiveTranscription.WhisperModel : OpenAiLiveTranscription.Model;
        if (_settings.LiveModel == choice) return;
        try { _settings.SetLiveModel(choice); }
        catch
        {
            LiveModelChoice.SelectedIndex = _settings.LiveModel == OpenAiLiveTranscription.WhisperModel ? 1 : 0;
            ShowError("Your previous choice is still active.", "Could not save live model");
        }
    }

    private static int DelayIndex(string delay) => delay switch { "minimal" => 0, "medium" => 2, _ => 1 };

    private void LiveDelayChoice_Changed(object sender, SelectionChangedEventArgs e)
    {
        if (!_ready || _phase != RecorderPhase.Idle) return;
        var delay = LiveDelayChoice.SelectedIndex switch { 0 => "minimal", 2 => "medium", _ => "low" };
        if (_settings.CaptionDelay == delay) return;
        try { _settings.SetCaptionDelay(delay); }
        catch
        {
            LiveDelayChoice.SelectedIndex = DelayIndex(_settings.CaptionDelay);
            ShowError("Your previous choice is still active.", "Could not save caption speed");
        }
    }

    private void LoadPreviousTerms_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            var merged = SettingsStore.ParseGeneralTerms(GeneralTermsBox.Text + Environment.NewLine +
                string.Join(Environment.NewLine, SettingsStore.PreviousTerms()));
            GeneralTermsBox.Text = string.Join(Environment.NewLine, merged);
            GeneralSettingsStateText.Text = "Review the list, then save settings.";
        }
        catch (Exception ex) { ShowError(ex.Message, "Could not load spelling terms"); }
    }

    private void CopyPreviousKey_Click(object sender, RoutedEventArgs e)
    {
        if (!_ready || _phase != RecorderPhase.Idle || _settings.HasSavedKey) return;
        try
        {
            _settings.CopyPreviousKey();
            ApiKeyBox.Clear();
            _hasKey = _settings.HasOpenAiKey;
            _setupForLive = false;
            SaveKeyButton.Content = "Save key";
            LiveToggle.IsChecked = false;
            UpdateKeyState();
            UpdateLivePane();
        }
        catch { ShowError("No readable saved key was found. You can paste a key here instead.", "Could not copy key"); }
    }

    private void OpenLibraryFolder_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            Directory.CreateDirectory(_library.RootDirectory);
            OpenPath(_library.RootDirectory);
        }
        catch (Exception ex)
        {
            ShowError(ex.Message, "Could not open library");
        }
    }
}
