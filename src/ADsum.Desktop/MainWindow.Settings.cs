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

    private void ShowKeySetup(bool forLive)
    {
        _setupForLive = forLive;
        SaveKeyButton.Content = forLive ? "Save and enable live" : "Save key";
        MainTabs.SelectedIndex = 2;
        Dispatcher.InvokeAsync(() => ApiKeyBox.Focus(), DispatcherPriority.Input);
    }

    private void UpdateKeyState()
    {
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
        RecordModelCombo.ItemsSource = LibraryModelCombo.ItemsSource = GeneralModelCombo.ItemsSource = TranscriptionModelCatalog.All;
        SelectModel(_settings.SelectedTranscriptionModel);
        GeneralTermsBox.Text = string.Join(Environment.NewLine, _settings.GeneralTerms);
    }

    private void SelectModel(TranscriptionModelOption model)
    {
        _syncingModelSelection = true;
        try
        {
            RecordModelCombo.SelectedItem = LibraryModelCombo.SelectedItem = GeneralModelCombo.SelectedItem = model;
            RecordModelDescription.Text = LibraryModelDescription.Text = model.Description;
            GeneralModelDescription.Text = $"{model.CapabilitySummary}. {model.Description}";
        }
        finally
        {
            _syncingModelSelection = false;
        }
    }

    private void TranscriptionModelCombo_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (!_ready || _syncingModelSelection || sender is not ComboBox { SelectedItem: TranscriptionModelOption selected }) return;
        try
        {
            _settings.SaveGeneralSettings(selected.Id, _settings.GeneralTerms);
            SelectModel(selected);
            GeneralSettingsStateText.Text = "Default model saved";
        }
        catch (Exception ex)
        {
            SelectModel(_settings.SelectedTranscriptionModel);
            ShowError(ex.Message, "Could not change the default model");
        }
    }

    private void SaveGeneralButton_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            var terms = SettingsStore.ParseGeneralTerms(GeneralTermsBox.Text);
            _settings.SaveGeneralSettings(_settings.SelectedTranscriptionModel.Id, terms);
            GeneralTermsBox.Text = string.Join(Environment.NewLine, terms);
            GeneralSettingsStateText.Text = $"Saved {terms.Count} spelling term{(terms.Count == 1 ? "" : "s")}";
        }
        catch (Exception ex)
        {
            ShowError(ex.Message, "Unable to save settings");
        }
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
