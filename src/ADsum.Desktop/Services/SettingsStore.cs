using System.IO;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace ADsum.Desktop.Services;

public sealed class SettingsStore
{
    private readonly string _settingsPath;
    private AppSettings _settings;

    public SettingsStore() : this(Path.Combine(AppPaths.Profile, "settings.json")) { }

    internal SettingsStore(string settingsPath)
    {
        _settingsPath = settingsPath;
        _settings = Load();
    }

    public string? OpenAiKey => Unprotect(_settings.OpenAiKey) ?? FindSetting("ADSUM_OPENAI_API_KEY", "OPENAI_API_KEY");

    public string NotesModel => FindSetting("ADSUM_OPENAI_NOTES_MODEL", "ADSUM_OPENAI_MINUTES_MODEL") ?? "gpt-5.5";
    internal string TitleModel => FindSetting("ADSUM_OPENAI_TITLE_MODEL", "ADSUM_OPENAI_NOTES_MODEL",
        "ADSUM_OPENAI_MINUTES_MODEL") ?? "gpt-5.4-mini";

    public TranscriptionModelOption SelectedTranscriptionModel =>
        TranscriptionModelCatalog.Resolve(_settings.TranscriptionModelId);

    // Preserve explicit model choices on upgrade. Keep the CLI's local
    // fallback independent of the desktop's default after Stop.
    internal TranscriptionModelOption DesktopModel => _settings.TranscriptionModelId is null
        ? TranscriptionModelCatalog.Resolve(TranscriptionModelCatalog.GptTranscribeId)
        : SelectedTranscriptionModel;

    internal bool AutoTranscribe => _settings.AutoTranscribe;
    internal void SetAutoTranscribe(bool enabled) => Save(_settings with { AutoTranscribe = enabled });

    public IReadOnlyList<string> GeneralTerms => NormalizeTerms(_settings.GeneralTerms ?? []);

    public bool HasOpenAiKey => !string.IsNullOrWhiteSpace(OpenAiKey);

    public bool HasSavedKey => !string.IsNullOrWhiteSpace(_settings.OpenAiKey);

    // Separate opt-in from the model used for completed files. A saved key
    // or a previous cloud transcription is never consent to stream audio.
    public bool LiveTranscription => _settings.LiveTranscription;

    public string LiveModel => _settings.LiveModel == OpenAiLiveTranscription.WhisperModel
        ? OpenAiLiveTranscription.WhisperModel : OpenAiLiveTranscription.Model;

    public string CaptionDelay => OpenAiLiveTranscription.CaptionDelay(_settings.CaptionDelay);

    public void SetCaptionDelay(string delay) =>
        Save(_settings with { CaptionDelay = OpenAiLiveTranscription.CaptionDelay(delay) });

    public void SetLiveModel(string model) =>
        Save(_settings with { LiveModel = model == OpenAiLiveTranscription.WhisperModel ? model : OpenAiLiveTranscription.Model });

    // A user action copies only the chosen setting. Never inherit consent to stream.
    private static AppSettings ReadPrevious()
    {
        var path = Path.Combine(AppPaths.PreviousProfile, "settings.json");
        if (!File.Exists(path) || AppPaths.HasLink(path))
            throw new InvalidOperationException("No ADsum 4.1 settings were found on this PC.");
        return JsonSerializer.Deserialize<AppSettings>(File.ReadAllText(path))
            ?? throw new InvalidOperationException("The earlier settings could not be read.");
    }

    public static IReadOnlyList<string> PreviousTerms() =>
        ParseGeneralTerms(string.Join(Environment.NewLine, ReadPrevious().GeneralTerms ?? []));

    public void CopyPreviousKey()
    {
        var key = Unprotect(ReadPrevious().OpenAiKey);
        if (string.IsNullOrWhiteSpace(key))
            throw new InvalidOperationException("No saved key was available for this Windows account.");
        Save(_settings with { OpenAiKey = Protect(key), LiveTranscription = false });
    }

    public bool UseLocalTopicNaming => IsTruthy(FindSetting("ADSUM_LOCAL_TOPIC_ONLY"));

    // A saved key alone never authorizes sharing speech from a local recording.
    internal bool OpenAiSampleTitles => _settings.OpenAiSampleTitles && !UseLocalTopicNaming;
    internal void SetOpenAiSampleTitles(bool enabled) => Save(_settings with { OpenAiSampleTitles = enabled });

    public void SaveOpenAiKey(string? key, bool enableLive = false)
    {
        Save(_settings with
        {
            OpenAiKey = string.IsNullOrWhiteSpace(key) ? null : Protect(key),
            LiveTranscription = !string.IsNullOrWhiteSpace(key) && (enableLive || _settings.LiveTranscription),
            OpenAiSampleTitles = !string.IsNullOrWhiteSpace(key) && _settings.OpenAiSampleTitles
        });
    }

    public void SetLiveTranscription(bool enabled) =>
        Save(_settings with { LiveTranscription = enabled });

    public void SaveGeneralSettings(string transcriptionModelId, IEnumerable<string> generalTerms)
    {
        Save(_settings with
        {
            TranscriptionModelId = TranscriptionModelCatalog.Resolve(transcriptionModelId).Id,
            GeneralTerms = NormalizeTerms(generalTerms).ToList()
        });
    }

    public static IReadOnlyList<string> ParseGeneralTerms(string text)
    {
        var terms = NormalizeTerms(text.Split(new[] { "\r\n", "\n", "\r" }, StringSplitOptions.None));
        if (terms.Count > 100)
        {
            throw new InvalidOperationException("Keep the general list to 100 terms or fewer.");
        }

        foreach (var term in terms)
        {
            if (term.Length > 120)
            {
                throw new InvalidOperationException($"A general term is longer than 120 characters: {term[..Math.Min(40, term.Length)]}...");
            }
            if (term.Contains('<') || term.Contains('>'))
            {
                throw new InvalidOperationException("General terms cannot contain < or > because the transcription API rejects them.");
            }
        }

        return terms;
    }

    private AppSettings Load()
    {
        if (!File.Exists(_settingsPath))
        {
            return new AppSettings();
        }

        try
        {
            return JsonSerializer.Deserialize<AppSettings>(File.ReadAllText(_settingsPath)) ?? new AppSettings();
        }
        catch
        {
            return new AppSettings();
        }
    }

    private void Save(AppSettings settings)
    {
        AppPaths.RequireWritable(_settingsPath);
        Directory.CreateDirectory(Path.GetDirectoryName(_settingsPath)!);
        MeetingTextFile.Replace(_settingsPath, JsonSerializer.Serialize(settings, new JsonSerializerOptions { WriteIndented = true }));
        _settings = settings;
    }

    private static string Protect(string value)
    {
        var bytes = ProtectedData.Protect(Encoding.UTF8.GetBytes(value), null, DataProtectionScope.CurrentUser);
        return Convert.ToBase64String(bytes);
    }

    private static string? Unprotect(string? value)
    {
        if (string.IsNullOrWhiteSpace(value))
        {
            return null;
        }

        try
        {
            var bytes = ProtectedData.Unprotect(Convert.FromBase64String(value), null, DataProtectionScope.CurrentUser);
            return Encoding.UTF8.GetString(bytes);
        }
        catch
        {
            return null;
        }
    }

    private static string? FindSetting(params string[] names)
    {
        foreach (var name in names)
        {
            var value = NonEmpty(Environment.GetEnvironmentVariable(name));
            if (value is not null)
            {
                return value;
            }
        }

        foreach (var path in DotEnvCandidates().Distinct(StringComparer.OrdinalIgnoreCase))
        {
            try
            {
                foreach (var name in names)
                {
                    var value = ReadDotEnvValue(path, name);
                    if (value is not null)
                    {
                        return value;
                    }
                }
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                // An unreadable optional .env file cannot block local recording.
            }
        }
        return null;
    }

    private static IEnumerable<string> DotEnvCandidates()
    {
        yield return Path.Combine(Directory.GetCurrentDirectory(), ".env");
        yield return Path.Combine(AppContext.BaseDirectory, ".env");
    }

    private static string? ReadDotEnvValue(string path, string name)
    {
        if (!File.Exists(path))
        {
            return null;
        }

        foreach (var line in File.ReadLines(path))
        {
            var trimmed = line.Trim();
            if (trimmed.Length == 0 || trimmed.StartsWith("#", StringComparison.Ordinal))
            {
                continue;
            }

            var separator = trimmed.IndexOf('=');
            if (separator <= 0)
            {
                continue;
            }

            var key = trimmed[..separator].Trim();
            if (!key.Equals(name, StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }

            var value = trimmed[(separator + 1)..].Trim().Trim('"', '\'');
            return NonEmpty(value);
        }
        return null;
    }

    private static string? NonEmpty(string? value) => string.IsNullOrWhiteSpace(value) ? null : value.Trim();

    private static IReadOnlyList<string> NormalizeTerms(IEnumerable<string> values) => values
        .Where(value => !string.IsNullOrWhiteSpace(value))
        .Select(value => value.Trim())
        .Distinct(StringComparer.OrdinalIgnoreCase)
        .ToList();

    private static bool IsTruthy(string? value) => value is not null &&
        (value.Equals("1", StringComparison.OrdinalIgnoreCase) ||
         value.Equals("true", StringComparison.OrdinalIgnoreCase) ||
         value.Equals("yes", StringComparison.OrdinalIgnoreCase) ||
         value.Equals("on", StringComparison.OrdinalIgnoreCase));

    private sealed record AppSettings
    {
        public string? OpenAiKey { get; set; }

        public bool LiveTranscription { get; set; }
        public string? LiveModel { get; set; }

        public string? CaptionDelay { get; set; }

        public bool AutoTranscribe { get; set; } = true;
        public bool OpenAiSampleTitles { get; set; }
        public string? TranscriptionModelId { get; set; }

        public List<string>? GeneralTerms { get; set; }
    }
}
