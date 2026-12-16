namespace ADsum.Desktop.Services;

public sealed record TranscriptionModelOption(
    string Id,
    string DisplayName,
    string Description,
    bool IncludesSpeakerDiarization,
    bool RequiresOpenAiKey,
    bool SupportsGeneralTerms)
{
    public string CapabilitySummary => IncludesSpeakerDiarization
        ? "Transcription and speaker labels"
        : "Transcription only - no speaker labels";

    public override string ToString() => DisplayName;
}

public static class TranscriptionModelCatalog
{
    public const string LocalWhisperPyannoteId = "local-whisper-pyannote";
    public const string Gpt4oTranscribeDiarizeId = "gpt-4o-transcribe-diarize";
    public const string GptTranscribeId = "gpt-transcribe";
    public const string HybridId = "hybrid-local-speakers";
    public const string LegacyId = "legacy";
    public const string LiveDraftId = "live-draft";
    public const string LiveSpeakersId = "live-speakers";

    // A contextual action, never a global transcription model.
    public static TranscriptionModelOption LiveSpeakers { get; } = new(
        LiveSpeakersId, "Use live transcript",
        "Adds speaker labels on this PC. Keeps the live words. No new API charge.",
        IncludesSpeakerDiarization: true, RequiresOpenAiKey: false, SupportsGeneralTerms: false);

    public static IReadOnlyList<TranscriptionModelOption> All { get; } =
    [
        new(
            LocalWhisperPyannoteId,
            "Local Whisper + Pyannote",
            "Audio stays on this computer. Requires the local speech runtime.",
            IncludesSpeakerDiarization: true,
            RequiresOpenAiKey: false,
            SupportsGeneralTerms: true),
        new(
            Gpt4oTranscribeDiarizeId,
            "OpenAI GPT-4o Transcribe Diarize",
            "Uploads audio without spelling hints. OpenAI retires this model on 26 Feb 2027.",
            IncludesSpeakerDiarization: true,
            RequiresOpenAiKey: true,
            SupportsGeneralTerms: false),
        new(
            GptTranscribeId,
            "OpenAI GPT Transcribe + Diarization",
            "Two paid passes. OpenAI retires the speaker pass on 26 Feb 2027.",
            IncludesSpeakerDiarization: true,
            RequiresOpenAiKey: true,
            SupportsGeneralTerms: true),
        new(
            HybridId,
            "GPT Transcribe + local speakers",
            "Local Whisper + Pyannote first. Then uploads audio to OpenAI for wording. API charges apply.",
            IncludesSpeakerDiarization: true,
            RequiresOpenAiKey: true,
            SupportsGeneralTerms: true)
    ];

    public static IReadOnlyList<TranscriptionModelOption> WithLiveDraft { get; } = [LiveSpeakers, .. All];

    public static TranscriptionModelOption Default => All[0];

    public static TranscriptionModelOption Resolve(string? id) =>
        All.FirstOrDefault(model => model.Id.Equals(id, StringComparison.OrdinalIgnoreCase)) ?? Default;

    public static string DisplayNameFor(string? id) => id?.ToLowerInvariant() switch
    {
        LocalWhisperPyannoteId => Resolve(LocalWhisperPyannoteId).DisplayName,
        Gpt4oTranscribeDiarizeId => Resolve(Gpt4oTranscribeDiarizeId).DisplayName,
        GptTranscribeId => Resolve(GptTranscribeId).DisplayName,
        HybridId => Resolve(HybridId).DisplayName,
        LiveDraftId => "OpenAI live draft",
        LiveSpeakersId => "Live transcript · local speakers",
        LegacyId => "Legacy / previous ADsum",
        _ => "Unknown transcription model"
    };
}
