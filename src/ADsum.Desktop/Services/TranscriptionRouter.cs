using System.IO;

namespace ADsum.Desktop.Services;

public sealed class TranscriptionRouter : IDisposable
{
    private readonly AudioCompressionService _compression;
    private readonly MossTranscriptionService _local;
    private readonly OpenAiTranscriptionService _openAi;

    public TranscriptionRouter(
        RecordingMossResourceCoordinator? resourceCoordinator = null,
        bool allowExternalJobFallback = false,
        AudioCompressionService? compression = null)
    {
        _compression = compression ?? new AudioCompressionService();
        _local = new MossTranscriptionService(resourceCoordinator, allowExternalJobFallback);
        _openAi = new OpenAiTranscriptionService();
    }

    // Deliberately separate from TranscribeAsync. No key, cloud client,
    // general terms, title generator or fallback transcription is involved.
    internal async Task<LabeledLiveText> DiarizeLiveAsync(RecordingResult source,
        IProgress<string>? progress, CancellationToken token = default)
    {
        if (source.LiveDraftPath is not { } path || !File.Exists(path))
            throw new FileNotFoundException("The saved live draft is missing. Refresh the library.");
        var audio = File.Exists(source.MixedPath) ? source.MixedPath : source.CompressedPath;
        if (audio is null || !File.Exists(audio))
            throw new FileNotFoundException("Keep the recording or MP3 so ADsum can distinguish voices.");
        if (AppPaths.HasLink(path) || AppPaths.HasLink(audio) ||
            !string.Equals(Path.GetDirectoryName(path), source.SessionDirectory, StringComparison.OrdinalIgnoreCase) ||
            !string.Equals(Path.GetDirectoryName(audio), source.SessionDirectory, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Choose the live draft and audio from the same meeting folder.");
        var original = await File.ReadAllTextAsync(path, token).ConfigureAwait(false);
        var draft = LiveSpeakerAlignment.Read(original);
        var times = await _local.DiarizeOnlyAsync(audio, progress, token).ConfigureAwait(false);
        token.ThrowIfCancellationRequested();
        if (original != await File.ReadAllTextAsync(path, token).ConfigureAwait(false))
            throw new IOException("The draft changed during speaker labeling. Run Diarize only again.");
        return LiveSpeakerAlignment.Label(draft, times);
    }

    public async Task<TranscriptionRunResult> TranscribeAsync(
        string originalAudioPath,
        TranscriptionModelOption model,
        IReadOnlyList<string> generalTerms,
        string? apiKey,
        IProgress<string>? progress = null,
        CancellationToken cancellationToken = default,
        string? diagnosticsPath = null,
        bool standaloneFile = false)
    {
        var compressedPath = await (standaloneFile
            ? _compression.PrepareFileAsync(originalAudioPath, progress, cancellationToken)
            : _compression.EnsureCompressedAsync(originalAudioPath, progress, cancellationToken)).ConfigureAwait(false);

        string text;
        switch (model.Id)
        {
            case TranscriptionModelCatalog.LocalWhisperPyannoteId:
                text = await _local.TranscribeAsync(
                        compressedPath,
                        progress,
                        cancellationToken,
                        diagnosticsPath,
                        generalTerms)
                    .ConfigureAwait(false);
                break;
            case TranscriptionModelCatalog.HybridId:
                if (string.IsNullOrWhiteSpace(apiKey))
                    throw new InvalidOperationException("OpenAI key is not configured.");
                // Complete local processing first. A missing runtime or cancelled
                // local job must not upload the meeting or incur API charges.
                var turns = await _local.TranscribeTurnsAsync(compressedPath, progress,
                    cancellationToken, diagnosticsPath, generalTerms).ConfigureAwait(false);
                text = await _openAi.TranscribeWithLocalSpeakersAsync(compressedPath, apiKey, turns,
                    generalTerms, progress, cancellationToken).ConfigureAwait(false);
                break;
            case TranscriptionModelCatalog.Gpt4oTranscribeDiarizeId:
            case TranscriptionModelCatalog.GptTranscribeId:
                text = await _openAi.TranscribeAsync(
                        compressedPath,
                        apiKey,
                        model.Id,
                        generalTerms,
                        progress,
                        cancellationToken)
                    .ConfigureAwait(false);
                break;
            default:
                throw new InvalidOperationException($"Unsupported transcription model: {model.Id}");
        }

        return new TranscriptionRunResult(text, compressedPath, model);
    }

    // This path has no audio upload and creates no transcript version. The
    // caller decides separately whether it may share these words for a title.
    internal async Task<string> ReadTitleSampleAsync(string path, IProgress<string> progress)
    {
        using var limit = new CancellationTokenSource(TimeSpan.FromSeconds(60));
        try
        {
            progress.Report("Listening to short clips on this PC for a title");
            return await _local.ReadTitleSampleAsync(path, limit.Token).ConfigureAwait(false);
        }
        catch (Exception)
        {
            // Optional speech runtime missing, silent, interrupted or unavailable.
            // Saving audio and any requested full transcription must continue.
            return "";
        }
    }

    public void Dispose() => _local.Dispose();
}

public sealed record TranscriptionRunResult(
    string Text,
    string CompressedAudioPath,
    TranscriptionModelOption Model);
