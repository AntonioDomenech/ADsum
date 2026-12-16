using System.IO;
using System.Net;
using System.Net.Http;
using System.Text;
using ADsum.Desktop.Services;
using NAudio.Wave;

internal static class OpenAiTranscriptionChecks
{
    public static async Task RunAsync(string root)
    {
        var shortAudio = Path.Combine(root, "short-openai.wav");
        var longAudio = Path.Combine(root, "long-openai.wav");
        WriteSilentWave(shortAudio, TimeSpan.FromSeconds(4));
        WriteSilentWave(longAudio, TimeSpan.FromMinutes(40) + TimeSpan.FromSeconds(4));

        DiarizedTextSegment[] turns =
        [
            new(TimeSpan.FromSeconds(1), TimeSpan.FromSeconds(2), "local-1", "First test phrase."),
            new(TimeSpan.FromSeconds(2), TimeSpan.FromSeconds(3), "local-2", "Second test phrase.")
        ];
        using (var handler = new ResponseHandler((model, file) =>
        {
            Check(model == TranscriptionModelCatalog.GptTranscribeId, "hybrid requested cloud speaker identification");
            if (file.Contains("part-0001")) return """{"text":"First test phrase."}""";
            if (file.Contains("part-0002")) return Empty(model);
            if (file.Contains("part-0003")) return """{"text":"Second test phrase."}""";
            return """{"text":"First test phrase. Second test phrase."}""";
        }))
        using (var client = new HttpClient(handler))
        {
            var service = new OpenAiTranscriptionService(client);
            await ExpectFailure(() => service.TranscribeWithLocalSpeakersAsync(shortAudio, "test", [], [], null, default),
                "No audio was uploaded");
            Check(handler.Calls == 0, "missing local speakers still triggered an upload");
            var result = await service.TranscribeWithLocalSpeakersAsync(shortAudio, "test", turns, [], null, default);
            Check(handler.Calls == 1 && result.Contains("0:01 - 0:02  Speaker A: First test phrase.") &&
                result.Contains("0:02 - 0:03  Speaker B: Second test phrase."), "hybrid changed speaker evidence");
            var repeated = turns[1] with { Start = TimeSpan.FromMinutes(40), End = TimeSpan.FromMinutes(40.05), Speaker = turns[0].Speaker };
            var longResult = await service.TranscribeWithLocalSpeakersAsync(longAudio, "test", [turns[0], repeated], [], null, default);
            Check(handler.Calls == 4 && longResult.Contains("40:00 - 40:03  Speaker A: Second test phrase.") &&
                !longResult.Contains("reset"), "hybrid changed the speaker across files");
            Console.WriteLine("PASS hybrid local speakers, one GPT pass, no upload without labels, continuous long-file speaker IDs");
        }

        using (var handler = new ResponseHandler((_, _) => """{"text":"Completely different and unrelated words."}"""))
        using (var client = new HttpClient(handler))
        {
            var service = new OpenAiTranscriptionService(client);
            var result = await service.TranscribeWithLocalSpeakersAsync(shortAudio, "test", turns, [], null, default);
            Check(result.Contains("without speaker labels") && result.Contains("Completely different") &&
                result.Contains("Speaker A: First test phrase.") && !result.Contains("Speaker A: Completely"),
                "unrelated words were attributed to a speaker");
            Console.WriteLine("PASS disagreeing transcripts are preserved separately without guessed words");
        }

        using (var handler = new ResponseHandler((_, _) =>
            """{"text":"Missing label.","segments":[{"start":0,"end":2,"text":"Missing label."}]}"""))
        using (var client = new HttpClient(handler))
        {
            await ExpectFailure(() => Transcribe(client, shortAudio, TranscriptionModelCatalog.Gpt4oTranscribeDiarizeId), "valid speaker");
            Console.WriteLine("PASS a missing provider label cannot be turned into Speaker A");
        }

        // The middle of this three-part meeting contains speech. Both the
        // leading and trailing parts return the API's valid no-speech response.
        using (var handler = new ResponseHandler((model, file) =>
                   file.Contains("part-0002", StringComparison.Ordinal)
                       ? Speech(model)
                       : Empty(model)))
        using (var client = new HttpClient(handler))
        {
            var transcript = await Transcribe(client, longAudio);
            Check(transcript.Contains("20:01 - 20:03  Speaker A: Welcome to ADsum and NORTHWIND."),
                "empty parts lost later speech, accurate wording, or original timestamps");
            Check(transcript.Contains("No speech detected from 0:00 to 20:00."),
                "the skipped leading part was not explained");
            Check(transcript.Contains("No speech detected from 40:00 to 40:04."),
                "the skipped trailing part was not explained");
            Check(handler.Calls == 6, "both passes did not run for all three parts");
            Console.WriteLine("PASS openai_empty_parts_continue=true original_timestamps=true authoritative_wording=true");
        }

        using (var handler = new ResponseHandler((model, _) => Empty(model)))
        using (var client = new HttpClient(handler))
        {
            await ExpectFailure(() => Transcribe(client, shortAudio), "No speech was detected");
            Console.WriteLine("PASS openai_all_silent_is_actionable_error=true");
        }

        using (var handler = new ResponseHandler((model, _) =>
                   model == TranscriptionModelCatalog.GptTranscribeId ? Speech(model) : Empty(model)))
        using (var client = new HttpClient(handler))
        {
            await ExpectFailure(() => Transcribe(client, shortAudio), "no usable speaker segments");
            Console.WriteLine("PASS openai_missing_speakers_still_fails=true");
        }

        using (var handler = new ResponseHandler((_, _) => """{"text":"These words have no speaker labels.","segments":[]}"""))
        using (var client = new HttpClient(handler))
        {
            await ExpectFailure(
                () => Transcribe(client, longAudio, TranscriptionModelCatalog.Gpt4oTranscribeDiarizeId),
                "without speaker segments");
            Check(handler.Calls == 1, "unlabelled text in a part was silently discarded");
            Console.WriteLine("PASS openai_unlabelled_chunk_rejected=true");
        }

        using (var handler = new ResponseHandler((model, _) => Speech(model)))
        using (var client = new HttpClient(handler))
        {
            var transcript = await Transcribe(client, shortAudio);
            Check(transcript == "0:01 - 0:03  Speaker A: Welcome to ADsum and NORTHWIND.",
                "normal two-pass transcription changed");
            Console.WriteLine("PASS openai_normal_transcription_unchanged=true");
        }

        using (var handler = new ResponseHandler((model, file) =>
                   file.Contains("part-0002", StringComparison.Ordinal) ? Speech(model) : Empty(model)))
        using (var client = new HttpClient(handler))
        {
            var transcript = await Transcribe(client, longAudio, TranscriptionModelCatalog.Gpt4oTranscribeDiarizeId);
            Check(transcript.Contains("20:01 - 20:03  Speaker A:"),
                "the direct diarization model lost speech after an empty part");
            Check(handler.Calls == 3, "the direct model did not process all parts");
            Console.WriteLine("PASS openai_direct_model_empty_parts_continue=true");
        }

        using (var handler = new ResponseHandler((_, _) => """{"error":{"message":"Invalid API key"}}""", HttpStatusCode.Unauthorized))
        using (var client = new HttpClient(handler))
        {
            await ExpectFailure(() => Transcribe(client, shortAudio), "401");
            Console.WriteLine("PASS openai_authentication_error_preserved=true");
        }

        var wordingCalls = 0;
        var speakerCalls = 0;
        using (var handler = new ResponseHandler((model, _) =>
               {
                   if (model == TranscriptionModelCatalog.GptTranscribeId) wordingCalls++;
                   else if (++speakerCalls == 1) throw new HttpRequestException("Simulated connection reset");
                   return Speech(model);
               }))
        using (var client = new HttpClient(handler))
        {
            var transcript = await Transcribe(client, shortAudio);
            Check(transcript.Contains("Speaker A: Welcome to ADsum and NORTHWIND."),
                "transient connection failure prevented a valid transcript");
            Check(wordingCalls == 1 && speakerCalls == 2,
                "retry repeated the completed pass or did not retry the failed pass");
            Console.WriteLine("PASS openai_connection_retry_preserves_completed_pass=true");
        }

        using (var handler = new ResponseHandler((_, _) => throw new HttpRequestException("Persistent connection reset")))
        using (var client = new HttpClient(handler))
        {
            await ExpectFailure(
                () => Transcribe(client, shortAudio, TranscriptionModelCatalog.Gpt4oTranscribeDiarizeId),
                "Persistent connection reset");
            Check(handler.Calls == 3, "connection retries were not bounded");
            Console.WriteLine("PASS openai_connection_retries_bounded=true");
        }
    }

    private static Task<string> Transcribe(HttpClient client, string path,
        string model = TranscriptionModelCatalog.GptTranscribeId) =>
        new OpenAiTranscriptionService(client).TranscribeAsync(path, "test-key-not-real", model, ["ADsum", "NORTHWIND"]);

    private static string Empty(string model) => model == TranscriptionModelCatalog.GptTranscribeId
        ? """{"text":""}"""
        : """{"text":"","segments":[]}""";

    internal static string Speech(string model) => model == TranscriptionModelCatalog.GptTranscribeId
        ? """{"text":"Welcome to ADsum and NORTHWIND."}"""
        : """{"text":"Welcome to Add sum and North wind.","segments":[{"start":1,"end":3,"speaker":"speaker_0","text":"Welcome to Add sum and North wind."}]}""";

    private static async Task ExpectFailure(Func<Task<string>> action, string message)
    {
        try
        {
            await action();
        }
        catch (Exception ex) when (ex.Message.Contains(message, StringComparison.OrdinalIgnoreCase))
        {
            return;
        }
        throw new InvalidOperationException($"Expected transcription to fail with: {message}");
    }

    private static void WriteSilentWave(string path, TimeSpan duration)
    {
        using var writer = new WaveFileWriter(path, new WaveFormat(16000, 16, 1));
        var buffer = new byte[32000];
        for (var second = 0; second < (int)duration.TotalSeconds; second++)
            writer.Write(buffer, 0, buffer.Length);
    }

    private static void Check(bool condition, string message)
    {
        if (!condition) throw new InvalidOperationException(message);
    }

    internal sealed class ResponseHandler(
        Func<string, string, string> respond,
        HttpStatusCode status = HttpStatusCode.OK) : HttpMessageHandler
    {
        public int Calls { get; private set; }

        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var content = (MultipartFormDataContent)request.Content!;
            var fields = content.GroupBy(part => part.Headers.ContentDisposition!.Name!.Trim('"'))
                .ToDictionary(group => group.Key, group => group.First());
            var model = await fields["model"].ReadAsStringAsync(cancellationToken);
            var file = fields["file"].Headers.ContentDisposition!.FileName!.Trim('"');
            if (model == TranscriptionModelCatalog.Gpt4oTranscribeDiarizeId)
            {
                Check(await fields["response_format"].ReadAsStringAsync(cancellationToken) == "diarized_json",
                    "speaker annotations were not requested");
                Check(await fields["chunking_strategy"].ReadAsStringAsync(cancellationToken) == "auto",
                    "long-audio chunking was not requested");
            }
            Calls++;
            return new HttpResponseMessage(status)
            {
                Content = new StringContent(respond(model, file), Encoding.UTF8, "application/json")
            };
        }
    }
}
