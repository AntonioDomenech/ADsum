using System.Buffers.Binary;
using System.Diagnostics;
using System.IO.Pipes;
using System.Net;
using System.Net.WebSockets;
using System.Text;
using System.Text.Json;
using ADsum.Desktop.Services;
using NAudio.Wave;

var duration = args is ["--soak-minutes", var minutes] ? int.Parse(minutes) : 0;
using var timeout = new CancellationTokenSource(duration > 0
    ? TimeSpan.FromMinutes(duration + 3) : TimeSpan.FromSeconds(55));
var token = timeout.Token;
if (duration > 0)
{
    await SoakAsync(duration);
    return;
}

using (var legacy = JsonDocument.Parse(OpenAiLiveTranscription.Configuration(OpenAiLiveTranscription.WhisperModel)))
{
    var input = legacy.RootElement.GetProperty("session").GetProperty("audio").GetProperty("input");
    Check(input.GetProperty("transcription").GetProperty("model").GetString() == "gpt-realtime-whisper" &&
        input.GetProperty("turn_detection").ValueKind == JsonValueKind.Null, "Whisper compatibility");
    Console.WriteLine("PASS alternative Realtime Whisper configuration");
}
foreach (var value in new[] { "minimal", "low", "medium", "invalid" })
{
    using var config = JsonDocument.Parse(OpenAiLiveTranscription.Configuration(OpenAiLiveTranscription.Model, value));
    var input = config.RootElement.GetProperty("session").GetProperty("audio").GetProperty("input");
    Check(input.GetProperty("transcription").GetProperty("delay").GetString() == (value == "invalid" ? "low" : value),
        "caption speed selection");
}
Console.WriteLine("PASS caption speed and safe default");
MixOnOneTimeline();
AdditionalFormatsAndSuspend();
await ResumeLiveAudioAsync();
OrderAndReplaceTurns();
OrderLateCommitChain();
CheckRequestErrors();
var saved = await StreamBeforeStopAsync();
await RenewLongSessionAsync();
await ReconnectAsync();
await StopDuringRetryAsync();
await RejectWithoutLeakingErrorsAsync();
await CancelBlockedConnectionAsync();
VerifyDraftAndLibrary(saved);

static void Check(bool condition, string message)
{
    if (!condition)
        throw new InvalidOperationException(message);
}

static byte[] ConstantPcm(int count, short sample)
{
    var pcm = new byte[count * 2];
    for (var i = 0; i < count; i++)
        BinaryPrimitives.WriteInt16LittleEndian(pcm.AsSpan(i * 2), sample);
    return pcm;
}

static void CheckRequestErrors()
{
    const string body = """{"error":{"code":"invalid_value","param":"file","message":"secret-test-value"}}""";
    foreach (var status in new[] { HttpStatusCode.BadRequest, HttpStatusCode.Unauthorized,
                 HttpStatusCode.RequestEntityTooLarge, HttpStatusCode.TooManyRequests, HttpStatusCode.ServiceUnavailable })
    {
        var exception = new OpenAiRequestException(status, body);
        Check(!exception.ToString().Contains("secret-test-value"), "file request leaked server error text");
        Check(exception.TrySmallerAudioFiles == (status is HttpStatusCode.BadRequest or HttpStatusCode.RequestEntityTooLarge),
            "file size retry classification");
    }
    Check(!new OpenAiRequestException(HttpStatusCode.BadRequest, "<html>").TrySmallerAudioFiles, "non-JSON error");
    Console.WriteLine("PASS sanitized notes and transcript request errors, preserved file-size fallback");
}

static void MixOnOneTimeline()
{
    var mixer = new LivePcmMixer();
    var mic = new WaveFormat(16_000, 16, 1);
    var system = WaveFormat.CreateIeeeFloatWaveFormat(48_000, 2);
    var stereo = new byte[2_400 * 8];
    for (var i = 0; i < stereo.Length; i += 8)
        BinaryPrimitives.WriteSingleLittleEndian(stereo.AsSpan(i), 0.5f);

    Check(mixer.Add(stereo, system, stereo.Length), "loopback rejected");
    Check(mixer.Add(ConstantPcm(1600, 8192), mic, 0), "mic rejected");
    var first = mixer.ReadFrame();
    var second = mixer.ReadFrame();
    var third = mixer.ReadFrame();
    Check(first.Pcm.Length == 2400 && first.StartSample == 0, "PCM16 24 kHz framing");
    Check(BinaryPrimitives.ReadInt16LittleEndian(first.Pcm) == 6143, "missing mic");
    Check(BinaryPrimitives.ReadInt16LittleEndian(second.Pcm) == 12287, "missing mixed overlap");
    Check(third.Pcm.All(b => b == 0), "stale audio in gap");
    Check(!mixer.Add(stereo, system, 0), "late packet not reported");
    for (var frame = 3; frame < 110; frame++)
    {
        var pcm = ConstantPcm(2205, 8000);
        Check(mixer.Add(pcm, new WaveFormat(44100, 16, 1), frame * pcm.Length), "44.1 kHz placement");
        Check(BinaryPrimitives.ReadInt16LittleEndian(mixer.ReadFrame().Pcm) == 5999, "ring or clock drift");
    }
    Console.WriteLine("PASS 16/44.1/48 kHz, stereo downmix, offsets, overlap, silence, bounded ring");
}

static void AdditionalFormatsAndSuspend()
{
    var mixer = new LivePcmMixer();
    foreach (var width in new[] { 3, 4 })
    {
        var format = new WaveFormat(24000, width * 8, 2);
        var pcm = new byte[LiveFrame.Samples * format.BlockAlign];
        for (var i = 0; i < pcm.Length; i += width)
            pcm[i + width - 1] = 0xc0; // -0.5 in both channels
        var offset = mixer.Position * format.BlockAlign;
        Check(!mixer.Add(pcm.AsSpan(1), format, offset), "partial sample was accepted");
        Check(mixer.Add(pcm, format, offset), "integer PCM rejected");
        Check(BinaryPrimitives.ReadInt16LittleEndian(mixer.ReadFrame().Pcm) == -12287, "integer sign or scale");
    }

    var floats = WaveFormat.CreateIeeeFloatWaveFormat(24_000, 1);
    var signal = new byte[LiveFrame.Samples * 4];
    BinaryPrimitives.WriteSingleLittleEndian(signal, float.NaN);
    BinaryPrimitives.WriteSingleLittleEndian(signal.AsSpan(4), 1f);
    for (var i = 0; i < 2; i++)
        Check(mixer.Add(signal, floats, mixer.Position * 4), "float PCM rejected");
    var mixed = mixer.ReadFrame().Pcm;
    Check(BinaryPrimitives.ReadInt16LittleEndian(mixed) == 0 &&
        BinaryPrimitives.ReadInt16LittleEndian(mixed.AsSpan(2)) == short.MaxValue, "non-finite sample or clipping");
    var resume = 4L * 3600 * LiveFrame.Rate;
    Check(mixer.SkipClockJump(resume) && resume - mixer.Position == LiveFrame.Rate &&
        mixer.ReadFrame().Pcm.All(b => b == 0), "suspend caused unbounded silence or stale data");
    Console.WriteLine("PASS 24/32-bit PCM, float clipping, malformed frames, four-hour clock jump");
}

static void OrderLateCommitChain()
{
    var transcript = new LiveTranscript();
    transcript.BeginSession();
    foreach (var time in new[] { 0, 7, 18 }) transcript.StartTurn(TimeSpan.FromSeconds(time));
    foreach (var (id, prior) in new (string, string?)[] { ("c","b"), ("b","a"), ("a",null) })
    {
        transcript.Apply(JsonSerializer.SerializeToElement(new
        {
            type = "conversation.item.input_audio_transcription.completed", item_id = id, transcript = id
        }));
        transcript.Apply(JsonSerializer.SerializeToElement(new
        {
            type = "input_audio_buffer.committed", item_id = id, previous_item_id = prior
        }));
    }
    var draft = transcript.Snapshot();
    Check(draft.Lines.Select(line => line.Text).SequenceEqual(["a", "b", "c"]) &&
        draft.Lines[^1].Timestamp == "00:00:18", "out-of-order commit chain");
    Console.WriteLine("PASS results arriving before predecessor commits");
}

static void OrderAndReplaceTurns()
{
    var transcript = new LiveTranscript();
    transcript.BeginSession();
    transcript.StartTurn(TimeSpan.Zero);
    transcript.StartTurn(TimeSpan.FromSeconds(9));
    void Apply(string json)
    {
        using var doc = JsonDocument.Parse(json);
        transcript.Apply(doc.RootElement);
    }
    Apply("""{"type":"input_audio_buffer.committed","item_id":"a","previous_item_id":null}""");
    Apply("""{"type":"input_audio_buffer.committed","item_id":"b","previous_item_id":"a"}""");
    Apply("""{"type":"conversation.item.input_audio_transcription.completed","item_id":"b","transcript":"Second."}""");
    Apply("""{"type":"conversation.item.input_audio_transcription.delta","item_id":"a","delta":"Fir"}""");
    Apply("""{"type":"conversation.item.input_audio_transcription.delta","item_id":"a","delta":"st"}""");
    Check(transcript.TakeChanges().Lines[0].Text == "First", "delta concatenation");
    Check(transcript.TakeChanges().Lines.Count == 0, "unnecessary UI updates");
    Apply("""{"type":"conversation.item.input_audio_transcription.completed","item_id":"a","transcript":"First!"}""");
    Apply("""{"type":"conversation.item.input_audio_transcription.delta","item_id":"a","delta":"late"}""");
    Apply("""{"type":"conversation.item.input_audio_transcription.completed","item_id":"a","transcript":"duplicate"}""");
    var draft = transcript.Snapshot();
    Check(!draft.IsPartial && draft.Lines.Count == 2 && transcript.Completed == 2, "stale or duplicate events");
    Check(draft.Lines[0].Text == "First!" && draft.Lines[1].Timestamp == "00:00:09", "speech ordering");
    transcript.BeginSession();
    transcript.StartTurn(TimeSpan.FromMinutes(90));
    Apply("""{"type":"conversation.item.input_audio_transcription.delta","item_id":"a","delta":"Third"}""");
    Apply("""{"type":"conversation.item.input_audio_transcription.failed","item_id":"a"}""");
    var partial = transcript.Snapshot();
    Check(partial.IsPartial && partial.Lines[2].Timestamp == "01:30:00", "session isolation or hour rollover");
    Console.WriteLine("PASS incremental text, reordered completions, duplicate events, failed items, 90-minute timestamps");
}

async Task ResumeLiveAudioAsync()
{
    var time = new SessionClock();
    using var clock = new RecordingClock(time);
    clock.Start();
    var feed = new LiveAudioFeed();
    feed.Start(clock);
    var (client, server) = await SocketPairAsync();
    using var peer = server;
    using var live = new OpenAiLiveTranscription(feed, _ => Task.FromResult(client));
    await HandshakeAsync(peer);
    var format = new WaveFormat(24000, 16, 1);
    var before = ConstantPcm(6000, 8000);
    var after = ConstantPcm(6000, -8000);
    feed.Capture(before, before.Length, format, 0);
    time.Advance(TimeSpan.FromMilliseconds(250));
    Check(clock.Elapsed.TotalMilliseconds == 250 && !feed.HasGaps, "clock before sleep");
    time.Advance(TimeSpan.FromHours(4));
    Check(clock.Elapsed.TotalMilliseconds == 250 && feed.HasGaps, "suspension went unnoticed");
    feed.Capture(after, after.Length, format, before.Length);
    time.Advance(TimeSpan.FromMilliseconds(250));
    var finish = live.FinishAsync();
    feed.Complete();
    for (var n = 0; n < 10; n++)
    {
        var audio = await ReadAsync(peer);
        Check(audio.GetProperty("type").GetString() == "input_audio_buffer.append", "missing audio after pause");
        var pcm = audio.GetProperty("audio").GetBytesFromBase64();
        Check(BinaryPrimitives.ReadInt16LittleEndian(pcm) == (n < 5 ? 5999 : -5999),
            "replayed silence or lost speech after pause");
    }
    Check((await ReadAsync(peer)).GetProperty("type").GetString() == "input_audio_buffer.commit", "burst after resume");
    await SendAsync(peer, """{"type":"input_audio_buffer.committed","item_id":"a","previous_item_id":null}""");
    await SendAsync(peer, """{"type":"conversation.item.input_audio_transcription.completed","item_id":"a","transcript":"Before and after."}""");
    var draft = await finish.WaitAsync(token);
    Check(draft.IsPartial && draft.Lines.Single().Text == "Before and after.", "missing warning or final turn");
    time.Advance(TimeSpan.FromSeconds(1));
    Check(clock.Elapsed.TotalMilliseconds == 1500, "ending live audio stopped local recording");
    Console.WriteLine("PASS four-hour suspension, exact live audio on both sides, partial draft, independent local clock");
}

async Task<LiveDraft> StreamBeforeStopAsync()
{
    var (client, server) = await SocketPairAsync();
    using var peer = server;
    var feed = new LiveAudioFeed();
    using var live = new OpenAiLiveTranscription(feed, _ => Task.FromResult(client));
    feed.Start();
    var bytes = ConstantPcm(4800, 6000);
    feed.Capture(bytes, bytes.Length, new WaveFormat(16000, 16, 1), 0);
    Array.Clear(bytes); // the driver reuses this buffer immediately
    var started = Stopwatch.StartNew();
    await HandshakeAsync(peer);
    var audio = await ReadAsync(peer);
    Check(audio.GetProperty("type").GetString() == "input_audio_buffer.append", "unexpected first audio event");
    var encoded = audio.GetProperty("audio").GetBytesFromBase64();
    Check(encoded.Length == 2400 && BinaryPrimitives.ReadInt16LittleEndian(encoded) > 4000, "source buffer ownership");

    await SendAsync(peer, """{"type":"conversation.item.input_audio_transcription.delta","item_id":"first","delta":"Bienvenidos a la reunión"}""");
    await UntilAsync(() => live.Transcript.Snapshot().Lines.Count == 1);
    var interim = live.Transcript.Snapshot().Lines.Single();
    Check(interim.Text == "Bienvenidos a la reunión" && !interim.IsFinal, "missing text while recording");
    var latency = started.ElapsedMilliseconds;
    var finish = live.FinishAsync();
    feed.Complete();
    do { audio = await ReadAsync(peer); } while (audio.GetProperty("type").GetString() == "input_audio_buffer.append");
    Check(audio.GetProperty("type").GetString() == "input_audio_buffer.commit", "last audio was not committed");
    Check(!finish.IsCompleted, "did not wait for final transcription");
    await SendAsync(peer, """{"type":"input_audio_buffer.committed","item_id":"first","previous_item_id":null}""");
    await SendAsync(peer, """{"type":"conversation.item.input_audio_transcription.completed","item_id":"first","transcript":"Bienvenidos a la reunión."}""");
    var draft = await finish.WaitAsync(token);
    Check(started.ElapsedMilliseconds - latency < 2500, "peer close blocked the completed draft");
    Check(!draft.IsPartial && draft.Lines.Single().Text == "Bienvenidos a la reunión.", "final text did not replace interim");
    var saved = LiveSpeakerAlignment.Read(draft.ToText(includeTiming: true)).Passages.Single();
    Check(saved.Start == 0 && saved.End >= 0.3 && saved.Words == draft.Lines.Single().Text,
        "final audio frame timing was lost");
    Console.WriteLine($"PASS WebSocket configuration, fragmented UTF-8, delta before Stop ({latency} ms locally), final commit and drain");
    return draft;
}

async Task RenewLongSessionAsync()
{
    var clock = new SessionClock();
    var first = await SocketPairAsync();
    var second = await SocketPairAsync();
    using var peer1 = first.Server;
    using var peer2 = second.Server;
    var feed = new LiveAudioFeed();
    var connections = 0;
    using var live = new OpenAiLiveTranscription(feed,
        _ => Task.FromResult(Interlocked.Increment(ref connections) == 1 ? first.Client : second.Client), clock);
    feed.Start();
    await HandshakeAsync(peer1);
    var message = await ReadAsync(peer1);
    Check(message.GetProperty("type").GetString() == "input_audio_buffer.append", "missing session start");
    clock.Advance(TimeSpan.FromMinutes(51));
    var frames = 1;
    while ((await ReadAsync(peer1)).GetProperty("type").GetString() == "input_audio_buffer.append") frames++;
    Check(frames == 120 && connections == 1, "session ended before the next six-second quiet boundary");
    await SendAsync(peer1, """{"type":"input_audio_buffer.committed","item_id":"a","previous_item_id":null}""");
    await SendAsync(peer1, """{"type":"conversation.item.input_audio_transcription.completed","item_id":"a","transcript":"First session."}""");
    await HandshakeAsync(peer2);
    var next = await ReadAsync(peer2);
    Check(next.GetProperty("type").GetString() == "input_audio_buffer.append", "renewed session lost first audio");
    var finish = live.FinishAsync();
    feed.Complete();
    var count = 1;
    while ((await ReadAsync(peer2)).GetProperty("type").GetString() == "input_audio_buffer.append") count++;
    Check(count >= 2, "short final commit missing padding");
    await SendAsync(peer2, """{"type":"input_audio_buffer.committed","item_id":"a","previous_item_id":null}""");
    await SendAsync(peer2, """{"type":"conversation.item.input_audio_transcription.completed","item_id":"a","transcript":"Second session."}""");
    var result = await finish.WaitAsync(token);
    Check(!result.IsPartial && connections == 2 && result.Lines.Count == 2 &&
        result.Lines[1].Offset == TimeSpan.FromSeconds(6) && result.Lines[1].Text == "Second session.",
        "renewal changed timestamps, lost text or falsely marked the draft partial");
    Console.WriteLine("PASS 51-minute session clock, renewal at a quiet boundary, ordered text across sessions");
}

async Task ReconnectAsync()
{
    var first = await SocketPairAsync();
    var second = await SocketPairAsync();
    using var peer1 = first.Server;
    using var peer2 = second.Server;
    var feed = new LiveAudioFeed();
    var connections = 0;
    using var live = new OpenAiLiveTranscription(feed,
        _ => Task.FromResult(Interlocked.Increment(ref connections) == 1 ? first.Client : second.Client));
    feed.Start();
    await HandshakeAsync(peer1);
    await ReadAsync(peer1);
    await SendAsync(peer1, """{"type":"conversation.item.input_audio_transcription.delta","item_id":"a","delta":"Before"}""");
    await UntilAsync(() => live.Transcript.Snapshot().Lines.Count == 1);
    await peer1.CloseOutputAsync(WebSocketCloseStatus.EndpointUnavailable, null, token);
    await HandshakeAsync(peer2);
    await ReadAsync(peer2);
    await SendAsync(peer2, """{"type":"conversation.item.input_audio_transcription.delta","item_id":"a","delta":"After"}""");
    await UntilAsync(() => live.Transcript.Snapshot().Lines.Count == 2);
    var finish = live.FinishAsync();
    feed.Complete();
    while ((await ReadAsync(peer2)).GetProperty("type").GetString() != "input_audio_buffer.commit") { }
    await SendAsync(peer2, """{"type":"conversation.item.input_audio_transcription.completed","item_id":"a","transcript":"After!"}""");
    var draft = await finish.WaitAsync(token);
    Check(draft.IsPartial && draft.Lines[0].Text == "Before" && draft.Lines[1].Text == "After!", "loss across reconnect");
    Console.WriteLine("PASS disconnect, automatic reconnect, retained partial text and reused item ID");
}

async Task StopDuringRetryAsync()
{
    var feed = new LiveAudioFeed();
    var attempts = 0;
    using var live = new OpenAiLiveTranscription(feed, _ =>
    {
        Interlocked.Increment(ref attempts);
        throw new IOException("test connection unavailable");
    });
    feed.Start();
    await UntilAsync(() => live.Status.Phase == LivePhase.Reconnecting);
    feed.Complete();
    var draft = await live.FinishAsync().WaitAsync(TimeSpan.FromMilliseconds(850), token);
    Check(attempts == 1 && draft.IsPartial, "Stop retried a failed connection");
    Console.WriteLine("PASS Stop cancels a pending connection retry");
}

async Task RejectWithoutLeakingErrorsAsync()
{
    var (client, server) = await SocketPairAsync();
    using var peer = server;
    var feed = new LiveAudioFeed();
    using var live = new OpenAiLiveTranscription(feed, _ => Task.FromResult(client));
    feed.Start();
    await ReadAsync(peer);
    await SendAsync(peer, """{"type":"error","error":{"code":"invalid_api_key","message":"secret-test-value"}}""");
    await UntilAsync(() => live.Status.Phase == LivePhase.Unavailable);
    Check(!live.Status.Message.Contains("secret-test-value"), "server message leaked");
    Check((await live.FinishAsync()).IsPartial, "rejected request considered complete");
    Console.WriteLine("PASS authentication error is safe to show and sends no audio");
}

async Task CancelBlockedConnectionAsync()
{
    var feed = new LiveAudioFeed();
    feed.Start();
    using var live = new OpenAiLiveTranscription(feed, async t =>
    {
        await Task.Delay(Timeout.Infinite, t);
        throw new InvalidOperationException();
    });
    var timer = Stopwatch.StartNew();
    for (var i = 0; i < 1000; i++)
        feed.Capture(ConstantPcm(800, 1000), 1600, new WaveFormat(16000, 16, 1), i * 1600);
    Check(timer.Elapsed < TimeSpan.FromSeconds(1), "audio thread stalled on blocked connection");
    feed.Complete();
    var result = await live.FinishAsync().WaitAsync(TimeSpan.FromSeconds(9), token);
    Check(result.IsPartial && live.HasGaps, "bounded overflow or timeout not reported");
    Console.WriteLine("PASS overloaded queue, bounded Stop during blocked connection");
}

void VerifyDraftAndLibrary(LiveDraft draft)
{
    var root = Path.Combine(Path.GetTempPath(), $"adsum5-live-{Guid.NewGuid():N}");
    try
    {
        var folder = Path.Combine(root, "20261215-0900-untitled-meeting");
        Directory.CreateDirectory(folder);
        var path = Path.Combine(folder, "recording.wav");
        using (var wav = new WaveFileWriter(path, new WaveFormat(16_000, 16, 1)))
            wav.Write(new byte[32000]);
        var metrics = new TrackMetrics(path, TimeSpan.FromSeconds(1), 0, 0);
        var source = new RecordingResult("Untitled meeting", folder, new DateTime(2026, 12, 15, 9, 0, 0), metrics.Duration,
            null, null, path, null, null, metrics, metrics, metrics);
        Check(MeetingArtifactStore.SaveLiveDraft(source, new LiveDraft([], true)) == source, "empty file created");
        var result = MeetingArtifactStore.SaveLiveDraft(source, draft with { IsPartial = true });
        Check(result.NeedsTitle && result.Name == source.Name, "draft locked in a title before AI naming");
        Check(File.Exists(result.MixedPath) && File.Exists(result.TranscriptPath), "draft or WAV lost on topic generation");
        var text = File.ReadAllText(result.TranscriptPath!);
        Check(text.Contains("Partial draft") && text.Contains("reunión.") && !text.Contains("Speaker A"), "draft provenance");
        var preview = MeetingArtifactStore.TranscriptBody(text);
        Check(preview.StartsWith("Partial draft.") && preview.Contains("reunión.") && !preview.Contains("## Transcript"),
            "partial draft warning missing from preview");
        var final = MeetingArtifactStore.SaveTranscript(result, "Speaker A: final.", TranscriptionModelCatalog.Default, null, []);
        var meeting = new MeetingLibraryService(root).GetMeetings().Single();
        Check(meeting.TranscriptVersions.Count == 2 && meeting.TranscriptVersions.Any(v => v.ModelId == TranscriptionModelCatalog.LiveDraftId), "draft missing from library");
        Check(File.ReadAllText(result.TranscriptPath!) == text && File.Exists(final.TranscriptPath), "final overwrote draft");
        Check(new MeetingLibraryService().RootDirectory.EndsWith(Path.Combine("ADsum5", "Recordings")), "profile isolation");
        Console.WriteLine("PASS draft metadata, deferred naming, separate speaker version, isolated library");
    }
    finally
    {
        if (Directory.Exists(root))
            Directory.Delete(root, true);
    }
}

async Task UntilAsync(Func<bool> ready)
{
    while (!ready())
        await Task.Delay(15, token);
}

async Task<(WebSocket Client, WebSocket Server)> SocketPairAsync()
{
    var name = $"adsum5-{Guid.NewGuid():N}";
    var server = new NamedPipeServerStream(name, PipeDirection.InOut, 1, PipeTransmissionMode.Byte, PipeOptions.Asynchronous);
    var client = new NamedPipeClientStream(".", name, PipeDirection.InOut, PipeOptions.Asynchronous);
    await Task.WhenAll(server.WaitForConnectionAsync(token), client.ConnectAsync(token));
    return (WebSocket.CreateFromStream(client, false, null, TimeSpan.Zero),
            WebSocket.CreateFromStream(server, true, null, TimeSpan.Zero));
}

async Task HandshakeAsync(WebSocket peer)
{
    var message = await ReadAsync(peer);
    var session = message.GetProperty("session");
    var input = session.GetProperty("audio").GetProperty("input");
    Check(message.GetProperty("type").GetString() == "session.update" &&
        session.GetProperty("type").GetString() == "transcription" &&
        input.GetProperty("format").GetProperty("type").GetString() == "audio/pcm" &&
        input.GetProperty("format").GetProperty("rate").GetInt32() == 24_000 &&
        input.GetProperty("transcription").GetProperty("model").GetString() == "gpt-live-transcribe" &&
        input.GetProperty("transcription").GetProperty("delay").GetString() == "low" &&
        input.GetProperty("turn_detection").ValueKind == JsonValueKind.Null, "Realtime configuration");
    await SendAsync(peer, """{"type":"session.created"}""");
    await SendAsync(peer, """{"type":"session.updated"}""");
}

async Task<JsonElement> ReadAsync(WebSocket socket)
{
    var buffer = new byte[8192];
    var count = 0;
    ValueWebSocketReceiveResult part;
    do
    {
        part = await socket.ReceiveAsync(buffer.AsMemory(count), token);
        if (part.MessageType == WebSocketMessageType.Close) throw new EndOfStreamException();
        count += part.Count;
    } while (!part.EndOfMessage);
    return JsonSerializer.Deserialize<JsonElement>(buffer.AsSpan(0, count));
}

async Task SendAsync(WebSocket socket, string message)
{
    var bytes = Encoding.UTF8.GetBytes(message);
    var split = Array.IndexOf(bytes, (byte)0xC3) + 1;
    if (split == 0)
        split = bytes.Length / 2;
    await socket.SendAsync(bytes.AsMemory(0, split), WebSocketMessageType.Text, false, token);
    await socket.SendAsync(bytes.AsMemory(split), WebSocketMessageType.Text, true, token);
}

// Exercise real elapsed time, not a stepped test clock. The local WebSocket
// peer deliberately disconnects once. No sound device, key or remote endpoint.
async Task SoakAsync(int minutes)
{
    var dir = Path.Combine(Path.GetTempPath(), $"adsum5-soak-{Guid.NewGuid():N}");
    Directory.CreateDirectory(dir);
    var file = Path.Combine(dir, "recording.wav");
    var peers = new List<Task>();
    var connections = 0;
    var acknowledgements = 0;
    var frames = 0;
    var watch = Stopwatch.StartNew();
    var process = Process.GetCurrentProcess();
    var cpuStart = process.TotalProcessorTime;
    var samples = new WaveFormat(24000, 16, 1);
    var feed = new LiveAudioFeed();
    try
    {
        async Task ServeAsync(WebSocket socket, int index)
        {
            using (socket)
            {
                await HandshakeAsync(socket);
                string? previous = null;
                try
                {
                    while (true)
                    {
                        var request = await ReadAsync(socket);
                        if (request.GetProperty("type").GetString() == "input_audio_buffer.append")
                        {
                            Check(request.GetProperty("audio").GetBytesFromBase64().Length == 2400, "PCM frame length");
                            Interlocked.Increment(ref frames);
                            if (index == 1 && watch.Elapsed.TotalSeconds > 20)
                            {
                                socket.Abort();
                                return;
                            }
                            continue;
                        }
                        Check(request.GetProperty("type").GetString() == "input_audio_buffer.commit", "unexpected client event");
                        var id = $"turn-{Interlocked.Increment(ref acknowledgements)}";
                        await SendAsync(socket, JsonSerializer.Serialize(new { type = "input_audio_buffer.committed", item_id = id, previous_item_id = previous }));
                        await SendAsync(socket, JsonSerializer.Serialize(new { type = "conversation.item.input_audio_transcription.delta", item_id = id, delta = "Synthetic" }));
                        await SendAsync(socket, JsonSerializer.Serialize(new { type = "conversation.item.input_audio_transcription.completed", item_id = id, transcript = "Synthetic test." }));
                        previous = id;
                    }
                }
                catch (Exception ex) when (ex is EndOfStreamException or WebSocketException) { }
            }
        }

        using var session = new OpenAiLiveTranscription(feed, async _ =>
        {
            var pair = await SocketPairAsync();
            peers.Add(ServeAsync(pair.Server, ++connections));
            return pair.Client;
        });
        var block = ConstantPcm(1200, 3600);
        var silence = new byte[block.Length];
        var total = checked(minutes * 1200);
        feed.Start();
        watch.Restart();
        using (var writer = new WaveFileWriter(file, samples))
        {
            for (var n = 0; n < total; n++)
            {
            Check(watch.ElapsedMilliseconds - n * 50L < 5000,
                "The test process paused for five seconds or more. Repeat the elapsed test with Windows awake.");
                var bytes = n % 80 < 68 ? block : silence;
                writer.Write(bytes, 0, bytes.Length);
                feed.Capture(bytes, bytes.Length, samples, (long)n * bytes.Length);
                var remaining = (n + 1L) * 50 - watch.ElapsedMilliseconds;
                if (remaining > 0) await Task.Delay((int)remaining, token);
                if (n == 599 || (n + 1) % 6000 == 0)
                {
                    process.Refresh();
                    Console.WriteLine($"elapsed={watch.Elapsed:c} connections={connections} frames={frames} turns={acknowledgements} memory_MiB={process.WorkingSet64 / 1048576.0:F1} cpu_s={(process.TotalProcessorTime - cpuStart).TotalSeconds:F2} status={session.Status.Phase}");
                    Check(session.Status.Phase != LivePhase.Unavailable, "WebSocket peer failed");
                }
            }
        }
        var finish = session.FinishAsync();
        feed.Complete();
        var draft = await finish.WaitAsync(token);
        await Task.WhenAll(peers).WaitAsync(token);
        using var wave = new WaveFileReader(file);
        Check(wave.TotalTime == TimeSpan.FromMinutes(minutes), "incomplete local audio");
        Check(connections == 2 + (int)Math.Floor((minutes * 60 - 21) / 3000d), "wrong renewal count");
        Check(draft.IsPartial && draft.Lines.Count == acknowledgements && draft.Lines[^1].Offset.TotalSeconds >= minutes * 60 - 6, "missing final turn or gap marker");
        Check(draft.Lines.All(line => line.End is { } end && end > line.Offset),
            "lost live turn boundaries after reconnect");
        Check(!feed.HasGaps && Math.Abs(total - frames) <= 4, "overload or audio loss beyond forced interruption");
        Console.WriteLine($"PASS {minutes} min wall clock, {connections} sessions, {acknowledgements} turns, {frames} frames, {wave.Length} PCM bytes. Partial draft flagged, local WAV complete.");
    }
    finally { if (File.Exists(file)) File.Delete(file); Directory.Delete(dir); }
}

sealed class SessionClock : TimeProvider
{
    private long _ticks;
    public override long TimestampFrequency => TimeSpan.TicksPerSecond;
    public override long GetTimestamp() => Interlocked.Read(ref _ticks);
    public void Advance(TimeSpan by) => Interlocked.Add(ref _ticks, by.Ticks);
}
