using System.Buffers;
using System.IO;
using System.Net;
using System.Net.WebSockets;
using System.Text.Json;
using System.Threading.Channels;

namespace ADsum.Desktop.Services;

internal enum LivePhase { Connecting, Listening, Reconnecting, Unavailable, Finished }

internal sealed record LiveStatus(LivePhase Phase, string Message);

/// <summary>
/// Transcription-only Realtime sessions for a recording. All I/O is on the
/// worker. No meeting files are uploaded by this service.
/// </summary>
internal sealed class OpenAiLiveTranscription : IDisposable
{
    internal const string Model = "gpt-live-transcribe";
    internal const string WhisperModel = "gpt-realtime-whisper";
    private readonly string _model;
    private readonly byte[] _configuration;
    private static readonly Uri Endpoint = new("wss://api.openai.com/v1/realtime?intent=transcription");
    internal static string CaptionDelay(string? value) => value is "minimal" or "medium" ? value : "low";

    internal static byte[] Configuration(string model, string delay = "low") => JsonSerializer.SerializeToUtf8Bytes(new
    {
        type = "session.update",
        session = new
        {
            type = "transcription",
            audio = new
            {
                input = new
                {
                    format = new { type = "audio/pcm", rate = LiveFrame.Rate },
                    transcription = new { model, delay = CaptionDelay(delay) },
                    // Receive text during speech and manually commit each turn.
                    // It requires VAD off. Commit at pauses and on Stop.
                    turn_detection = (object?)null
                }
            }
        }
    });
    private static readonly byte[] Commit = """{"type":"input_audio_buffer.commit"}"""u8.ToArray();
    private readonly CancellationTokenSource _abort = new();
    private readonly Task _worker;
    private readonly LiveAudioFeed _audio;
    private readonly TimeProvider _clock;
    private volatile LiveStatus _status = new(LivePhase.Connecting, "Connecting to OpenAI…");
    private volatile bool _finishing;
    private int _disposed;

    internal LiveTranscript Transcript { get; } = new();
    internal LiveStatus Status => _status;
    internal bool HasGaps => _audio.HasGaps || Transcript.HasGaps;

    internal OpenAiLiveTranscription(LiveAudioFeed audio, string apiKey, string model = Model, string delay = "low")
        : this(audio, token => ConnectAsync(apiKey, token), model: model, delay: delay) { }

    internal OpenAiLiveTranscription(LiveAudioFeed audio, Func<CancellationToken, Task<WebSocket>> connect,
        TimeProvider? clock = null, string model = Model, string delay = "low")
    {
        _model = model == WhisperModel ? WhisperModel : Model;
        _configuration = Configuration(_model, delay);
        _audio = audio;
        _clock = clock ?? TimeProvider.System;
        var token = _abort.Token;
        _worker = Task.Run(() => RunAsync(connect, token));
    }

    internal async Task<LiveDraft> FinishAsync()
    {
        _finishing = true;
        // The recorder completes the feed after both WAV writers release
        // their final callbacks. Closing the queue here could drop a last word.
        if (_status.Phase == LivePhase.Reconnecting)
        {
            // There is no open session to drain. Do not hold up the saved
            // recording for a retry timer or start a new upload after Stop.
            _abort.Cancel();
        }
        else
        {
            _abort.CancelAfter(TimeSpan.FromSeconds(7));
        }
        await _worker.ConfigureAwait(false);
        if (_audio.HasGaps)
        {
            Transcript.MarkPartial();
        }
        return Transcript.Snapshot() with { Model = _model };
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _finishing = true;
        _audio.Complete();
        _abort.Cancel();
        _abort.Dispose();
    }

    private static async Task<WebSocket> ConnectAsync(string apiKey, CancellationToken token)
    {
        var socket = new ClientWebSocket();
        socket.Options.CollectHttpResponseDetails = true;
        socket.Options.KeepAliveInterval = TimeSpan.FromSeconds(15);
        socket.Options.KeepAliveTimeout = TimeSpan.FromSeconds(10);
        try
        {
            socket.Options.SetRequestHeader("Authorization", $"Bearer {apiKey}");
            await socket.ConnectAsync(Endpoint, token).ConfigureAwait(false);
            return socket;
        }
        catch
        {
            var status = socket.HttpStatusCode;
            socket.Dispose();
            if (status is HttpStatusCode.Unauthorized or HttpStatusCode.Forbidden)
            {
                throw new ServiceException("Check the OpenAI key and Realtime access in General.");
            }
            if (status == HttpStatusCode.TooManyRequests)
            {
                throw new ServiceException("OpenAI usage limit reached. Check the project's quota.");
            }
            throw;
        }
    }

    private async Task RunAsync(Func<CancellationToken, Task<WebSocket>> connect, CancellationToken token)
    {
        try
        {
            var retry = 0;
            while (true)
            {
                token.ThrowIfCancellationRequested();
                try
                {
                    Transcript.BeginSession();
                    using var handshake = CancellationTokenSource.CreateLinkedTokenSource(token);
                    handshake.CancelAfter(TimeSpan.FromSeconds(12));
                    using var socket = await connect(handshake.Token).ConfigureAwait(false);
                    await SendAsync(socket, _configuration, handshake.Token).ConfigureAwait(false);
                    await WaitForConfigurationAsync(socket, handshake.Token).ConfigureAwait(false);
                    _status = new(LivePhase.Listening, "Listening");
                    var renew = await StreamAsync(socket, token).ConfigureAwait(false);
                    if (!renew)
                    {
                        _status = new(LivePhase.Finished, "Live transcript finished");
                        return;
                    }
                    retry = 0;
                    _status = new(LivePhase.Connecting, "Renewing OpenAI session…");
                }
                catch (Exception ex) when (ex is WebSocketException or IOException or OperationCanceledException)
                {
                    if (_finishing || token.IsCancellationRequested)
                    {
                        Transcript.MarkPartial();
                        return;
                    }
                    if (_status.Phase == LivePhase.Listening)
                    {
                        Transcript.MarkPartial();
                    }
                    _status = new(LivePhase.Reconnecting, "Connection lost. Reconnecting…");
                    await Task.Delay(TimeSpan.FromSeconds(Math.Min(15, 1 << Math.Min(retry++, 4))), token)
                        .ConfigureAwait(false);
                }
            }
        }
        catch (OperationCanceledException)
        {
            Transcript.MarkPartial();
        }
        catch (Exception ex)
        {
            // Never forward WebSocket diagnostics, headers or server-supplied
            // messages (which can include a fragment of a key) to logs or UI.
            Transcript.MarkPartial();
            _status = new(LivePhase.Unavailable, ex is ServiceException
                ? ex.Message : "Live transcription stopped. Check your connection and OpenAI access.");
        }
        finally
        {
            _audio.Complete();
        }
    }

    private static async Task WaitForConfigurationAsync(WebSocket socket, CancellationToken token)
    {
        while (true)
        {
            using var message = await ReadMessageAsync(socket, token).ConfigureAwait(false);
            if (message.RootElement.GetProperty("type").GetString() == "session.updated")
            {
                return;
            }
        }
    }

    private async Task<bool> StreamAsync(WebSocket socket, CancellationToken token)
    {
        using var session = CancellationTokenSource.CreateLinkedTokenSource(token);
        var receiving = ReceiveAsync(socket, session.Token);
        var sending = SendFramesAsync(socket, _audio.Frames, session.Token);
        try
        {
            // Exactly one reader and one writer. Observe either direction
            // failing immediately, including when loopback is silent.
            var first = await Task.WhenAny(receiving, sending).ConfigureAwait(false);
            await first.ConfigureAwait(false);
            var (commits, renew) = await sending.ConfigureAwait(false);
            using var drain = CancellationTokenSource.CreateLinkedTokenSource(token);
            drain.CancelAfter(TimeSpan.FromSeconds(5));
            while (Transcript.Completed < commits)
            {
                await Task.WhenAny(receiving, Task.Delay(40, drain.Token)).ConfigureAwait(false);
                drain.Token.ThrowIfCancellationRequested();
                if (receiving.IsCompleted && Transcript.Completed < commits)
                    await receiving.ConfigureAwait(false);
            }
            // Final transcripts are already acknowledged. A slow close handshake
            // (including a Windows pipe waiting for its reader) cannot undo them.
            using var close = new CancellationTokenSource(TimeSpan.FromMilliseconds(250));
            try
            {
                await socket.CloseOutputAsync(WebSocketCloseStatus.NormalClosure, null, close.Token)
                    .WaitAsync(close.Token).ConfigureAwait(false);
            }
            catch (Exception ex) when (ex is WebSocketException or IOException or OperationCanceledException
                or ObjectDisposedException)
            {
                socket.Abort();
            }
            return renew;
        }
        finally
        {
            session.Cancel();
            // Always join both tasks before reusing the channel or transcript.
            await Task.WhenAll(receiving, sending).ConfigureAwait(ConfigureAwaitOptions.SuppressThrowing);
        }
    }

    private async Task<(int Commits, bool Renew)> SendFramesAsync(
        WebSocket socket, ChannelReader<LiveFrame> frames, CancellationToken token)
    {
        var commits = 0;
        var pending = 0;
        var through = TimeSpan.Zero;
        var quiet = 0;
        var started = _clock.GetTimestamp();
        await foreach (var frame in frames.ReadAllAsync(token).ConfigureAwait(false))
        {
            if (pending == 0)
            {
                Transcript.StartTurn(frame.Offset);
            }
            await AppendAsync(socket, frame.Pcm, token).ConfigureAwait(false);
            through = frame.Offset + TimeSpan.FromMilliseconds(LiveFrame.Milliseconds);
            pending += LiveFrame.Milliseconds;
            quiet = IsQuiet(frame.Pcm) ? quiet + LiveFrame.Milliseconds : 0;
            if ((pending >= 3_000 && quiet >= 450 && (quiet < pending || pending >= 6_000)) || pending >= 20_000)
            {
                Transcript.EndTurn(through);
                await SendAsync(socket, Commit, token).ConfigureAwait(false);
                commits++;
                pending = 0;
                quiet = 0;
                // Session limits are based on elapsed time, even if a slow
                // uplink dropped frames. Keep buffering during the transition.
                if (!_finishing && _clock.GetElapsedTime(started) >= TimeSpan.FromMinutes(50))
                {
                    return (commits, true);
                }
            }
        }
        if (pending > 0)
        {
            // The API requires at least 100 ms in a manually committed buffer.
            if (pending < 100)
            {
                await AppendAsync(socket, new byte[LiveFrame.Samples * sizeof(short)], token).ConfigureAwait(false);
            }
            Transcript.EndTurn(through);
            await SendAsync(socket, Commit, token).ConfigureAwait(false);
            commits++;
        }
        return (commits, false);
    }

    private static bool IsQuiet(byte[] pcm)
    {
        foreach (var sample in System.Runtime.InteropServices.MemoryMarshal.Cast<byte, short>(pcm))
        {
            if (sample is > 400 or < -400)
            {
                return false;
            }
        }
        return true;
    }

    private async Task ReceiveAsync(WebSocket socket, CancellationToken token)
    {
        while (true)
        {
            using var message = await ReadMessageAsync(socket, token).ConfigureAwait(false);
            Transcript.Apply(message.RootElement);
        }
    }

    private static ValueTask AppendAsync(WebSocket socket, byte[] pcm, CancellationToken token) =>
        SendAsync(socket, JsonSerializer.SerializeToUtf8Bytes(new { type = "input_audio_buffer.append", audio = pcm }), token);

    private static ValueTask SendAsync(WebSocket socket, ReadOnlyMemory<byte> data, CancellationToken token) =>
        socket.SendAsync(data, WebSocketMessageType.Text, true, token);

    private static async Task<JsonDocument> ReadMessageAsync(WebSocket socket, CancellationToken token)
    {
        var buffer = new ArrayBufferWriter<byte>();
        ValueWebSocketReceiveResult part;
        do
        {
            part = await socket.ReceiveAsync(buffer.GetMemory(4096), token).ConfigureAwait(false);
            if (part.MessageType == WebSocketMessageType.Close)
            {
                throw new IOException("Realtime session closed.");
            }
            buffer.Advance(part.Count);
            if (part.MessageType != WebSocketMessageType.Text || buffer.WrittenCount > 1_048_576)
            {
                throw new ServiceException("Unexpected response from OpenAI.");
            }
        } while (!part.EndOfMessage);

        var message = JsonDocument.Parse(buffer.WrittenMemory);
        if (message.RootElement.GetProperty("type").GetString() != "error")
        {
            return message;
        }
        using (message)
        {
            var error = message.RootElement.GetProperty("error");
            var code = error.TryGetProperty("code", out var value) ? value.GetString() : null;
            if (error.TryGetProperty("type", out var category) && category.ValueEquals("server_error"))
                throw new IOException("Realtime session interrupted.");
            throw code switch
            {
                "server_error" or "session_expired" => new IOException("Realtime session interrupted."),
                "insufficient_quota" or "rate_limit_exceeded" => new ServiceException("Check your OpenAI quota and usage limits."),
                "invalid_api_key" or "model_not_found" => new ServiceException("Check key access or choose another live model in General."),
                _ => new ServiceException("OpenAI could not transcribe this session. Try a saved recording instead.")
            };
        }
    }

    private sealed class ServiceException(string message) : Exception(message);
}
