using System.Buffers;
using System.Buffers.Binary;
using System.Threading.Channels;
using NAudio.Wave;

namespace ADsum.Desktop.Services;

internal readonly record struct LiveFrame(long StartSample, byte[] Pcm)
{
    internal const int Rate = 24_000;
    internal const int Milliseconds = 50;
    internal const int Samples = Rate * Milliseconds / 1000;
    internal TimeSpan Offset => TimeSpan.FromSeconds((double)StartSample / Rate);
}

/// <summary>
/// A tap on the two original WAV writers. The WASAPI threads only copy their
/// reusable buffers. The optional live path must never wait on the network,
/// run a resampler on a capture thread, or change the saved audio.
/// </summary>
internal sealed class LiveAudioFeed
{
    private readonly record struct Packet(byte[] Bytes, int Count, WaveFormat Format, long StartByte);

    private readonly Channel<Packet> _input;
    private readonly Channel<LiveFrame> _output;
    private RecordingClock? _clock;
    private bool _ownsClock;
    private int _gaps;
    private int _ended;

    internal LiveAudioFeed()
    {
        _input = Channel.CreateBounded<Packet>(
            new BoundedChannelOptions(64) { FullMode = BoundedChannelFullMode.DropOldest, SingleReader = true },
            dropped =>
            {
                ArrayPool<byte>.Shared.Return(dropped.Bytes, clearArray: true);
                MarkGap();
            });
        // Retain a short connection / reconnect window, never a meeting's worth of PCM.
        _output = Channel.CreateBounded<LiveFrame>(
            new BoundedChannelOptions(12_000 / LiveFrame.Milliseconds)
            {
                FullMode = BoundedChannelFullMode.DropOldest,
                SingleWriter = true,
                SingleReader = true
            }, _ => MarkGap());
    }

    internal ChannelReader<LiveFrame> Frames => _output.Reader;
    internal bool HasGaps => Volatile.Read(ref _gaps) != 0 || _clock?.Interrupted == true;

    internal void Start(RecordingClock? recordingClock = null)
    {
        _ownsClock = recordingClock is null;
        _clock = recordingClock ?? new RecordingClock();
        if (_ownsClock) _clock.Start();
        _ = Task.Run(MixAsync);
    }

    internal void Capture(byte[] buffer, int count, WaveFormat format, long startByte)
    {
        if (count <= 0 || Volatile.Read(ref _ended) != 0)
        {
            return;
        }

        var copy = ArrayPool<byte>.Shared.Rent(count);
        buffer.AsSpan(0, count).CopyTo(copy);
        if (!_input.Writer.TryWrite(new Packet(copy, count, format, startByte)))
        {
            ArrayPool<byte>.Shared.Return(copy, clearArray: true);
        }
    }

    internal void Complete()
    {
        if (Interlocked.Exchange(ref _ended, 1) == 0)
        {
            // A conversion or network error must never stop the WAV timeline.
            if (_ownsClock) _clock?.Dispose();
            _input.Writer.TryComplete();
        }
    }

    internal void MarkGap() => Interlocked.Exchange(ref _gaps, 1);

    private async Task MixAsync()
    {
        // Loopback can stop producing callbacks entirely during silence. Use the
        // recorder's clock, leaving room for the next delayed WASAPI packet.
        const int alignmentDelay = LiveFrame.Rate / 4;
        var mixer = new LivePcmMixer();
        using var timer = new PeriodicTimer(TimeSpan.FromMilliseconds(LiveFrame.Milliseconds));
        try
        {
            do
            {
                var elapsed = (long)(_clock!.Elapsed.TotalSeconds * LiveFrame.Rate);
                if (mixer.SkipClockJump(elapsed))
                {
                    MarkGap();
                }
                while (_input.Reader.TryRead(out var packet))
                {
                    try
                    {
                        if (!mixer.Add(packet.Bytes.AsSpan(0, packet.Count), packet.Format, packet.StartByte))
                        {
                            MarkGap();
                        }
                    }
                    finally
                    {
                        ArrayPool<byte>.Shared.Return(packet.Bytes, clearArray: true);
                    }
                }

                var finished = _input.Reader.Completion.IsCompleted;
                var through = finished ? Math.Max(mixer.EndSample, elapsed) : elapsed - alignmentDelay;
                while (mixer.Position + LiveFrame.Samples <= through || (finished && mixer.Position < through))
                {
                    _output.Writer.TryWrite(mixer.ReadFrame());
                }
                if (finished)
                {
                    break;
                }
            } while (await timer.WaitForNextTickAsync().ConfigureAwait(false));
        }
        catch (Exception)
        {
            // Conversion failures affect the draft only. Do not expose packet
            // contents or stop either original file writer.
            MarkGap();
            Complete();
        }
        finally
        {
            while (_input.Reader.TryRead(out var packet))
            {
                ArrayPool<byte>.Shared.Return(packet.Bytes, clearArray: true);
            }
            _output.Writer.TryComplete();
        }
    }
}

/// <summary>
/// Places each channel at its WAV timeline offset, downmixing all device
/// channels and resampling to little-endian 24 kHz mono PCM16. A bounded ring
/// also handles a mic running at a different rate from the output device.
/// </summary>
internal sealed class LivePcmMixer
{
    private readonly float[] _mix = new float[LiveFrame.Rate * 4];
    internal long Position { get; private set; }
    internal long EndSample { get; private set; }

    internal bool SkipClockJump(long elapsedSamples)
    {
        if (elapsedSamples - Position <= _mix.Length) return false;
        // After sleep/resume, skip elapsed silence instead of allocating and
        // queuing thousands of frames that the bounded channel would discard.
        Array.Clear(_mix);
        Position = (elapsedSamples - LiveFrame.Rate) / LiveFrame.Samples * LiveFrame.Samples;
        EndSample = Position;
        return true;
    }

    internal bool Add(ReadOnlySpan<byte> bytes, WaveFormat deviceFormat, long startByte)
    {
        var format = deviceFormat.AsStandardWaveFormat();
        var floating = format.Encoding == WaveFormatEncoding.IeeeFloat;
        if ((floating && format.BitsPerSample != 32) ||
            (!floating && (format.Encoding != WaveFormatEncoding.Pcm || format.BitsPerSample is not (16 or 24 or 32))))
        {
            return false;
        }

        if (format.BlockAlign <= 0 || format.Channels <= 0 || format.SampleRate <= 0 ||
            startByte < 0 || bytes.Length == 0 || bytes.Length % format.BlockAlign != 0)
        {
            return false;
        }
        var count = bytes.Length / format.BlockAlign;
        var sourceStart = startByte / format.BlockAlign;
        var step = (double)format.SampleRate / LiveFrame.Rate;
        var first = (long)Math.Round(sourceStart / step);
        var end = (long)Math.Round((sourceStart + count) / step);
        var until = Math.Min(end, Position + _mix.Length);
        EndSample = Math.Max(EndSample, until);

        for (var i = Math.Max(first, Position); i < until; i++)
        {
            var source = Math.Max(0, i * step - sourceStart);
            var left = Math.Min((int)source, count - 1);
            var sample = Mono(bytes, left, format, floating);
            if (left + 1 < count)
            {
                // Average each pair at the common 48 kHz device rate to suppress
                // high frequencies. Interpolate other rates at the sample clock.
                var blend = step == 2 ? 0.5f : (float)(source - left);
                if (blend > 0)
                {
                    sample += (Mono(bytes, left + 1, format, floating) - sample) * blend;
                }
            }
            _mix[i % _mix.Length] += sample;
        }
        return first >= Position && end <= Position + _mix.Length;
    }

    internal LiveFrame ReadFrame()
    {
        var start = Position;
        var bytes = new byte[LiveFrame.Samples * sizeof(short)];
        for (var i = 0; i < LiveFrame.Samples; i++)
        {
            var index = Position++ % _mix.Length;
            var sample = Math.Clamp(_mix[index] * 0.75f, -1f, 1f);
            BinaryPrimitives.WriteInt16LittleEndian(bytes.AsSpan(i * 2), (short)(sample * short.MaxValue));
            _mix[index] = 0;
        }
        return new LiveFrame(start, bytes);
    }

    internal static float Mono(ReadOnlySpan<byte> bytes, int frame, WaveFormat format, bool floating)
    {
        var sum = 0f;
        var width = format.BitsPerSample / 8;
        var offset = frame * format.BlockAlign;
        for (var channel = 0; channel < format.Channels; channel++, offset += width)
        {
            var data = bytes[offset..];
            sum += width switch
            {
                2 => BinaryPrimitives.ReadInt16LittleEndian(data) / 32768f,
                3 => (data[0] << 8 | data[1] << 16 | data[2] << 24) / 2147483648f,
                _ when floating => BinaryPrimitives.ReadSingleLittleEndian(data),
                _ => BinaryPrimitives.ReadInt32LittleEndian(data) / 2147483648f
            };
        }
        return float.IsFinite(sum) ? sum / format.Channels : 0;
    }
}
