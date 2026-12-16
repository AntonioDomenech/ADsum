using System.IO;
using System.Runtime.InteropServices;
using NAudio.Dsp;
using NAudio.Wave;

namespace ADsum.Desktop.Services;

/// <summary>
/// A new endpoint can have a different sample rate, channel count and encoding.
/// Each capture has its own resampling state. The recording keeps the same two
/// WAV writers and time base, even across a Bluetooth profile change.
/// </summary>
internal sealed class CapturePcm
{
    internal const int Rate = 48_000;
    internal static WaveFormat Format => WaveFormat.CreateIeeeFloatWaveFormat(Rate, 1);
    private readonly WaveFormat _source;
    private readonly bool _floating;
    private readonly WdlResampler? _resampler;
    private float[] _samples = [];
    private byte[] _pcm = [];

    internal CapturePcm(WaveFormat source)
    {
        _source = source.AsStandardWaveFormat();
        _floating = _source.Encoding == WaveFormatEncoding.IeeeFloat;
        if (_source.SampleRate <= 0 || _source.Channels <= 0 ||
            _source.BlockAlign != _source.Channels * (_source.BitsPerSample / 8) ||
            (_floating ? _source.BitsPerSample != 32 :
             _source.Encoding != WaveFormatEncoding.Pcm || _source.BitsPerSample is not (16 or 24 or 32)))
            throw new InvalidDataException("This audio format is not supported. Choose another device.");

        if (_source.SampleRate == Rate) return;
        _resampler = new WdlResampler();
        _resampler.SetMode(true, 2, false);
        _resampler.SetFeedMode(true);
        _resampler.SetRates(_source.SampleRate, Rate);
    }

    // The returned buffer is reused on the next callback. Consume it synchronously.
    internal (byte[] Bytes, int Count) Convert(byte[] bytes, int count)
    {
        if (count < 0 || count > bytes.Length || count % _source.BlockAlign != 0)
            throw new InvalidDataException("Audio device supplied an incomplete sample.");
        if (count == 0) return (bytes, 0);
        if (_resampler is null && _floating && _source.Channels == 1) return (bytes, count);

        var frames = count / _source.BlockAlign;
        var capacity = _resampler is null ? frames :
            checked((int)Math.Ceiling((double)frames * Rate / _source.SampleRate) + 32);
        if (_samples.Length < capacity) _samples = new float[capacity];
        var input = _samples;
        var offset = 0;
        if (_resampler is not null &&
            _resampler.ResamplePrepare(frames, 1, out input, out offset) != frames)
            throw new InvalidDataException("Could not buffer the complete audio packet.");
        for (var i = 0; i < frames; ++i)
            input[offset + i] = LivePcmMixer.Mono(bytes, i, _source, _floating);
        var written = _resampler?.ResampleOut(_samples, 0, frames, capacity, 1) ?? frames;
        var outputBytes = written * sizeof(float);
        if (_pcm.Length < outputBytes) _pcm = new byte[capacity * sizeof(float)];
        MemoryMarshal.AsBytes(_samples.AsSpan(0, written)).CopyTo(_pcm);
        return (_pcm, outputBytes);
    }
}