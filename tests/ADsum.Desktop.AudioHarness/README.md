# Streaming audio compatibility harness

Run the compatibility check on Windows with .NET 10, Media Foundation and
the local Python runtime. Run this command from the repository root.

```powershell
dotnet run --project tests/ADsum.Desktop.AudioHarness/ADsum.Desktop.AudioHarness.csproj -c Release
```

The harness generates short deterministic PCM and IEEE-float device recordings,
runs the pre-streaming reference algorithm and `MeetingRecorder.MixWaveFiles`, and
requires the two output WAV files to be byte-for-byte identical. It also requires
the duration, peak, and RMS measured during mixing to match separate reference
measurements of both channels and the final recording. It checks for temporary
files, reads a 90-minute WAV header and tests speaker alignment.

The default run also checks MP3 creation and reuse, the local worker with mock
inference and multiple saved transcript versions. To skip this group on a
Windows host without those dependencies, use the following command.

```powershell
dotnet run --project tests/ADsum.Desktop.AudioHarness -c Release -- --audio-only
```

Use the following command for a duration-scaled memory check.

```powershell
dotnet run --project tests/ADsum.Desktop.AudioHarness/ADsum.Desktop.AudioHarness.csproj -c Release -- --memory-minutes 60
```

This creates a sparse silent WAV of the requested duration, mixes and measures
it, verifies the output duration and silence, and reports the observed private
memory baseline and peak. The fixture is deleted afterward.

The [offline Realtime harness](../ADsum.LiveHarness) runs separately on .NET
10. It exercises the same streaming and draft code as the app using synthetic
audio and in-process WebSocket peers. It requires no microphone, key or network
access after package restore.

```powershell
dotnet run --project tests/ADsum.LiveHarness -c Release
```
