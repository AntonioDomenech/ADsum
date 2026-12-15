# Streaming audio compatibility harness

Run `dotnet run --project tests/ADsum.Desktop.AudioHarness/ADsum.Desktop.AudioHarness.csproj -c Release -- --deletion`
for isolated deletion checks: individual artifact categories, local-only and
exported copies, whole meetings, neighbouring meetings, path and junction guards,
preflight revalidation, cancellation, and error reporting. These use a temporary
test trash folder and never touch the recording library. `--recycle-bin` separately
moves one disposable test folder to the actual Windows Recycle Bin.
`--deletion-ui` checks the WPF choices, preview, cancellation, and disabled states
without showing a window or accessing real meeting files.

Run the focused compatibility check from the repository root:

```powershell
dotnet run --project tests/ADsum.Desktop.AudioHarness/ADsum.Desktop.AudioHarness.csproj -c Release
```

The harness generates short deterministic PCM and IEEE-float device recordings,
runs the pre-streaming reference algorithm and `MeetingRecorder.MixWaveFiles`, and
requires the two output WAV files to be byte-for-byte identical. It also requires
the duration, peak, and RMS metrics to match exactly and checks that successful
mixing leaves no temporary files behind.

Run a duration-scaled memory check with:

```powershell
dotnet run --project tests/ADsum.Desktop.AudioHarness/ADsum.Desktop.AudioHarness.csproj -c Release -- --memory-minutes 60
```

This creates a sparse silent WAV of the requested duration, mixes and measures
it, verifies the output duration and silence, and reports the observed private
memory baseline and peak. The fixture is deleted afterward.

Run only the OpenAI transcription regression checks with:

```powershell
dotnet run --project tests/ADsum.Desktop.AudioHarness/ADsum.Desktop.AudioHarness.csproj -c Release -- --openai
```

These checks use a fake HTTP handler and require no API key or network calls.
They cover silent leading and trailing parts, original recording timestamps,
GPT Transcribe wording, missing speaker annotations, all-silent recordings,
the direct diarization model, authentication failures, and bounded connection
retries that preserve the other completed pass.
