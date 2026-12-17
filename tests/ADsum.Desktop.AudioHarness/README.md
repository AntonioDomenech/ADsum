# Streaming audio compatibility harness

For 5.2.2, run `dotnet run --project tests/ADsum.Desktop.AudioHarness -c Release -- --titles`. The offline checks cover long and partial drafts, title quality, timeouts, missing keys, file collisions, capitalization and reload. The WPF suite also runs Stop with live captions alone and with a full transcript. Use `ADSUM_TEST_SPEAKERS=1` to include the audio-only title path and verify that sample sharing requires a separate opt-in.

The 5.2.1 tests check Pause, Resume, a failed device restart, delayed packets, Stop during a break and the shared live timeline. Run `dotnet run --project tests/ADsum.Desktop.AudioHarness -c Release -- --render dist/preview` for the offscreen Windows checks. Synthetic recordings and simulated OpenAI responses exercise both automatic passes, a separate live draft, another model and the off switch.

The 5.2 tests cover the Windows default changing between launch and recording, a connected headset that Windows leaves unselected, switching to HDMI, a missing default, Bluetooth readiness and a manual override. The 5.1 tests use synthetic audio to switch both endpoints during one recording. They check a change of format, stale callbacks, unsuccessful opens, returning devices, cancellation during a switch, continuous live audio and a single saved WAV. Run `dotnet run --project tests/ADsum.Desktop.AudioHarness -c Release -- --routes` to run these checks and local draft-labeling tests without physical audio devices or a cloud connection.

Use `--check-windows-output` separately to briefly open the current Windows loopback and compare its ID with the Windows default. This check discards samples, leaves the microphone closed and plays no sound.

Set `ADSUM_TEST_SPEAKERS=1` for the optional offscreen render test on a machine with the local Python runtime. This exercises the Record and Library actions using the mock speaker worker and a temporary recording.

The speaker tests cover timed captions, 5.0 drafts, mixed and overlapping voices, unchanged words, partial warnings and saved revisions. The Python worker tests fail if speaker-only processing attempts to use speech recognition or a transcription checkpoint.

Run `dotnet run --project tests/ADsum.Desktop.AudioHarness/ADsum.Desktop.AudioHarness.csproj -c Release -- --deletion`
for isolated deletion checks covering individual artifact categories, local-only and
exported copies, whole meetings, neighbouring meetings, path and junction guards,
preflight revalidation, cancellation, and error reporting. These use a temporary
test trash folder and never touch the recording library. `--recycle-bin` separately
moves one disposable test folder to the actual Windows Recycle Bin.
`--deletion-ui` checks the WPF choices, preview, cancellation, and disabled states
without showing a window or accessing real meeting files.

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

Run only the OpenAI transcription regression checks with the following command.

```powershell
dotnet run --project tests/ADsum.Desktop.AudioHarness/ADsum.Desktop.AudioHarness.csproj -c Release -- --openai
```

These checks use a fake HTTP handler and require no API key or network calls.
They cover silent leading and trailing parts, original recording timestamps,
GPT Transcribe wording, missing speaker annotations, all-silent recordings,
the direct diarization model, local speaker alignment, authentication failures and bounded connection
retries that preserve the other completed pass.

The [offline Realtime harness](../ADsum.LiveHarness) runs separately on .NET
10. It exercises the same streaming and draft code as the app using synthetic
audio and in-process WebSocket peers. It requires no microphone, key or network
access after package restore.

```powershell
dotnet run --project tests/ADsum.LiveHarness -c Release
```

## Visual and playback checks on Windows

Run these commands from the repository root using a new output directory.

```powershell
dotnet run --project tests/ADsum.Desktop.AudioHarness -c Release -- --render .\artifacts\visual
dotnet run --project tests/ADsum.Desktop.AudioHarness -c Release -- --render-playback .\artifacts\playback
```

The visual fixture renders WPF controls off screen using synthetic data. It covers both window sizes, protected earlier meetings, long transcript search, notes, attachments, captions and the deletion dialog. The playback run also opens an audio output and uses a silent fixture to check seeking and cleanup. The generated images illustrate test states. They do not capture a real desktop.

Both harnesses simulate a four-hour pause. The desktop check verifies the exact WAV samples on either side, preserves an ordinary quiet period and checks the warning in the library. The live check verifies the frames before and after the pause and the partial draft flag.

To exercise long sessions in real elapsed time, use the offline Realtime harness. Keep Windows awake. If the test process stalls for five seconds, the run fails instead of sending a burst of synthetic input.

```powershell
dotnet run --project tests/ADsum.LiveHarness -c Release -- --soak-minutes 90
```
