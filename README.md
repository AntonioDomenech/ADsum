# ADsum

ADsum records your microphone and the audio you hear in a meeting. The Windows desktop app can show a live OpenAI transcript during the call, create a speaker transcript from the saved recording, and turn a selected transcript into meeting notes. The repository also includes a separate Python recorder and CLI.

## ADsum 4.0.0 desktop app

Download or build `ADsum-v4.0.0-windows-x64.zip`, extract it to a new location, and open **ADsum-4.0.0 → ADsum4.exe**. No separate .NET installation is needed for the Windows x64 release. The portable app uses its own process lock and stores its files in `%LOCALAPPDATA%\ADsum4`. Existing ADsum 3 installations, settings, credentials and recordings stay in their original location. There is no automatic migration.

1. Choose the input microphone and system output on **Record**. Use **Test audio** before the meeting to check both devices locally.
2. To see the words during the call, choose **Add OpenAI key → Save and enable live**. If a key is already available, turn on **Live transcription**. Check this setting before each recording. It is off by default and your choice is remembered.
3. Choose **Start recording**. ADsum displays the elapsed time, two level meters and the live waveform. When enabled, the streaming transcript updates as words arrive. Choose **Pop out** for adjustable captions over other windows, or scroll back in the transcript and choose **Jump to live** to resume auto-following.
4. Choose **Stop recording** to save. The WAV and any live draft are available in **Library**. You can make a separate speaker transcript with the local Whisper + Pyannote pipeline or either OpenAI saved recording model, then choose a transcript version to create notes.

Live transcription sends microphone and system audio to OpenAI over a secure Realtime WebSocket. Obtain the necessary permissions before recording or streaming. API usage is billed separately. The live path uses `gpt-realtime-whisper`, with 24 kHz mono PCM, incremental text updates and periodic commits. The live draft has approximate timestamps without speaker labels. If the connection drops, recording continues locally and the draft may be incomplete. No key is required for local recording.

See the [ADsum 4 user guide](docs/ADsum-4.md) for privacy, API keys, storage, local speech setup, model selection and troubleshooting. The earlier v3 guides document those releases.

### Desktop development

Use the .NET 10 SDK. On Windows, run from source with the following command.

```powershell
dotnet run --project src/ADsum.Desktop
```

Startup performs device discovery and settings I/O in parallel with window construction. Meeting discovery runs on demand in **Library**. Preview reads are cancellable and bounded. The desktop app creates MP3 files after recording and checks older files only when requested from **General**. Local speech jobs yield to an active recording. The release includes precompiled .NET assemblies and uses ZIP compression for distribution.

Build and verify a release with PowerShell.

```powershell
.\scripts\build_windows.ps1
Get-FileHash .\dist\ADsum-v4.0.0-windows-x64.zip -Algorithm SHA256
```

The build produces the ZIP and its `.sha256` file in `dist`. It validates the app version and an explicit list of allowed files. The archive includes a versioned top-level directory, the executable, local runtime setup files, the user guide and licenses. Downloaded models, credentials and meeting files are excluded.

The streaming harness works offline on .NET 10 using a simulated WebSocket peer and synthetic audio. Run the desktop audio harness on Windows with Media Foundation to check mixing, recording duration, MP3 conversion, saved versions and speaker alignment. Its `--audio-only` mode skips the Media Foundation checks.

```powershell
dotnet run --project tests/ADsum.LiveHarness -c Release
dotnet run --project tests/ADsum.Desktop.AudioHarness -c Release
dotnet run --project tests/ADsum.Desktop.AudioHarness -c Release -- --memory-minutes 90
```

The desktop executable also accepts `--list-devices`, `--smoke-test`, `--compress-recordings`, `--transcribe-meeting`, `--transcribe-file` and `--minutes-file`. Use `--result` to choose a JSON output outside the meeting directory. ADsum 4 rejects result and diagnostics paths under the earlier `%LOCALAPPDATA%\ADsum` profile. To transcribe audio from that profile, pass a copy outside it to `--transcribe-file` because that command creates a neighboring MP3. The interactive live feature is separate from these file-processing commands.

## Python recorder and CLI

- Dual-channel capture architecture with pluggable audio backends.
- Streaming-friendly recording pipeline that writes directly to disk.
- In-app meeting library for reviewing previous recordings, transcripts, and minutes.
- Storage layer backed by SQLite for recording metadata, transcripts, and notes.
- Typer-powered CLI for device discovery, recording, transcription, and note generation.

## Repository layout

```
adsum/
  cli.py                 # Command line interface entry point
  config.py              # Global configuration via environment variables
  logging.py             # Structured logging helpers
  core/
    audio/               # Audio capture abstractions and implementations
    pipeline/            # Recording orchestrator
  data/                  # Pydantic models and SQLite storage helpers
  services/
    transcription/       # Transcription provider interfaces & implementations
    notes/               # Notes generation provider interfaces & implementations
  utils/                 # Shared utilities (audio helpers, task helpers)
```

## Getting started

Install the package in editable mode:

```bash
pip install -e .
```

> **All platforms:** Ensure FFmpeg is installed and available on `PATH`, or set
`ADSUM_FFMPEG_BINARY` to the executable path.

Listing audio devices:

```bash
adsum devices
```

Launching the interactive console UI (recordings are controlled from there):

```bash
adsum ui --mic-device 2 --system-device 5 --transcription-backend openai --notes-backend openai
```

The UI launches from the terminal and lets you start, pause, resume, and stop recordings without additional CLI commands. Each channel is written to `recordings/<session-id>/raw`, a combined track is optionally rendered, and transcription/note generation can be triggered from the interface. Results are stored in `adsum.db`.

### Capturing Bluetooth audio with FFmpeg

ADsum now uses FFmpeg as the default capture engine so Bluetooth sources exposed by the operating system can be recorded reliably. When prompted for the microphone or system device provide an FFmpeg-style input specification using the pattern `<format>:<target>?option=value&...`. Examples:

```
# PulseAudio / PipeWire loopback for a Bluetooth headset
pulse:bluez_source.AA_BB_CC_DD_EE_FF.monitor?sample_rate=48000&channels=2

# Windows DirectShow capture from a Bluetooth microphone
dshow:audio=Bluetooth Headset?sample_rate=48000&channels=1

# Windows WASAPI loopback for the current system output (captures audio even when routed to Bluetooth)
wasapi:default?loopback=1

# macOS AVFoundation input index 1
avfoundation:1?channels=1
```

With WASAPI loopback you can stream the system mix while keeping Bluetooth headsets active—the mic and playback channels remain independent, mirroring tools such as Loom. When FFmpeg does not provide WASAPI support or the driver blocks the capture, ADsum falls back to an internal WASAPI loopback backend powered by the `soundcard` library, so the system output is still captured whenever Windows exposes it.

Additional FFmpeg flags can be added via query parameters. For instance `args=-thread_queue_size 2048` (parsed with shell-style quoting) or `opt_timeout=5` (expanded to `-timeout 5`).

> **Windows note:** when a WASAPI loopback device is selected, ADsum will fall back to the `sounddevice`
> (PortAudio) backend automatically whenever the installed FFmpeg build lacks WASAPI support. No extra
> configuration is required—just pick the speaker you want to capture (for example the Bluetooth output) and
> keep `loopback=1` in the device string.

Use the "Configure environment" menu entry to inspect or update any `ADSUM_` variables directly from the UI. Changes are persisted to your `.env` file for future sessions.

### Managing FFmpeg downloads

Both the console and window interfaces call an internal helper named `ensure_ffmpeg_available`
whenever FFmpeg cannot be found. If `ADSUM_FFMPEG_DOWNLOAD_URL` is set, the helper downloads a
platform-specific archive (the `{platform}` placeholder expands to `windows`, `darwin`, or
`linux`) into `<ADSUM_BASE_DIR>/cache/ffmpeg/<platform>`, extracts the binary, and records its
location in `ADSUM_FFMPEG_BINARY`. You can opt-in to this behaviour from the prompts shown after a
failed recording attempt, or configure it ahead of time via the environment menu.

Prefer to manage FFmpeg manually? Simply leave `ADSUM_FFMPEG_DOWNLOAD_URL` unset. The same prompt
lets you browse for the executable and stores the selection in your `.env` file, ensuring future
sessions keep using your preferred installation.

## Configuration

Environment variables customise behaviour via `pydantic` settings (prefix `ADSUM_`):

- `ADSUM_BASE_DIR`: root directory for recordings (default `recordings/`).
- `ADSUM_DATABASE_PATH`: SQLite database path (default `adsum.db`).
- `ADSUM_SAMPLE_RATE`: Sample rate used for capture (default `16000`).
- `ADSUM_CHANNELS`: Number of channels per capture stream (default `1`).
- `ADSUM_CHUNK_SECONDS`: Preferred chunk duration when streaming (default `1.0`).
- `ADSUM_AUDIO_BACKEND`: Audio engine to use (`ffmpeg`).
- `ADSUM_FFMPEG_BINARY`: Override FFmpeg executable path when the binary is not available on PATH.
  On Windows, ADsum also checks common installation folders such as `C:\\ffmpeg\\bin` and
  `C:\\Program Files\\FFmpeg\\bin`. If FFmpeg still cannot be found, download a build from
  [ffmpeg.org](https://ffmpeg.org/download.html) and either add its `bin` directory to `PATH` or
  point `ADSUM_FFMPEG_BINARY` directly at the `ffmpeg.exe` file. When ADsum cannot locate the
  executable during a recording attempt, both interactive interfaces now offer to download or
  browse for the correct binary and persist it to your `.env` file automatically.
- `ADSUM_FFMPEG_DOWNLOAD_URL`: Optional direct download link used by the automatic bootstrapper.
  The URL may include a `{platform}` placeholder that resolves to `windows`, `darwin`, or `linux`.
  When configured, ADsum caches the retrieved archive or binary under
  `<ADSUM_BASE_DIR>/cache/ffmpeg/<platform>` and records the resulting executable path in
  `ADSUM_FFMPEG_BINARY`. Leave this setting empty if you prefer to manage FFmpeg manually.
- `ADSUM_DEFAULT_MIC_DEVICE`: Preferred microphone device identifier remembered between sessions.
- `ADSUM_DEFAULT_SYSTEM_DEVICE`: Preferred system audio device identifier remembered between sessions.
- `ADSUM_OPENAI_TRANSCRIPTION_MODEL`: Model used by the legacy Python CLI's optional OpenAI transcription backend. The Windows desktop app stores its selected model in `%LOCALAPPDATA%\ADsum4\settings.json` and exposes the choice in the Record, Library, and General tabs.
- `ADSUM_OPENAI_NOTES_MODEL`: Model used for OpenAI meeting minutes. Defaults to `gpt-5.5`; use `gpt-5.4-mini` for lower-cost long-meeting notes.
- `ADSUM_OPENAI_MINUTES_MODEL`: Alias for `ADSUM_OPENAI_NOTES_MODEL`.
- `ADSUM_OPENAI_API_KEY`: Optional API key forwarded to the OpenAI client (falls back to `OPENAI_API_KEY`).
- `ADSUM_OPENAI_MAX_UPLOAD_BYTES`: Maximum payload size used by the legacy Python CLI's optional OpenAI transcription backend.

### Choosing a transcription backend

The Windows desktop offers three saved recording models. Live transcription uses a separate Realtime session.

- `local-whisper-pyannote`: private local transcription with whole-meeting speaker labels; this remains the default.
- `gpt-4o-transcribe-diarize`: OpenAI cloud transcription with speaker labels; reusable terms are not supported by this endpoint.
- `gpt-transcribe`: two parallel OpenAI requests; GPT Transcribe supplies authoritative term-guided wording and GPT-4o Transcribe Diarize supplies speaker labels and timestamps.

The command-line equivalents create or reuse the compressed MP3 first. Use a meeting folder in the ADsum 4 library with the second command.

```powershell
.\ADsum4.exe --transcribe-file "C:\path\meeting.wav" --model gpt-transcribe --result "$env:TEMP\adsum4-transcription.json"
.\ADsum4.exe --transcribe-meeting "C:\path\meeting-folder" --model local-whisper-pyannote --result "$env:TEMP\adsum4-meeting-transcription.json"
.\ADsum4.exe --compress-recordings --result "$env:TEMP\adsum4-compression.json"
```

The legacy Python CLI separately ships with multiple transcription providers and defaults to a lightweight `dummy` backend that returns placeholder text so automated tests can run offline. When using that CLI, explicitly select a real provider:

- **CLI** – pass `--transcription-backend openai` (or your preferred backend) to `adsum record` or `adsum ui` commands.

If either the Python CLI or Windows desktop uses an OpenAI provider, make sure an API key is available. The Windows app encrypts a key saved through General with Windows DPAPI. The build excludes credentials. The local desktop choice instead uses the separately installed private speech runtime described above.

## Development

Run the unit test suite:

```bash
pytest
```

The dummy services ensure tests do not require external APIs or audio hardware.

## License

Apache 2.0

