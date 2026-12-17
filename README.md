# ADsum

ADsum records your microphone and the sound you hear on Windows. You can follow live captions, keep timestamped notes, review speakers alongside the audio and create meeting minutes. The repository also contains a separate Python recorder and CLI.

## ADsum 5.2.2 for Windows

[Download for Windows x64](https://github.com/AntonioDomenech/ADsum/releases/download/v5.2.2/ADsum-v5.2.2-windows-x64.zip) · [SHA-256](https://github.com/AntonioDomenech/ADsum/releases/download/v5.2.2/ADsum-v5.2.2-windows-x64.zip.sha256) · [Previous stable release (5.2.1)](https://github.com/AntonioDomenech/ADsum/releases/tag/v5.2.1)

**New in 5.2.2** · Leave **Meeting title** blank for an automatic title after Stop. ADsum looks for a specific name and a recognizable detail, such as **Northwind invoice import errors**. A title you type always wins. The Library keeps acronyms and shows up to two lines per title.

**Pause** stops both audio sources and freezes the timer. **Resume** continues the same recording without the break. **Stop recording** finishes the meeting, even while paused.

**Transcribe on stop** is on by default. Check the model beside the switch before recording. New profiles use **OpenAI GPT Transcribe + Diarization**. It sends audio to OpenAI for two paid passes, one for words and one for speaker labels. Upgrades keep a previously selected model. Choose another model here or in **General** to use it automatically for future recordings. Turn the switch off to skip the full transcript. Automatic titles still work. **Test audio** always stays local.

**System audio → Automatic (follow Windows)** checks your Windows output when you start recording and follows changes during the meeting. You can connect headphones after opening ADsum or switch to speakers while the headphones stay connected.

**New in 5.1** · Switch from a headset to the laptop and back during one recording. Add speaker labels locally to live text without another transcription.

Extract the ZIP into a new location. Open **ADsum-5.2.2 → ADsum5.exe**. The Windows x64 runtime is included. This unsigned release uses the ADsum 5 profile at `%LOCALAPPDATA%\ADsum5`. Let any previous 5.x version finish saving, then close it before starting 5.2.2. Your 5.x settings and recordings carry over. The 4.1 profile stays separate.

Use `ADsum5.exe --start-minimized` to reopen the recorder in the taskbar without interrupting other work.

1. On **Record**, leave system audio on **Automatic (follow Windows)**. Select the headset microphone if you want ADsum to return to it after a disconnect. Run **Test audio** before a call. Leave live off for a local test.
2. Select **Start recording**. Add personal notes, screenshots or attachments. If live transcription is enabled, choose **Pop out** for adjustable captions.
3. **Stop recording** saves a WAV and any live draft. ADsum makes an MP3 in the background. Automatic transcription creates a separate transcript, even if live captions were on. To label just the draft locally, turn off **Transcribe on stop**, then choose **Use live transcript → Diarize only** after saving. Search with **Ctrl+F**, play from a timestamp or generate minutes.
4. Open **Library → ADsum 4.1 · read-only** to review earlier meetings in place. **General** can load spelling terms for review or copy a saved key on request. No original audio is migrated.

If your meeting app sends sound to a different device from the Windows default, select that device in ADsum for this meeting. Automatic mode returns after recording. The microphone can switch to a backup and reconnect independently. Watch both meters. A switch may leave a short gap in the recording and live captions.

Minimizing is fine. Keep Windows awake while recording. Windows sleep or a disconnected device can leave gaps. If you see an interruption warning, check the two meters and play the saved file.

### Privacy and transcription

**Automatic titles** use spoken text from the live draft or cloud transcript. Without a usable draft, installed local Whisper can read up to 90 seconds across the recording. **General → OpenAI titles from local clips** lets ADsum send just those words for a title, including when both transcription switches are off. This setting defaults to off. The title request never uploads audio. OpenAI charges separately for text generation. See [how titles work](docs/ADsum-5.md#automatic-titles).

Recording and local Whisper + Pyannote work without an OpenAI key. A compatible 4.1 speech runtime can be reused. For an entirely local session, turn off live transcription and **General → OpenAI titles from local clips**. Use the local model or turn off **Transcribe on stop**. Skip cloud minutes and use a local storage location.

**Live transcription** is off initially. It remembers your choice. When enabled it streams both audio sources to OpenAI using [Realtime transcription](https://developers.openai.com/api/docs/guides/realtime-transcription/) with `gpt-live-transcribe` or `gpt-realtime-whisper`. Obtain permission before recording or uploading. API charges apply. The 24 kHz mono PCM feed has a bounded queue. If the connection drops, recording continues and received text is saved separately as a partial draft. Live timestamps are approximate. Speaker labels are estimated after recording.

Both legacy cloud speaker options are available. [OpenAI has announced retirement](https://developers.openai.com/api/docs/deprecations/) of `gpt-4o-transcribe-diarize` on 26 February 2027. The **GPT Transcribe + local speakers** option uses local speaker analysis before sending audio and any spelling terms to OpenAI for wording. **Create minutes** sends the selected transcript text. Cloud naming may use transcript text for an untitled meeting.

See the [ADsum 5 guide](docs/ADsum-5.md) for keys, models, storage and troubleshooting. The [optional copy script](docs/transcript-sync.md) can mirror sensitive files. It is never run automatically. The guides for v2, v3 and v4 describe historical versions.

### Desktop development

Use the .NET 10 SDK. On Windows, run from source with the following command.

```powershell
dotnet run --project src/ADsum.Desktop
```

Startup performs device discovery and settings I/O in parallel with window construction. Meeting discovery runs on demand in **Library**. Transcript reads are cancellable. Long text is displayed in pages or a virtualized turn list. The desktop app creates MP3 files after recording and checks older files only when requested from **General**. Local speech jobs yield to an active recording. The release includes precompiled .NET assemblies and uses ZIP compression for distribution.

Build and verify a release with PowerShell.

```powershell
.\scripts\build_windows.ps1
Get-FileHash .\dist\ADsum-v5.2.2-windows-x64.zip -Algorithm SHA256
```

The build produces the ZIP and its `.sha256` file in `dist`. It validates the app version and an explicit list of allowed files. The archive includes a versioned top-level directory, the executable, local runtime setup files, the user guide, copy script and licenses. Downloaded models, credentials and meeting files are excluded.

The streaming harness works offline on .NET 10 using a simulated WebSocket peer and synthetic audio. Run the desktop audio harness on Windows with Media Foundation to check mixing, recording duration, MP3 conversion, saved versions and speaker alignment. Its `--audio-only` mode skips the Media Foundation checks.

```powershell
dotnet run --project tests/ADsum.LiveHarness -c Release
dotnet run --project tests/ADsum.Desktop.AudioHarness -c Release
dotnet run --project tests/ADsum.Desktop.AudioHarness -c Release -- --render .\dist\ui-checks
dotnet run --project tests/ADsum.Desktop.AudioHarness -c Release -- --memory-minutes 90
```

The desktop executable also accepts `--list-devices`, `--smoke-test`, `--compress-recordings`, `--transcribe-meeting`, `--transcribe-file` and `--minutes-file`. Use `--result` to choose a separate JSON output outside the recording library. ADsum 5 rejects result and diagnostics paths in the earlier ADsum and ADsum4 profiles. To transcribe audio from that profile, pass a copy outside it to `--transcribe-file` because that command prepares audio alongside the source. It reads a valid standalone MP3 directly. Other standalone audio files get a content-specific MP3 to prevent a same-length file in the same folder from using the wrong recording. The interactive live feature is separate from these file-processing commands.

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
- `ADSUM_OPENAI_TRANSCRIPTION_MODEL`: Model used by the legacy Python CLI's optional OpenAI transcription backend. The Windows desktop app stores its selected model in `%LOCALAPPDATA%\ADsum5\settings.json` and exposes the choice in the Record, Library, and General tabs.
- `ADSUM_OPENAI_TITLE_MODEL` selects the Windows title model. It falls back to a configured notes model, then `gpt-5.4-mini`.
- `ADSUM_OPENAI_NOTES_MODEL` selects the OpenAI meeting minutes model. It defaults to `gpt-5.5`. Use `gpt-5.4-mini` for lower-cost long-meeting notes.
- `ADSUM_OPENAI_MINUTES_MODEL`: Alias for `ADSUM_OPENAI_NOTES_MODEL`.
- `ADSUM_OPENAI_API_KEY`: Optional API key forwarded to the OpenAI client (falls back to `OPENAI_API_KEY`).
- `ADSUM_OPENAI_MAX_UPLOAD_BYTES`: Maximum payload size used by the legacy Python CLI's optional OpenAI transcription backend.

### Choosing a transcription backend

The Windows desktop offers four saved recording models. Live transcription uses a separate Realtime session.

- `local-whisper-pyannote` is the local option. Whisper transcribes the audio and Pyannote estimates speaker labels on this PC.
- `gpt-4o-transcribe-diarize` uploads audio for words, speakers and timestamps in one pass. This endpoint does not accept spelling terms.
- `gpt-transcribe` sends audio to two OpenAI endpoints. GPT Transcribe uses spelling terms for wording and GPT-4o Transcribe Diarize estimates speakers and timestamps.
- `hybrid-local-speakers` runs local speech and speaker analysis before sending audio and spelling terms to GPT Transcribe.

You can use `ADSUM_LOCAL_TOPIC_ONLY=1` to disable OpenAI naming for untitled meetings.

The command-line equivalents create or reuse an MP3 first. The first example sends audio and spelling terms to OpenAI. Use a meeting folder in the ADsum 5 library with the second command.

```powershell
.\ADsum5.exe --transcribe-file "C:\path\meeting.wav" --model gpt-transcribe --result "$env:TEMP\adsum5-transcription.json"
.\ADsum5.exe --transcribe-meeting "C:\path\meeting-folder" --model local-whisper-pyannote --result "$env:TEMP\adsum5-meeting-transcription.json"
.\ADsum5.exe --compress-recordings --result "$env:TEMP\adsum5-compression.json"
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
