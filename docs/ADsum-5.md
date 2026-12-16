# ADsum 5.0.0 for Windows

**Preview release.** Extract the whole ZIP into a new folder. Open **ADsum-5.0.0** and run **ADsum5.exe**. Keep the files together. This unsigned Windows x64 build includes the .NET runtime. You can keep [ADsum 4.1.0](https://github.com/AntonioDomenech/ADsum/releases/tag/v4.1.0) installed and running.

## Try it safely

1. Wait until your current call and recording finish. Leave **Live transcription** off. On **Record**, choose the microphone and the output where you hear the call.
2. Select **Test audio**. It plays a tone and records six seconds locally. Speak and check both meters. Check Windows microphone permissions and sound settings if a device is missing. Choose **Refresh** after reconnecting a headset.
3. Enter an optional meeting title. Choose **Start recording**, make a short test, then **Stop recording**. Wait for saving to finish. Play the result and check that you can hear both sides before relying on it for a meeting.
4. Open **Library**. The first list is for new recordings. Switch to **ADsum 4.1 · read-only** to browse the earlier library in place. Check a meeting, its transcript versions and personal notes. Return to **ADsum 5** to work on new recordings.

ADsum 5 uses `%LOCALAPPDATA%\ADsum5`. The earlier profile stays under `%LOCALAPPDATA%\ADsum`. Opening the earlier library leaves its files in place. Edits, deletion, compression and cloud processing are disabled there. A file opened in another program can still be changed by that program. To go back, finish saving and close ADsum 5. Open ADsum 4.1 as usual. Keep both data folders. They are independent.

**Keep Windows awake during a recording.** Minimizing ADsum is fine. If Windows sleeps, speech during sleep cannot be recovered. ADsum detects long pauses, skips the missing time and warns you in the recording view and Library. Check both meters when you return. If a device stopped, save what you have, reconnect it and start a new recording.

## Notes, screenshots and review

- **Save note** keeps a note with its recording time. An unfinished draft is saved locally. Use the screenshot control to select a region, or press **Esc** to cancel. Check that the selected area is safe to keep.
- **Attach** copies a supported document or image into this meeting. Removing the original later leaves that copy in place. Only open files you trust. Use **Add personal notes** in Library to continue writing.
- Search meetings by title or date. Pick a transcript version. Use **Ctrl+F**, **Enter** or **F3** to find words throughout the selected transcript. **Shift+F3** moves back. Select a timestamp to play from that point. Turn times are estimates. Switch to **Text** for the full text view. A separate external player must be stopped separately.
- New recordings keep the WAV, a smaller MP3 and any live draft. Rerunning the same model keeps earlier transcript files. **Create minutes** sends the selected transcript text to OpenAI and saves a separate file. Earlier minutes stay in the folder. Check names, decisions and figures before sharing.
- The trash button previews which files will move to the Windows Recycle Bin. Review the selection and any matching exported copies before confirming. Cloud services may also sync deletions. Keep independent backups. **General → Check library** looks for missing MP3s in the v5 library on demand.

## Optional live captions

Obtain permission to record and send audio to OpenAI. [API charges](https://openai.com/api/pricing/) apply separately from ChatGPT. No key is required to record locally.

1. Choose **Add OpenAI key** and **Save and enable live**, or save a key in **General**. **Copy saved key from 4.1** is optional and leaves streaming off. If a key is available, check **Live transcription** before recording. This switch starts off and remembers your choice between meetings.
2. In **General**, select **GPT Live Transcribe** (default) or **GPT Realtime Whisper**. The default **Fast** setting balances responsiveness and accuracy. Try **Fastest** for earlier words or **Balanced** for more context.
3. When enabled, recording streams a combined microphone and system audio feed via the [Realtime API](https://developers.openai.com/api/docs/guides/realtime-transcription/). Text can change as a passage finishes. Scroll back, then use **Jump to live**. Select **Pop out** for resizable, always-on-top captions. Closing captions leaves recording and streaming active. People viewing your shared screen may see them.
4. If the connection drops, local recording continues. ADsum retries temporary failures, buffers up to about 12 seconds and renews long sessions around 50 minutes. At Stop it briefly waits for final words. Any received text is saved as a separate draft. Check partial drafts against the audio. The live text combines voices and has approximate timestamps.

Saved keys use Windows Data Protection for your Windows account. **General → Remove** clears the key in this profile and turns live off. A key from an environment variable or local `.env` file can still be available. Remove it separately if needed. Meeting files themselves are ordinary local files.

## Label speakers after recording

Choose a saved recording model and **Transcribe**. Selecting a model sets the default for later recordings. Anonymous speaker labels are estimates. Similar voices, simultaneous speech and boundaries between long audio chunks can cause mistakes. If the words disagree with the speaker timeline, ADsum can keep the two results separate.

| Model | What happens | Spelling terms |
| --- | --- | --- |
| Local Whisper + Pyannote | Processes speech and speakers on this PC | Yes |
| OpenAI GPT-4o Transcribe Diarize | Uploads audio for speech and speakers together | No |
| OpenAI GPT Transcribe + Diarization | Uploads audio for two paid passes | Yes |
| GPT Transcribe + local speakers | Runs local speech and speaker analysis first, then uploads audio for wording | Yes |

[OpenAI plans to retire the cloud speaker model on 26 February 2027](https://developers.openai.com/api/docs/deprecations/). This affects both fully cloud options. Local and hybrid speaker analysis use Pyannote.

**General → Load from 4.1** previews combined spelling terms. Review before choosing **Save settings**. Supported cloud modes send those terms with audio. Long uploads can be split into parts. Cloud modes can also use OpenAI to title an unnamed meeting. For an entirely local session, leave live off, choose the local model, skip cloud minutes and keep files out of synced folders.

## Optional local speech setup

A compatible ADsum 4.1 speech installation can be reused for inference without copying models. Check it first in PowerShell from the extracted folder.

```powershell
.\setup_moss_runtime.ps1 -Doctor -RequireDiarization
```

If a new installation is needed, use a compatible NVIDIA CUDA system and allow space for Python, dependencies and models. Review and accept the [Community-1 terms](https://huggingface.co/pyannote/speaker-diarization-community-1) and create a [read-only token](https://huggingface.co/settings/tokens). The setup prompts privately and installs under `%LOCALAPPDATA%\ADsum5\MossRuntime`.

```powershell
.\setup_moss_runtime.ps1 -InstallDiarization -IAcceptPyannoteCommunity1Terms -PromptForHuggingFaceToken
.\setup_moss_runtime.ps1 -Doctor -RequireDiarization
```

Local processing yields to active ADsum 5 recordings. The [optional copy script](transcript-sync.md) can copy sensitive notes, drafts, screenshots and transcripts to another location. It is never started by the app. Attachments require a separate opt-in.
