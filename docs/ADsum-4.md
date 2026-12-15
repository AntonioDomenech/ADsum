# ADsum 4.0.0 for Windows

Extract the entire ZIP into a new location. Open the **ADsum-4.0.0** folder and run **ADsum4.exe**. The download includes the .NET runtime for Windows x64. Keep the files together. This portable build is unsigned.

You can leave ADsum 3 installed and running. ADsum 4 has its own process lock, settings, library and optional local speech runtime. It starts with an empty library and leaves earlier recordings and keys in place. To keep an existing recording undisturbed, wait until it finishes before testing the microphone or playing ADsum's test tone.

## Record your first meeting

1. On **Record**, select your microphone and the system output where you hear the call. A title is optional.
2. Before a call, **Test audio** plays a tone and records six seconds locally. Speak and check that both meters move. The test never streams to OpenAI.
3. For a live transcript, follow the steps below before starting. You can also record with live transcription off.
4. Choose **Start recording**. The timer, waveform and two meters follow the recording. Choose **Stop recording** to save. Keep the app open while it finishes saving.

Windows must allow microphone access for desktop apps. If a device is missing, check **Settings → Privacy & security → Microphone** and **System → Sound**, then choose **Refresh** in ADsum.

## Follow the conversation live

Get permission to record and to send the meeting audio to OpenAI. Your organization may have additional requirements. [OpenAI API charges](https://openai.com/api/pricing/) apply separately from a ChatGPT subscription.

1. Choose **Add OpenAI key** on the Record screen. Paste your [API key](https://platform.openai.com/api-keys) into ADsum and choose **Save and enable live**. If ADsum already detects a key, turn on **Live transcription**. A key with Realtime access and available API billing is required.
2. Confirm that the live panel says **Ready**. Check the switch before each meeting. ADsum remembers the setting until you turn it off. You can change it between meetings.
3. Start recording. ADsum sends a mono mix of the microphone and system output to the [OpenAI Realtime API](https://developers.openai.com/api/docs/guides/realtime-transcription/) using `gpt-realtime-whisper`. Text appears while you speak and can change as a passage is finalized. Times are approximate. **Copy** copies the current draft. Scroll back to read earlier text and choose **Jump to live** to resume following.
4. Choose **Pop out** for a small, always-on-top captions window. Drag the header to move it, resize from the edges or use **A−** and **A+** for text size. You can minimize the main window. **Show recorder** brings it back. Closing just the captions leaves recording running. Captions are visible to anyone who can see your shared desktop.
5. Stop recording. If any text arrived, ADsum saves it as **OpenAI live draft** alongside the audio. The live draft has no speaker labels. Review it before using it as meeting minutes.

If the connection drops, local recording continues. ADsum retries temporary failures, buffers up to about 12 seconds of audio, and marks interrupted drafts as partial. Longer meetings renew the connection at a passage boundary after 50 minutes. At Stop, ADsum sends any remaining buffered frames and waits briefly for the last words. A separate upload of the saved recording requires you to choose a cloud model and click **Transcribe**.

**General → Remove** deletes the key stored by this copy and switches live transcription off. ADsum encrypts a saved key for the current Windows user with Windows Data Protection. It can also read `ADSUM_OPENAI_API_KEY` or `OPENAI_API_KEY` from your environment or a local `.env` file. Remove those separately if needed. Keep keys private.

## Find a meeting or create a speaker transcript

Open **Library** and search by title or date. The play button opens the original audio with your default player. The folder button opens the meeting files. Choose a saved transcript version to read it, open its Markdown file or create notes. The on-screen preview is limited for long documents. The underlying file is complete.

For a separate transcript with speaker labels, select a model under **Speaker transcript** and choose **Transcribe**. Selecting a model saves it as your default for completed recordings. This setting is independent of the live switch.

| Saved recording model | Processing | Spelling terms |
| --- | --- | --- |
| Local Whisper + Pyannote | Speech recognition and speaker labeling on this PC. Requires separate setup below. | Yes |
| OpenAI GPT-4o Transcribe Diarize | Sends the MP3 to OpenAI for words and speakers in one pass. | No |
| OpenAI GPT Transcribe + Diarization | Sends the MP3 to OpenAI twice for wording and speaker labels. Both passes incur charges. | Yes |

**General** accepts up to 100 spelling terms, one per line, for supported saved recording models. The live draft stays separate. Repeating the same saved recording model replaces its previous version.

**Create notes** sends the selected transcript to OpenAI and saves a Markdown notes file. The default notes model is `gpt-5.5`. Override it with `ADSUM_OPENAI_NOTES_MODEL`. When creating a cloud speaker transcript for an unnamed meeting, ADsum can also use an excerpt to suggest a title. Set `ADSUM_LOCAL_TOPIC_ONLY=1` or supply a meeting title to avoid that request. ADsum names live drafts and local speaker transcripts on this computer.

## Where files go

Press Windows+R and enter `%LOCALAPPDATA%\ADsum4\Recordings`, or use **General → Open folder**. Each meeting has a timestamped folder with the original mixed WAV. ADsum also creates a smaller `recording-compressed.mp3` for saved recording models. **General → Check library** retries missing or invalid MP3 files in the ADsum 4 library. If the Windows media encoder is unavailable, the original WAV and live draft remain usable. Windows N editions may require the Media Feature Pack.

Live drafts are saved as `transcription-live-draft.md`. A separate file is kept for each saved recording model, plus a notes file when requested. Recordings, transcripts and notes are ordinary local files. Protect access to that folder.

## Optional local speaker transcription

Live transcription and the OpenAI saved recording models work without Python or local speech models. For local Whisper and Community-1, use a compatible NVIDIA CUDA system and allow at least 8 GB of free disk space. The installation uses `%LOCALAPPDATA%\ADsum4\MossRuntime` and downloads separate model files.

Review and accept the [Community-1 terms](https://huggingface.co/pyannote/speaker-diarization-community-1) on Hugging Face, then create a [read-only token](https://huggingface.co/settings/tokens). From PowerShell in the extracted folder, run the following setup and diagnostic commands. The token prompt is masked.

```powershell
.\setup_moss_runtime.ps1 -InstallDiarization -IAcceptPyannoteCommunity1Terms -PromptForHuggingFaceToken
.\setup_moss_runtime.ps1 -Doctor -RequireDiarization
```

Local speech processing yields to active recordings. For a fully local meeting, leave live transcription off, choose the local model and skip OpenAI notes.
