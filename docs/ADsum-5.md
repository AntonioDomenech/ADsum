# ADsum 5.2.2 for Windows

**Stable release.** Extract the whole ZIP into a new folder. Open **ADsum-5.2.2** and run **ADsum5.exe**. Keep the files together. This unsigned Windows x64 build includes the .NET runtime. You can keep [ADsum 4.1.0](https://github.com/AntonioDomenech/ADsum/releases/tag/v4.1.0) installed and running.

**New in 5.2.2** · Leave **Meeting title** blank for an automatic title after Stop. ADsum looks for a specific name and a recognizable detail, such as **Northwind invoice import errors**. A title you type always wins. The Library keeps acronyms and shows up to two lines per title.

**Pause** stops both audio sources and freezes the timer. **Resume** continues the same recording without the break. **Stop recording** finishes the meeting, even while paused.

**Transcribe on stop** is on by default. Check the model beside the switch before recording. New profiles use **OpenAI GPT Transcribe + Diarization**. It sends audio to OpenAI for two paid passes, one for words and one for speaker labels. Upgrades keep a previously selected model. Choose another model here or in **General** to use it automatically for future recordings. Turn the switch off to skip the full transcript. Automatic titles still work. **Test audio** always stays local.

**System audio → Automatic (follow Windows)** checks your Windows output when recording starts and follows changes during the meeting. You can change the output in Windows even when several devices stay connected.

**Updating from 5.x** · Stop and save your meeting, wait for background work to finish and close the old app. Open the new executable and update any shortcuts. All 5.x versions use the same local profile. Your selected live setting, spelling terms, key and meeting library carry over. New speaker copies can appear as legacy transcripts if you open them in 5.0.

## Automatic titles

Leave the title blank and press **Stop recording**. ADsum saves the audio and any live draft first. You can start another recording while ADsum names the last one. A name you type skips the title request. **Pause** and **Test audio** never request titles.

- **With a live draft**, ADsum sends excerpts of the spoken words to OpenAI. It samples long conversations from beginning to end. A complete title is reused across transcript versions. If the draft has gaps or naming fails, a later cloud transcript can improve the title.
- **Without a usable draft**, installed local Whisper can read up to six short clips totaling at most 90 seconds. No speaker analysis or extra Library transcript is needed. Turn on **General → OpenAI titles from local clips** to send only the resulting words for a title, even when both transcription switches are off. This option starts off and requires an OpenAI key. A local transcript stays local.
- **If OpenAI is unavailable**, ADsum looks for a useful phrase in the available speech. If there are no usable words, it uses the recording date and time. The recording remains available for transcription in Library. A failed full transcription keeps any title already saved.

OpenAI title requests cost extra and never upload audio. Live captions and cloud transcription have separate audio settings. Set `ADSUM_LOCAL_TOPIC_ONLY=1` to prevent all OpenAI title requests. To avoid any processing for a recording, type your own title and turn off live captions and transcription on stop.

The Library reads the exact spelling from `adsum-title.json` in the recording folder. Keep it with the meeting when making backups. Existing meetings without this file still use their folder name. The app does not upload an older library on upgrade.

## Try it safely

1. Wait until your current call and recording finish. For a local test, turn off **Live transcription**, **Transcribe on stop** and **General → OpenAI titles from local clips**. Turn your preferred settings back on afterwards. On **Record**, choose your microphone and leave system audio on **Automatic (follow Windows)**.
2. Select **Test audio**. It plays a tone and records six seconds locally. Speak and check both meters. Check Windows microphone permissions and sound settings if a device is missing. Before recording, choose **Refresh** if a recently connected device is missing.
3. Enter an optional meeting title. Choose **Start recording**, make a short test, then **Stop recording**. Wait for saving to finish. Play the result and check that you can hear both sides before relying on it for a meeting.
4. Open **Library**. The first list is for new recordings. Switch to **ADsum 4.1 · read-only** to browse the earlier library in place. Check a meeting, its transcript versions and personal notes. Return to **ADsum 5** to work on new recordings.

ADsum 5 uses `%LOCALAPPDATA%\ADsum5`. The earlier profile stays under `%LOCALAPPDATA%\ADsum`. Opening the earlier library leaves its files in place. Edits, deletion, compression and cloud processing are disabled there. A file opened in another program can still be changed by that program. To go back, finish saving and close ADsum 5. Open ADsum 4.1 as usual. Keep both data folders. They are independent.

**Keep Windows awake during a recording.** Minimizing ADsum is fine. If Windows sleeps, speech during sleep cannot be recovered. ADsum detects long interruptions, skips the missing time and warns you in the recording view and Library. Check both meters when you return. If a device stops, ADsum will try to reconnect it.

## Put away a headset during a meeting

1. Leave system audio on **Automatic (follow Windows)**. If you want ADsum to return to the headset microphone, select that microphone. Start recording.
2. Disconnect the headphones or change the output in Windows. ADsum follows the Windows default output for both recording and live transcription. If the microphone disconnects, ADsum tries another microphone, which may pick up voices in the room.
3. Reconnect the headphones. ADsum uses them for system audio only when Windows selects them as the output. Check the active device names and meters.
4. The timer, recording, notes and live session continue. Check the audio around each handoff. Bluetooth can take a moment to switch. ADsum cannot restore words spoken while a device was unavailable. If no device is available, ADsum keeps looking until you stop.

**If a meeting app has its own speaker setting**, it may bypass the Windows default. Choose the system default inside the meeting app or select its specific output in ADsum before recording. Use **Refresh** to list newly connected devices for manual selection. A manual selection stays through **Test audio** and resets to automatic after the recording. If that device disconnects, ADsum tries a backup and retries your selection when it returns.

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

**After Stop**, ADsum saves the recording and any live draft before starting the selected model. Leave the app open while it works. The final transcript appears in Record and Library. If a cloud model needs a key, add it in **General**, then return to the recording and click **Transcribe**. You can also retry a failed transcription there. A retry can incur additional charges.

**To label only the live draft**, turn off **Transcribe on stop** before finishing the meeting. Choose **Use live transcript** in Record or Library and click **Diarize only**. The app reads the saved WAV or MP3 to estimate who spoke when using local Pyannote Community-1. It keeps the existing live words, saves a separate version and leaves the original in place. There is no new transcription, audio upload or API charge for this action. The original live session and optional cloud services are billed separately.

- If several drafts exist, select the desired live draft in Library. Otherwise the most recent draft is used.
- Labels are estimates. Version 5.1 stores start and end times for captions. Older drafts have less precise timing. The app looks for a phrase boundary when a caption spans two voices. Check overlapping speech and lines marked **Unclear** against the recording.
- A partial draft stays partial. Missing words cannot be filled by labeling speakers. If the local model is unavailable or the draft cannot be matched, ADsum keeps your files and reports the problem. It never switches to a paid transcription automatically. See local setup below.

**For a manual transcription**, select a model under a saved recording and click **Transcribe**. This choice applies only to that action. The switch and model above the recording setup control future automatic transcriptions. Similar voices, simultaneous speech and long audio chunks can cause mistakes.

| Model | What happens | Spelling terms |
| --- | --- | --- |
| Local Whisper + Pyannote | Processes speech and speakers on this PC | Yes |
| OpenAI GPT-4o Transcribe Diarize | Uploads audio for speech and speakers together | No |
| OpenAI GPT Transcribe + Diarization | Uploads audio for two paid passes | Yes |
| GPT Transcribe + local speakers | Runs local speech and speaker analysis first, then uploads audio for wording | Yes |

[OpenAI plans to retire the cloud speaker model on 26 February 2027](https://developers.openai.com/api/docs/deprecations/). This affects both fully cloud options. Local and hybrid speaker analysis use Pyannote.

**General → Load from 4.1** previews combined spelling terms. Review before choosing **Save settings**. Supported cloud modes send those terms with audio. Long uploads can be split into parts. Cloud modes can also use OpenAI to title an unnamed meeting. For an entirely local session, turn off live transcription and **General → OpenAI titles from local clips**. Choose the local model, skip cloud minutes and keep files out of synced folders.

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
