# Optional copies of transcripts, notes and screenshots

The Windows app does not set up scheduled copies. Run `Sync-Transcripts.ps1` only if you want to copy sensitive meeting files. Check who can access the destination and whether Windows already syncs Documents to a cloud service.

The default source is `%LOCALAPPDATA%\ADsum5\Recordings`. The destination is `%USERPROFILE%\Documents\ADsum5 Transcripts`. For a one-time copy, open Windows PowerShell in the extracted folder.

```powershell
.\Sync-Transcripts.ps1 -RunOnce
```

| File pattern | What gets copied |
| --- | --- |
| `transcription*.md` | Saved transcript versions, including live drafts |
| `personal-note-*.md` | Note entries with timestamps and capture metadata |
| `personal-notes.md` | The exported notebook, when present |
| `personal-note-draft.json` | An unfinished note and its timestamp |
| `screenshot-*.png` | Selected screen regions |

**Attached documents and images are excluded by default.** To include ADsum attachments, add `-IncludeAttachments` to the command. Use it at every stage where those files should be copied. Attachment links in a copied notebook require the matching files. The script accepts only ADsum attachment filenames with supported document and image extensions. Audio, meeting minutes, credentials, nested subfolders and temporary files are excluded.

## Choose a destination

You can specify `-SourceRoot`, `-DestinationRoot` and `-LogPath`. Use separate, non-nested folders outside earlier ADsum profiles. Do not use junctions or symbolic links. A second stage can copy from a local mirror to a OneDrive folder you select. OneDrive uploads the files you place there.

Omit `-RunOnce` to watch until you stop the script. File events trigger copying. A recovery scan runs every 30 seconds. The log defaults to `%LOCALAPPDATA%\ADsum5\TranscriptSync`. Logs can contain meeting names. Protect them like other meeting data.

The script keeps the meeting folder structure. It waits for a stable file, verifies the staged copy with SHA-256 and replaces an existing copy atomically. The script can copy notes and screenshots before transcription. It does not generate a notebook.

## Deletions

Saving or discarding a draft removes that draft from a mirror if the source meeting folder still exists. Other source deletions are not automatically propagated. Renaming a meeting can leave an older mirror folder behind.

The v5 delete dialog can include matching exported files in supported locations. Review its preview carefully. Extra custom destinations and earlier copies may remain. The app and script use the same per-meeting lock to keep a copy from restoring a just-deleted file.

For isolated checks, run `tests\Test-TranscriptSync.ps1` under Windows PowerShell 5.1. It exercises two destinations, edits, drafts, screenshots, long paths, attachment opt-in, excluded files and concurrent deletion using temporary data.
