# Optional copies of transcripts, notes and screenshots

The Windows app does not set up scheduled copies. Run the included
`Sync-Transcripts.ps1` only if you want to copy these files. The script includes
personal notes, drafts and screenshots. Anyone with access to the destination
could read them. Check your destination and any cloud sync settings first.

By default, the script reads `%LOCALAPPDATA%\ADsum\Recordings` and writes to
`%USERPROFILE%\Documents\Transcripts`. For a one-time copy, open Windows
PowerShell in the extracted folder and run the following command.

```powershell
.\Sync-Transcripts.ps1 -RunOnce
```

You can specify `-SourceRoot`, `-DestinationRoot` and `-LogPath` instead.
Choose separate folders with neither folder inside the other. Omitting `-RunOnce`
starts a watcher which runs until you stop the script. A second stage can copy
from the local destination to a OneDrive folder you select. OneDrive uploads
files placed there. No cloud destination is configured by default.

Each destination preserves the source folder structure and filenames. Coverage:

- `transcription*.md`: existing transcripts.
- `personal-note-*.md`: saved notes and screenshot entries, including their
  embedded recording timestamps and capture metadata.
- `personal-notes.md`: the readable notebook exported by ADsum, when present.
- `personal-note-draft.json`: an unfinished note and its timestamp.
- `screenshot-*.png`: the selected screen regions.

Notes and screenshots copy even before a transcript exists. Relative notebook
and screenshot links keep working because their target files remain together.
Copying does not regenerate a notebook: ADsum exports it when **Open notes
file** is used. New or edited source files update their copies.

The script retains the original stability checks and SHA-256 verification. It
waits for a file to settle, stages a verified copy with a short temporary name,
and replaces the destination atomically. Short staging names also prevent the
existing long meeting names from exceeding Windows PowerShell's path limit.
Audio files, unrelated files, and unfinished `.tmp` writes are excluded.

File events trigger copying; a 30-second recovery scan catches missed changes.
Saved/discarded drafts are removed from the mirror when their source meeting
folder still exists and its draft has gone. Other deletions are not propagated.
A renamed meeting is copied under its new name; older mirror folders are kept,
as in the original copy process.

ADsum 4.1.0 can explicitly delete selected files or entire meetings, with an option
to include matching exported copies. The app and both copy stages share a named
per-meeting lock, so a copy already in progress finishes before deletion; a later
copy sees the missing source and skips it. Deploy the updated sync script with
the app and restart any running copy tasks. Automatic copying still does not
propagate general deletions. Transient draft cleanup continues to follow the
source draft's save/discard state.

If you run scheduled copies, update the script and restart your own tasks.
Check the log for the coverage and watcher entries. The default log is in
%LOCALAPPDATA%\ADsum\TranscriptSync.

Run `tests/Test-TranscriptSync.ps1` for isolated checks using Windows PowerShell
5.1, the same host used by the installed tasks. The checks cover both copy
stages, notes before transcription, updates, screenshots, drafts, notebook
links, long paths, and excluded audio/temporary files. Test data is removed
from its dedicated temporary folder on completion.
