# ADsum 4.0.1: personal notes and screenshots

Start a recording as usual, then use **Notes & screenshots** in the Record tab.
Write an idea and click **Save note**, or press **Ctrl+Enter**. The timestamp is
the point in the recording when you started writing that note. A draft saves
automatically after a half-second pause in typing and is flushed when you stop,
switch meetings or close the app. If saving fails, the text stays in the editor
and ADsum reports the failure.

Click **Take screenshot**, then drag across the area you want on any one monitor.
ADsum temporarily hides its main window while recording continues. Release the
mouse to review the bright, outlined rectangle and its pixel dimensions. Click
**Save selected area** (or press **Enter**) to save that region as a PNG. Drag
again to change the rectangle, or press **Esc** to cancel. Nothing is saved before
you confirm the selected area. Nothing
is copied to the clipboard. The screenshot timestamp marks when capture was
requested. Select a saved screenshot and click **Open screenshot** to see it.
Selection is confined to one monitor per image; take another image for another
screen. Protected video or secure desktop content may not be capturable by Windows.

Recording controls fit in the window without a settings-panel scrollbar. OpenAI
key setup is in **General**. Long transcripts, note text and the meeting list can
still scroll inside their own reading areas when there is more content than fits.

All files are stored directly in the recording's existing folder under
`%LOCALAPPDATA%\ADsum\Recordings`:

- `personal-note-<unique-id>.md`: a readable note with its recording timestamp,
  creation metadata and, for screenshot entries, a relative link to the PNG.
- `screenshot-<recording-time>-<unique-id>.png`: the selected screen area.
- `personal-note-draft.json`: the current unfinished note, when one exists.
- `personal-notes.md`: a combined readable notebook, refreshed when you click
  **Open notes file**, including relative links to saved transcripts and screenshots.

Each note is saved independently. Two notes or screenshots at the same second
receive different filenames. Atomic writes prevent a partial file from replacing
a completed save. When transcript generation names or renames a meeting, all of
these files move with its folder and the relative screenshot links keep working.

In **Library**, select a meeting and open **Notes & screenshots** to review its
captures. Select a timestamped item and click **Find in transcript** to open the
selected transcript at the preceding speaker turn. Create a transcript first if
none exists. Notes with no recording timestamp cannot jump to a speaker turn.

To continue a draft or add more notes later, select the meeting in Library and
click **Add personal notes**. This opens it in the Record tab; a recovered draft
keeps its original timestamp. New notes created after recording are labelled
**After recording**, so they do not imply a time in the audio. This action is
available when no recording is active.

Personal notes and screenshots stay local. They are not inserted into speech
transcripts or automatically sent to the transcription or meeting-minutes APIs.
Existing audio capture, compression, model choices, generated minutes and
transcript versions continue to work as before.

Validation: the desktop harness covers draft persistence, multiline Unicode,
idempotent retries, screenshot encoding and unique filenames, folder renames,
relative export links, personal-note/minutes separation, timestamp lookup and
selection geometry at scaled resolutions. Run it with:

```powershell
dotnet run --project tests/ADsum.Desktop.AudioHarness -c Release
```
