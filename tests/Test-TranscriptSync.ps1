[CmdletBinding()]
param([string]$SyncScript)

if ([string]::IsNullOrWhiteSpace($SyncScript)) {
    $SyncScript = Join-Path $PSScriptRoot '..\scripts\Sync-Transcripts.ps1'
}
$SyncScript = (Resolve-Path -LiteralPath $SyncScript).Path

$ErrorActionPreference = 'Stop'
$testRoot = Join-Path ([IO.Path]::GetTempPath()) ('adsum-sync-check-' + [guid]::NewGuid().ToString('N'))
$source = Join-Path $testRoot 'Recordings'
$local = Join-Path $testRoot 'Documents\ADsum5 Transcripts'
$cloud = Join-Path $testRoot 'OneDrive - Example Organization\Documents\ADsum5 Transcripts'
$meeting = '20260908-0000-' + ('long-meeting-name-' * 2).TrimEnd('-')
$session = Join-Path $source $meeting
$note = 'personal-note-11111111111111111111111111111111.md'
$screen = 'screenshot-00-00-12-22222222222222222222222222222222.png'
$attachment = 'attachment-55555555555555555555555555555555.pdf'
$blocked = @('attachment-55555555555555555555555555555555.exe', 'attachment-anything.pdf', 'recording.wav', 'recording-compressed.mp3', 'settings.json')
$transcript = 'transcription-gpt-transcribe-' + ('meeting-details-' * 2) + 'result.md'
$utf8 = [Text.UTF8Encoding]::new($false)

function Write-Fixture([string]$Name, [string]$Text) {
    [IO.File]::WriteAllText((Join-Path $session $Name), $Text, $utf8)
}
function Invoke-CopyChain {
    param([switch]$Attachments)
    $options = @()
    if ($Attachments) { $options += '-IncludeAttachments' }
    & "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File $SyncScript -SourceRoot $source -DestinationRoot $local -LogPath (Join-Path $testRoot 'local.log') -RunOnce @options
    if ($LASTEXITCODE -ne 0) { Get-Content -LiteralPath (Join-Path $testRoot 'local.log') -Tail 10; throw 'Local copy failed.' }
    & "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File $SyncScript -SourceRoot $local -DestinationRoot $cloud -LogPath (Join-Path $testRoot 'cloud.log') -RunOnce @options
    if ($LASTEXITCODE -ne 0) { Get-Content -LiteralPath (Join-Path $testRoot 'cloud.log') -Tail 10; throw 'Downstream copy failed.' }
}
function Get-FixtureFilePath([string]$Path) {
    if ($Path.Length -ge 240) { return '\\?\' + [IO.Path]::GetFullPath($Path) }
    return $Path
}
function Assert-Copies([string[]]$Names) {
    foreach ($root in @($local, $cloud)) {
        foreach ($name in $Names) {
            $original = Join-Path $session $name
            $copy = Get-FixtureFilePath (Join-Path (Join-Path $root $meeting) $name)
            if (-not (Test-Path -LiteralPath $copy)) { throw "Missing copy: $copy" }
            if ((Get-FileHash -LiteralPath $original).Hash -ne (Get-FileHash -LiteralPath $copy).Hash) { throw "Hash mismatch: $copy" }
        }
    }
}

try {
    [IO.Directory]::CreateDirectory($session) | Out-Null
    Write-Fixture $note "<!-- ADsum capture: {`"Id`":`"11111111111111111111111111111111`",`"OffsetSeconds`":12} -->`n`n# 00:00:12`n`nFirst note."
    Write-Fixture 'personal-note-draft.json' '{"Id":"33333333333333333333333333333333","Text":"Unfinished draft","OffsetSeconds":23}'
    [IO.File]::WriteAllBytes((Join-Path $session $screen), [Convert]::FromBase64String('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jJZkAAAAASUVORK5CYII='))
    Write-Fixture 'personal-notes.md' "# Personal notes`n`n[Note]($note)`n`n![Screenshot]($screen)"
    Write-Fixture $attachment 'A sample document.'
    foreach ($name in $blocked) { Write-Fixture $name 'Private or unsupported.' }
    $nested = Join-Path $session 'nested'
    [void][IO.Directory]::CreateDirectory($nested)
    [IO.File]::WriteAllText((Join-Path $nested 'transcription.md'), 'Do not follow nested directories.')
    Write-Fixture 'personal-note-partial.md.tmp' 'An incomplete write must not be copied.'
    Invoke-CopyChain
    Assert-Copies @($note, $screen, 'personal-notes.md', 'personal-note-draft.json')
    foreach ($root in @($local, $cloud)) {
        if (Test-Path -LiteralPath (Join-Path (Join-Path $root $meeting) $attachment)) { throw 'Attachment copied without permission.' }
        if (Get-ChildItem -LiteralPath $root -Recurse -Filter '*.tmp') { throw 'Temporary file was copied or left behind.' }
    }
    Write-Output 'PASS: notes, screenshot, notebook, and draft copy through both destinations before a transcript exists.'

    Write-Fixture $note "# 00:00:12`n`nEdited note with more detail."
    Write-Fixture 'personal-note-44444444444444444444444444444444.md' "# 00:00:23`n`nA newly saved note."
    Remove-Item -LiteralPath (Join-Path $session 'personal-note-draft.json')
    Write-Fixture $transcript "# Transcript`n`n0:12 - 0:20 Speaker A: Sync check."
    Write-Fixture 'personal-notes.md' "# Personal notes`n`n[Transcript]($transcript)`n`n[Note]($note)`n`n![Screenshot]($screen)"
    Invoke-CopyChain
    Assert-Copies @($note, $screen, 'personal-notes.md', $transcript, 'personal-note-44444444444444444444444444444444.md')
    foreach ($root in @($local, $cloud)) {
        $destination = Join-Path $root $meeting
        if (Test-Path -LiteralPath (Join-Path $destination 'personal-note-draft.json')) { throw 'A saved draft was left in a mirror.' }
        $notebook = Get-Content -LiteralPath (Join-Path $destination 'personal-notes.md') -Raw
        foreach ($match in [regex]::Matches($notebook, '\]\(([^)]+)\)')) {
            if (-not (Test-Path -LiteralPath (Get-FixtureFilePath (Join-Path $destination ([uri]::UnescapeDataString($match.Groups[1].Value)))))) { throw 'Broken notebook link.' }
        }
    }
    Write-Output 'PASS: edited and new notes, existing transcript format, draft removal, long mirror paths, and notebook links.'

    Invoke-CopyChain -Attachments
    Assert-Copies @($attachment)
    foreach ($root in @($local, $cloud)) {
        foreach ($name in ($blocked + 'nested')) {
            if (Test-Path -LiteralPath (Join-Path (Join-Path $root $meeting) $name)) { throw "Unexpected copy: $name" }
        }
    }
    Write-Output 'PASS: attachments require opt-in. Audio, executables, settings and nested files remain private.'

    # Hold the app's delete lock while the copy process starts. After the
    # disposable source is removed, the waiting copy must not recreate it.
    $deleteMeeting = '20260923-0000-delete-synchronization'
    $deleteSource = Join-Path $source $deleteMeeting
    [IO.Directory]::CreateDirectory($deleteSource) | Out-Null
    [IO.File]::WriteAllText((Join-Path $deleteSource 'transcription.md'), 'Disposable delete race test', $utf8)
    $sha = [Security.Cryptography.SHA256]::Create()
    try { $hash = [BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($deleteMeeting.ToLowerInvariant()))).Replace('-', '') }
    finally { $sha.Dispose() }
    $gate = [Threading.Mutex]::new($false, ('Local\ADsum5.MeetingFiles.' + $hash))
    $lockTaken = $gate.WaitOne(1000)
    if (-not $lockTaken) { throw 'Could not acquire deletion fixture mutex.' }
    $raceProcess = $null
    try {
        $raceLog = Join-Path $testRoot 'delete-race.log'
        $raceArguments = @('-NoProfile', '-NonInteractive', '-WindowStyle', 'Hidden', '-ExecutionPolicy', 'Bypass', '-File', ('"' + $SyncScript + '"'), '-SourceRoot', ('"' + $source + '"'), '-DestinationRoot', ('"' + $local + '"'), '-LogPath', ('"' + $raceLog + '"'), '-RunOnce')
        $raceProcess = Start-Process -FilePath "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe" -ArgumentList $raceArguments -WindowStyle Hidden -PassThru
        $deadline = [datetime]::UtcNow.AddSeconds(8)
        while (-not (Test-Path -LiteralPath $raceLog) -and [datetime]::UtcNow -lt $deadline) { Start-Sleep -Milliseconds 100 }
        if (-not (Test-Path -LiteralPath $raceLog)) { throw 'Copy process did not start.' }
        Start-Sleep -Milliseconds 300
        if ($raceProcess.HasExited) { throw 'Copy process did not respect the meeting delete lock.' }
        $resolvedDeleteSource = (Resolve-Path -LiteralPath $deleteSource).Path
        $resolvedTestPrefix = [IO.Path]::GetFullPath($testRoot).TrimEnd('\') + '\'
        if (-not $resolvedDeleteSource.StartsWith($resolvedTestPrefix, [StringComparison]::OrdinalIgnoreCase)) { throw 'Unsafe delete fixture move.' }
        Move-Item -LiteralPath $resolvedDeleteSource -Destination (Join-Path $testRoot 'DeletedMeeting')
    }
    finally { $gate.ReleaseMutex(); $gate.Dispose() }
    if (-not $raceProcess.WaitForExit(10000) -or $raceProcess.ExitCode -ne 0) { throw 'Waiting copy did not finish successfully.' }
    if (Test-Path -LiteralPath (Join-Path $local $deleteMeeting)) { throw 'An in-flight copy recreated a deleted meeting.' }
    $raceProcess.Dispose()
    Write-Output 'PASS: copying waits for deletion and cannot recreate a removed meeting.'
}
finally {
    $resolvedTemp = [IO.Path]::GetFullPath([IO.Path]::GetTempPath()).TrimEnd('\') + '\'
    $resolvedTest = [IO.Path]::GetFullPath($testRoot)
    if (-not $resolvedTest.StartsWith($resolvedTemp, [StringComparison]::OrdinalIgnoreCase) -or
        [IO.Path]::GetFileName($resolvedTest) -notmatch '^adsum-sync-check-[0-9a-f]{32}$') { throw 'Unsafe test cleanup target.' }
    # The PS 5.1 recursive provider cannot remove the long fixture directly.
    foreach ($mirror in @($local, $cloud)) {
        $fixture = [IO.Path]::GetFullPath([IO.Path]::Combine($mirror, $meeting, $transcript))
        if (-not $fixture.StartsWith(($resolvedTest + '\'), [StringComparison]::OrdinalIgnoreCase)) { throw 'Unsafe fixture path.' }
        $ioFile = Get-FixtureFilePath $fixture
        if (Test-Path -LiteralPath $ioFile -PathType Leaf) { Remove-Item -LiteralPath $ioFile -Force }
    }
    if (Test-Path -LiteralPath $resolvedTest) { Remove-Item -LiteralPath $resolvedTest -Recurse -Force }
}
