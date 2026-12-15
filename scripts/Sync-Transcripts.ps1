[CmdletBinding()]
param(
    [string]$SourceRoot = (Join-Path $env:LOCALAPPDATA 'ADsum5\Recordings'),
    [string]$DestinationRoot = (Join-Path $env:USERPROFILE 'Documents\ADsum5 Transcripts'),
    [string]$LogPath = (Join-Path $env:LOCALAPPDATA 'ADsum5\TranscriptSync\transcript-local-copy.log'),
    [switch]$RunOnce,
    [switch]$IncludeAttachments
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$script:CopyFailures = 0

# Keep meeting-relative paths and the metadata embedded in saved notes intact.
# Audio, credentials, logs, and in-progress .tmp files are never mirrored.
function Test-MeetingArtifact {
    param([string]$Name)
    return ($Name -like 'transcription*.md' -or
        $Name -like 'personal-note-*.md' -or
        $Name -eq 'personal-notes.md' -or
        $Name -eq 'personal-note-draft.json' -or
        $Name -like 'screenshot-*.png' -or
        ($IncludeAttachments -and $Name -match '^attachment-[0-9a-f]{32}\.(pdf|docx|xlsx|pptx|txt|md|csv|jpg|jpeg|png|webp)$'))
}

# Skip actual filesystem links. A OneDrive file can have the ReparsePoint
# attribute without being a junction or a symbolic link.
function Test-Redirect {
    param([System.IO.FileSystemInfo]$Item)
    return ($null -ne $Item -and
        ($Item.Attributes -band [IO.FileAttributes]::ReparsePoint) -and
        $Item.LinkType -in @('Junction', 'SymbolicLink'))
}

function Assert-SeparateLocation {
    param([string]$Path)
    $current = [IO.Path]::GetFullPath($Path)
    while ($current) {
        $item = Get-Item -LiteralPath (Get-ArtifactFilePath $current) -Force -ErrorAction SilentlyContinue
        if (Test-Redirect $item) { throw 'A mirror path must not use a junction or symbolic link.' }
        $current = [IO.Path]::GetDirectoryName($current)
    }
}

function Write-SyncLog {
    param([string]$Message)

    try {
        $logDirectory = Split-Path -Parent $LogPath
        [System.IO.Directory]::CreateDirectory($logDirectory) | Out-Null
        $timestamp = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
        $line = "$timestamp $Message`r`n"
        [System.IO.File]::AppendAllText(
            $LogPath,
            $line,
            [System.Text.UTF8Encoding]::new($false)
        )
    }
    catch {
        # Logging must never stop transcript synchronization.
    }
}

function Test-PathInsideRoot {
    param(
        [string]$Path,
        [string]$Root
    )

    $fullPath = [System.IO.Path]::GetFullPath($Path)
    $fullRoot = [System.IO.Path]::GetFullPath($Root).TrimEnd('\') + '\'
    return $fullPath.StartsWith($fullRoot, [System.StringComparison]::OrdinalIgnoreCase)
}

# Windows PowerShell 5.1 can silently miss an existing file beyond MAX_PATH.
# Keep the normal form for containment checks. Use extended paths only for I/O.
function Get-ArtifactFilePath {
    param([string]$Path)
    if ($Path.Length -lt 240 -or $Path.StartsWith('\\?\')) { return $Path }
    $full = [IO.Path]::GetFullPath($Path)
    if ($full.StartsWith('\\')) { return '\\?\UNC\' + $full.Substring(2) }
    return '\\?\' + $full
}

function Wait-FileStable {
    param(
        [string]$Path,
        [int]$MaximumAttempts = 30
    )

    $previousLength = -1L
    $previousWriteTime = [datetime]::MinValue
    $stableChecks = 0

    for ($attempt = 1; $attempt -le $MaximumAttempts; $attempt++) {
        if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
            return $false
        }

        try {
            $item = Get-Item -LiteralPath $Path
            $stream = [System.IO.File]::Open(
                $Path,
                [System.IO.FileMode]::Open,
                [System.IO.FileAccess]::Read,
                [System.IO.FileShare]::ReadWrite
            )
            $stream.Dispose()

            if ($item.Length -eq $previousLength -and $item.LastWriteTimeUtc -eq $previousWriteTime) {
                $stableChecks++
                if ($stableChecks -ge 2) {
                    return $true
                }
            }
            else {
                $stableChecks = 0
                $previousLength = $item.Length
                $previousWriteTime = $item.LastWriteTimeUtc
            }
        }
        catch {
            $stableChecks = 0
        }

        Start-Sleep -Milliseconds 500
    }

    return $false
}

function Copy-MeetingArtifact {
    param([string]$SourcePath)

    # Use the same per-meeting mutex as ADsum deletion. A copy that started
    # earlier must finish before deletion, and a later copy must recheck source existence.
    $mutex = $null
    $acquired = $false
    try {
        if (-not (Test-PathInsideRoot -Path $SourcePath -Root $SourceRoot)) { return }
        $prefix = [IO.Path]::GetFullPath($SourceRoot).TrimEnd('\') + '\'
        $relative = [IO.Path]::GetFullPath($SourcePath).Substring($prefix.Length)
        $meetingName = ($relative -split '[\\/]')[0].ToLowerInvariant()
        $sha = [Security.Cryptography.SHA256]::Create()
        try { $hash = [BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($meetingName))).Replace('-', '') }
        finally { $sha.Dispose() }
        $mutex = [Threading.Mutex]::new($false, ('Local\ADsum5.MeetingFiles.' + $hash))
        try { $acquired = $mutex.WaitOne(15000) }
        catch [Threading.AbandonedMutexException] { $acquired = $true }
        if (-not $acquired) { throw 'The meeting is busy. Copying will retry on the next scan.' }
        Copy-MeetingArtifactCore -SourcePath $SourcePath
    }
    catch {
        $script:CopyFailures++
        Write-SyncLog "ERROR $SourcePath :: $($_.Exception.Message)"
    }
    finally {
        if ($acquired) { $mutex.ReleaseMutex() }
        if ($null -ne $mutex) { $mutex.Dispose() }
    }
}

function Copy-MeetingArtifactCore {
    param([string]$SourcePath)

    try {
        $fullSource = [IO.Path]::GetFullPath($SourcePath)
        if (-not (Test-PathInsideRoot -Path $fullSource -Root $SourceRoot)) {
            throw "Source path is outside the configured recordings root: $fullSource"
        }
        $sourcePrefix = [IO.Path]::GetFullPath($SourceRoot).TrimEnd('\') + '\'
        $relativePath = $fullSource.Substring($sourcePrefix.Length)
        if ($relativePath -notmatch '^[^\\/]+[\\/][^\\/]+$') { return }
        $SourcePath = Get-ArtifactFilePath $fullSource
        if (-not (Test-Path -LiteralPath $SourcePath -PathType Leaf)) { return }
        $sourceItem = Get-Item -LiteralPath $SourcePath
        if ((Test-Redirect $sourceItem) -or (Test-Redirect $sourceItem.Directory) -or
            -not (Test-MeetingArtifact -Name $sourceItem.Name)) { return }
        $destinationPath = [IO.Path]::Combine($DestinationRoot, $relativePath)
        if (-not (Test-PathInsideRoot -Path $destinationPath -Root $DestinationRoot)) {
            throw "Destination path is outside the configured mirror root: $destinationPath"
        }
        $destinationDirectory = [IO.Path]::GetDirectoryName($destinationPath)
        if (Test-Redirect ([IO.DirectoryInfo]::new($destinationDirectory))) {
            throw 'Cannot copy to a linked meeting directory.'
        }
        $destinationPath = Get-ArtifactFilePath $destinationPath
        # Unchanged transcripts are skipped immediately. This keeps the
        # recovery scan inexpensive even after the library grows.
        if (Test-Path -LiteralPath $destinationPath -PathType Leaf) {
            $destinationItem = Get-Item -LiteralPath $destinationPath
            if (Test-Redirect $destinationItem) { throw 'Cannot replace a linked file.' }
            if ($sourceItem.Length -eq $destinationItem.Length -and
                $sourceItem.LastWriteTimeUtc -eq $destinationItem.LastWriteTimeUtc) {
                return
            }
        }

        if (-not (Wait-FileStable -Path $SourcePath)) {
            Write-SyncLog "WAITING File did not become stable yet: $($sourceItem.FullName)"
            return
        }

        $sourceItem = Get-Item -LiteralPath $SourcePath
        Assert-SeparateLocation $fullSource
        Assert-SeparateLocation ([IO.Path]::Combine($DestinationRoot, $relativePath))
        [System.IO.Directory]::CreateDirectory((Get-ArtifactFilePath $destinationDirectory)) | Out-Null

        if (Test-Path -LiteralPath $destinationPath -PathType Leaf) {
            $sourceHash = (Get-FileHash -LiteralPath $SourcePath -Algorithm SHA256).Hash
            $destinationHash = (Get-FileHash -LiteralPath $destinationPath -Algorithm SHA256).Hash
            if ($sourceHash -eq $destinationHash) {
                [System.IO.File]::SetLastWriteTimeUtc($destinationPath, $sourceItem.LastWriteTimeUtc)
                return
            }
        }
        else {
            $sourceHash = (Get-FileHash -LiteralPath $SourcePath -Algorithm SHA256).Hash
        }

        # A full transcript filename here exceeded Windows PowerShell's path
        # limit in the existing OneDrive destination. Keep staging names short.
        $temporaryName = '.adsum-' + ([guid]::NewGuid().ToString('N').Substring(0, 12)) + '.tmp'
        $temporaryPath = Get-ArtifactFilePath ([IO.Path]::Combine($destinationDirectory, $temporaryName))

        try {
            [IO.File]::Copy($SourcePath, $temporaryPath, $false)
            $temporaryHash = (Get-FileHash -LiteralPath $temporaryPath -Algorithm SHA256).Hash
            if ($temporaryHash -ne $sourceHash) {
                throw "SHA-256 verification failed while copying $($sourceItem.FullName)"
            }

            if (Test-Path -LiteralPath $destinationPath -PathType Leaf) {
                [System.IO.File]::Replace($temporaryPath, $destinationPath, [NullString]::Value)
            }
            else {
                [System.IO.File]::Move($temporaryPath, $destinationPath)
            }
            [System.IO.File]::SetLastWriteTimeUtc($destinationPath, $sourceItem.LastWriteTimeUtc)
            Write-SyncLog "COPIED $($sourceItem.FullName) -> $destinationPath"
        }
        finally {
            if (Test-Path -LiteralPath $temporaryPath -PathType Leaf) {
                Remove-Item -LiteralPath $temporaryPath -Force
            }
        }
    }
    catch {
        $script:CopyFailures++
        Write-SyncLog "ERROR $SourcePath :: $($_.Exception.Message)"
    }
}

function Sync-AllArtifacts {
    if (-not (Test-Path -LiteralPath $SourceRoot -PathType Container)) {
        Write-SyncLog "WAITING Source directory is unavailable: $SourceRoot"
        return
    }

    Assert-SeparateLocation $SourceRoot
    Assert-SeparateLocation $DestinationRoot
    Get-ChildItem -LiteralPath $SourceRoot -Directory -ErrorAction SilentlyContinue |
        Where-Object { -not (Test-Redirect $_) } |
        ForEach-Object { Get-ChildItem -LiteralPath $_.FullName -File -ErrorAction SilentlyContinue } |
        Where-Object { (Test-MeetingArtifact -Name $_.Name) -and -not (Test-Redirect $_) } |
        ForEach-Object { Copy-MeetingArtifact -SourcePath $_.FullName }

    # Drafts are transient: ADsum removes them after save/discard. Remove only
    # that specific mirrored file, and only while its source folder still exists.
    # Saved notes, screenshots, transcripts, and older meeting folders are kept.
    $destinationPrefix = [System.IO.Path]::GetFullPath($DestinationRoot).TrimEnd('\') + '\'
    Get-ChildItem -LiteralPath $DestinationRoot -Directory -ErrorAction SilentlyContinue |
        Where-Object { -not (Test-Redirect $_) } |
        ForEach-Object { Get-ChildItem -LiteralPath $_.FullName -File -Filter 'personal-note-draft.json' -ErrorAction SilentlyContinue } |
        Where-Object { $_.Name -eq 'personal-note-draft.json' -and -not (Test-Redirect $_) } |
        ForEach-Object {
            $sourceDraft = Join-Path $SourceRoot $_.FullName.Substring($destinationPrefix.Length)
            $sourceMeeting = [IO.DirectoryInfo]::new([IO.Path]::GetDirectoryName($sourceDraft))
            if ($sourceMeeting.Exists -and -not (Test-Redirect $sourceMeeting) -and
                -not (Test-Path -LiteralPath (Get-ArtifactFilePath $sourceDraft))) {
                if (Test-PathInsideRoot -Path $_.FullName -Root $DestinationRoot) {
                    Remove-Item -LiteralPath (Get-ArtifactFilePath $_.FullName) -Force
                    Write-SyncLog "REMOVED Saved or discarded draft: $($_.FullName)"
                }
            }
        }
}

# The optional v5 mirror must never change a previous installation.
foreach ($oldName in @('ADsum', 'ADsum4')) {
    $oldProfile = Join-Path $env:LOCALAPPDATA $oldName
    foreach ($candidate in @($DestinationRoot, $LogPath, $SourceRoot)) {
        if ([IO.Path]::GetFullPath($candidate).TrimEnd('\') -eq $oldProfile -or
            (Test-PathInsideRoot -Path $candidate -Root $oldProfile)) {
            throw 'Earlier ADsum profiles cannot be used for v5 synchronization.'
        }
    }
}

if ([System.IO.Path]::GetFullPath($SourceRoot).TrimEnd('\') -eq
    [System.IO.Path]::GetFullPath($DestinationRoot).TrimEnd('\') -or
    (Test-PathInsideRoot -Path $DestinationRoot -Root $SourceRoot) -or
    (Test-PathInsideRoot -Path $SourceRoot -Root $DestinationRoot)) {
    throw 'Source and destination must be separate, non-nested directories.'
}

foreach ($candidate in @($SourceRoot, $DestinationRoot, $LogPath)) { Assert-SeparateLocation $candidate }
[System.IO.Directory]::CreateDirectory($DestinationRoot) | Out-Null
Write-SyncLog "START Coverage=transcripts,personal-notes,drafts,screenshots Attachments=$IncludeAttachments Source=$SourceRoot Destination=$DestinationRoot RunOnce=$RunOnce"
Sync-AllArtifacts

if ($RunOnce) {
    Write-SyncLog 'COMPLETE Initial or manual synchronization finished.'
    if ($script:CopyFailures -gt 0) { exit 1 }
    exit 0
}

while (-not (Test-Path -LiteralPath $SourceRoot -PathType Container)) {
    Start-Sleep -Seconds 30
}

$watcher = [System.IO.FileSystemWatcher]::new($SourceRoot, '*')
$watcher.IncludeSubdirectories = $true
$watcher.NotifyFilter = [System.IO.NotifyFilters]::FileName -bor
    [System.IO.NotifyFilters]::LastWrite -bor
    [System.IO.NotifyFilters]::Size -bor
    [System.IO.NotifyFilters]::CreationTime -bor
    [System.IO.NotifyFilters]::DirectoryName
$watcher.EnableRaisingEvents = $true
$changeTypes = [System.IO.WatcherChangeTypes]::Created -bor
    [System.IO.WatcherChangeTypes]::Changed -bor
    [System.IO.WatcherChangeTypes]::Renamed -bor
    [System.IO.WatcherChangeTypes]::Deleted

Write-SyncLog 'WATCHING Meeting artifact watcher is active (30-second recovery scan).'
$lastRecoveryScan = [datetime]::UtcNow

try {
    while ($true) {
        try {
            $waitMilliseconds = [int][Math]::Max(1, 30000 - ([datetime]::UtcNow - $lastRecoveryScan).TotalMilliseconds)
            $change = $watcher.WaitForChanged($changeTypes, $waitMilliseconds)
            $scanNow = $false
            if (-not $change.TimedOut) {
                $changedPath = Join-Path $SourceRoot $change.Name
                if (Test-MeetingArtifact -Name ([System.IO.Path]::GetFileName($changedPath))) {
                    Start-Sleep -Milliseconds 750
                    Copy-MeetingArtifact -SourcePath $changedPath
                    $scanNow = $true
                }
                elseif (Test-Path -LiteralPath $changedPath -PathType Container) {
                    # Includes a complete meeting-folder rename after transcription.
                    $scanNow = $true
                }
            }

            # This periodic pass recovers files created during sleep, sign-out,
            # a temporary OneDrive outage, or a missed file-system event.
            if ($scanNow -or ([datetime]::UtcNow - $lastRecoveryScan).TotalSeconds -ge 30) {
                Sync-AllArtifacts
                $lastRecoveryScan = [datetime]::UtcNow
            }
        }
        catch {
            Write-SyncLog "ERROR Watch loop :: $($_.Exception.Message)"
            Start-Sleep -Seconds 5
        }
    }
}
finally {
    $watcher.Dispose()
    Write-SyncLog 'STOP Meeting artifact watcher stopped.'
}
