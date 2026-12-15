[CmdletBinding()]
param(
    [string]$SourceRoot = (Join-Path $env:LOCALAPPDATA 'ADsum\Recordings'),
    [string]$DestinationRoot = (Join-Path $env:USERPROFILE 'Documents\Transcripts'),
    [string]$LogPath = (Join-Path $env:LOCALAPPDATA 'ADsum\TranscriptSync\transcript-local-copy.log'),
    [switch]$RunOnce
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
        $Name -like 'screenshot-*.png')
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
        $mutex = [Threading.Mutex]::new($false, ('Local\ADsum.MeetingFiles.' + $hash))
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
        if (-not (Test-Path -LiteralPath $SourcePath -PathType Leaf)) {
            return
        }

        $sourceItem = Get-Item -LiteralPath $SourcePath
        if (-not (Test-MeetingArtifact -Name $sourceItem.Name)) {
            return
        }

        if (-not (Test-PathInsideRoot -Path $sourceItem.FullName -Root $SourceRoot)) {
            throw "Source path is outside the configured ADsum recordings root: $($sourceItem.FullName)"
        }

        $sourcePrefix = [System.IO.Path]::GetFullPath($SourceRoot).TrimEnd('\') + '\'
        $relativePath = $sourceItem.FullName.Substring($sourcePrefix.Length)
        $destinationPath = Join-Path $DestinationRoot $relativePath
        if (-not (Test-PathInsideRoot -Path $destinationPath -Root $DestinationRoot)) {
            throw "Destination path is outside the configured mirror root: $destinationPath"
        }
        $destinationDirectory = Split-Path -Parent $destinationPath

        # Unchanged transcripts are skipped immediately. This keeps the
        # recovery scan inexpensive even after the library grows.
        if (Test-Path -LiteralPath $destinationPath -PathType Leaf) {
            $destinationItem = Get-Item -LiteralPath $destinationPath
            if ($sourceItem.Length -eq $destinationItem.Length -and
                $sourceItem.LastWriteTimeUtc -eq $destinationItem.LastWriteTimeUtc) {
                return
            }
        }

        if (-not (Wait-FileStable -Path $sourceItem.FullName)) {
            Write-SyncLog "WAITING File did not become stable yet: $($sourceItem.FullName)"
            return
        }

        $sourceItem = Get-Item -LiteralPath $sourceItem.FullName
        [System.IO.Directory]::CreateDirectory($destinationDirectory) | Out-Null

        if (Test-Path -LiteralPath $destinationPath -PathType Leaf) {
            $sourceHash = (Get-FileHash -LiteralPath $sourceItem.FullName -Algorithm SHA256).Hash
            $destinationHash = (Get-FileHash -LiteralPath $destinationPath -Algorithm SHA256).Hash
            if ($sourceHash -eq $destinationHash) {
                [System.IO.File]::SetLastWriteTimeUtc($destinationPath, $sourceItem.LastWriteTimeUtc)
                return
            }
        }
        else {
            $sourceHash = (Get-FileHash -LiteralPath $sourceItem.FullName -Algorithm SHA256).Hash
        }

        # A full transcript filename here exceeded Windows PowerShell's path
        # limit in the existing OneDrive destination. Keep staging names short.
        $temporaryName = '.adsum-' + ([guid]::NewGuid().ToString('N').Substring(0, 12)) + '.tmp'
        $temporaryPath = Join-Path $destinationDirectory $temporaryName

        try {
            Copy-Item -LiteralPath $sourceItem.FullName -Destination $temporaryPath -Force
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

    Get-ChildItem -LiteralPath $SourceRoot -Recurse -File -ErrorAction SilentlyContinue |
        Where-Object { Test-MeetingArtifact -Name $_.Name } |
        ForEach-Object { Copy-MeetingArtifact -SourcePath $_.FullName }

    # Drafts are transient: ADsum removes them after save/discard. Remove only
    # that specific mirrored file, and only while its source folder still exists.
    # Saved notes, screenshots, transcripts, and older meeting folders are kept.
    $destinationPrefix = [System.IO.Path]::GetFullPath($DestinationRoot).TrimEnd('\') + '\'
    Get-ChildItem -LiteralPath $DestinationRoot -Recurse -File -Filter 'personal-note-draft.json' -ErrorAction SilentlyContinue |
        ForEach-Object {
            $sourceDraft = Join-Path $SourceRoot $_.FullName.Substring($destinationPrefix.Length)
            if ((Test-Path -LiteralPath (Split-Path -Parent $sourceDraft) -PathType Container) -and
                -not (Test-Path -LiteralPath $sourceDraft)) {
                if (Test-PathInsideRoot -Path $_.FullName -Root $DestinationRoot) {
                    Remove-Item -LiteralPath $_.FullName -Force
                    Write-SyncLog "REMOVED Saved or discarded draft: $($_.FullName)"
                }
            }
        }
}

if ([System.IO.Path]::GetFullPath($SourceRoot).TrimEnd('\') -eq
    [System.IO.Path]::GetFullPath($DestinationRoot).TrimEnd('\') -or
    (Test-PathInsideRoot -Path $DestinationRoot -Root $SourceRoot) -or
    (Test-PathInsideRoot -Path $SourceRoot -Root $DestinationRoot)) {
    throw 'Source and destination must be separate, non-nested directories.'
}

[System.IO.Directory]::CreateDirectory($DestinationRoot) | Out-Null
Write-SyncLog "START Coverage=transcripts,personal-notes,drafts,screenshots Source=$SourceRoot Destination=$DestinationRoot RunOnce=$RunOnce"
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
