[CmdletBinding()]
param()

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$Version = "5.1.2"
$Root = (Resolve-Path (Split-Path -Parent $PSScriptRoot)).Path
$ProjectPath = Join-Path $Root "src\ADsum.Desktop\ADsum.Desktop.csproj"
$PyprojectPath = Join-Path $Root "pyproject.toml"
$SetupScriptPath = Join-Path $Root "scripts\setup_moss_runtime.ps1"
$MossSourceDirectory = Join-Path $Root "src\ADsum.Desktop\Moss"
$LocalSpeechWorkerPath = Join-Path $MossSourceDirectory "local_speech_worker.py"
$MossRequirementsPath = Join-Path $MossSourceDirectory "requirements.txt"
$GuidePath = Join-Path $Root "docs\ADsum-5.md"
$NAudioLicensePath = Join-Path $Root "docs\NAudio-LICENSE.txt"
$DistDirectory = Join-Path $Root "dist"
$StageDirectory = Join-Path $DistDirectory (".publish-" + [guid]::NewGuid().ToString("N"))
$BundleName = "ADsum-$Version"
$PublishDirectory = Join-Path $StageDirectory $BundleName
$ArtifactName = "ADsum-v$Version-windows-x64.zip"
$ZipPath = Join-Path $DistDirectory $ArtifactName
$StagedZip = Join-Path $StageDirectory $ArtifactName
$ShaPath = "$ZipPath.sha256"

$Dotnet = "dotnet"
if (Test-Path -LiteralPath "C:\Program Files\dotnet\dotnet.exe") {
    $Dotnet = "C:\Program Files\dotnet\dotnet.exe"
}

function Get-PublishedVersion([string] $FilePath) {
    if ([System.IO.Path]::DirectorySeparatorChar -eq '\') {
        return (Get-Item -LiteralPath $FilePath).VersionInfo.FileVersion
    }

    # FileVersionInfo cannot read a native Windows apphost on other hosts.
    # Inspect the PE resource directory only, without loading the bundle.
    $stream = [System.IO.File]::OpenRead($FilePath)
    try {
        $pe = [System.Reflection.PortableExecutable.PEReader]::new($stream)
        try {
            $table = $pe.PEHeaders.PEHeader.ResourceTableDirectory
            $bytes = [byte[]]$pe.GetSectionData($table.RelativeVirtualAddress).GetContent(0, $table.Size)
            $strings = [System.Text.Encoding]::Unicode.GetString($bytes)
            if ($strings -match 'FileVersion\x00+(\d+\.\d+\.\d+\.\d+)\x00') {
                return $Matches[1]
            }
            throw "Could not read the file version from $FilePath."
        } finally { $pe.Dispose() }
    } finally { $stream.Dispose() }
}

foreach ($requiredPath in @($ProjectPath, $PyprojectPath, $SetupScriptPath, $LocalSpeechWorkerPath, $MossRequirementsPath, $GuidePath, $NAudioLicensePath)) {
    if (-not (Test-Path -LiteralPath $requiredPath)) {
        throw "Required release input is missing: $requiredPath"
    }
}

[xml]$ProjectXml = Get-Content -LiteralPath $ProjectPath -Raw
$ProjectVersion = $ProjectXml.SelectSingleNode("/Project/PropertyGroup/Version")
$ProjectFileVersion = $ProjectXml.SelectSingleNode("/Project/PropertyGroup/FileVersion")
if ($null -eq $ProjectVersion -or $ProjectVersion.InnerText -ne $Version) {
    throw "Release version $Version does not match the project Version."
}
if ($null -eq $ProjectFileVersion -or $ProjectFileVersion.InnerText -ne "$Version.0") {
    throw "Release version $Version does not match the project FileVersion."
}

$PyprojectText = Get-Content -LiteralPath $PyprojectPath -Raw
$PyprojectVersionMatch = [regex]::Match(
    $PyprojectText,
    '(?m)^version\s*=\s*"(?<version>[^"]+)"\s*$')
if (-not $PyprojectVersionMatch.Success -or $PyprojectVersionMatch.Groups["version"].Value -ne $Version) {
    throw "Release version $Version does not match pyproject.toml."
}

New-Item -ItemType Directory -Force -Path $DistDirectory | Out-Null

try {
    & $Dotnet publish $ProjectPath `
        -c Release `
        -r win-x64 `
        --self-contained true `
        -p:PublishSingleFile=true `
        -p:IncludeNativeLibrariesForSelfExtract=true `
        -p:EnableCompressionInSingleFile=false `
        -p:PublishReadyToRun=true `
        -p:PublishReadyToRunComposite=false `
        -p:DebugType=None `
        -p:DebugSymbols=false `
        -o $PublishDirectory

    if ($LASTEXITCODE -ne 0) {
        throw "dotnet publish failed with exit code $LASTEXITCODE"
    }

    $PublishedLocalSpeechWorker = Join-Path $PublishDirectory "Moss\local_speech_worker.py"
    $PublishedRequirements = Join-Path $PublishDirectory "Moss\requirements.txt"
    foreach ($publishedPath in @($PublishedLocalSpeechWorker, $PublishedRequirements)) {
        if (-not (Test-Path -LiteralPath $publishedPath)) {
            throw "The local transcription runtime support file was not published: $publishedPath"
        }
    }

    $PublishedExe = Join-Path $PublishDirectory "ADsum5.exe"
    $PublishedFileVersion = Get-PublishedVersion $PublishedExe
    if ($PublishedFileVersion -ne "$Version.0") {
        throw "Published ADsum5.exe has FileVersion $PublishedFileVersion; expected $Version.0."
    }

    Copy-Item -LiteralPath $SetupScriptPath -Destination (Join-Path $PublishDirectory "setup_moss_runtime.ps1") -Force
    Copy-Item -LiteralPath $GuidePath -Destination (Join-Path $PublishDirectory "README.md") -Force
    Copy-Item -LiteralPath (Join-Path $Root "LICENSE") -Destination (Join-Path $PublishDirectory "LICENSE") -Force
    Copy-Item -LiteralPath $NAudioLicensePath -Destination (Join-Path $PublishDirectory "NAudio-LICENSE.txt") -Force

    # Ship the license and third-party notices for this build's actual runtime.
    $AssetsPath = Join-Path (Split-Path -Parent $ProjectPath) "obj\project.assets.json"
    $Assets = Get-Content -LiteralPath $AssetsPath -Raw | ConvertFrom-Json
    $Packs = $Assets.project.frameworks.PSObject.Properties.Value.downloadDependencies
    Copy-Item -LiteralPath (Join-Path $Root "scripts\Sync-Transcripts.ps1") -Destination $PublishDirectory
    Copy-Item -LiteralPath (Join-Path $Root "docs\transcript-sync.md") -Destination $PublishDirectory
    $Runtime = $Packs | Where-Object { $_.name -eq "Microsoft.NETCore.App.Runtime.win-x64" }
    $RuntimeVersion = ($Runtime.version.TrimStart('[') -split ',')[0]
    $RuntimeDirectory = Join-Path $Assets.project.restore.packagesPath "microsoft.netcore.app.runtime.win-x64\$RuntimeVersion"
    Copy-Item -LiteralPath (Join-Path $RuntimeDirectory "LICENSE.TXT") -Destination (Join-Path $PublishDirectory "dotnet-LICENSE.txt")
    Copy-Item -LiteralPath (Join-Path $RuntimeDirectory "THIRD-PARTY-NOTICES.TXT") -Destination (Join-Path $PublishDirectory "dotnet-NOTICES.txt")

    $ForbiddenModelFiles = Get-ChildItem -LiteralPath $PublishDirectory -Recurse -File | Where-Object {
        $_.Extension -in @(".safetensors", ".bin", ".pt", ".pth", ".ckpt")
    }
    if ($ForbiddenModelFiles) {
        $ForbiddenList = ($ForbiddenModelFiles.FullName -join [Environment]::NewLine)
        throw "Model weights must not be embedded in the release ZIP. Found:$([Environment]::NewLine)$ForbiddenList"
    }


    $ForbiddenCacheFiles = Get-ChildItem -LiteralPath $PublishDirectory -Recurse -File | Where-Object {
        $_.Extension -eq ".pyc" -or $_.FullName -match "[\\/]__pycache__[\\/]"
    }
    if ($ForbiddenCacheFiles) {
        $ForbiddenList = ($ForbiddenCacheFiles.FullName -join [Environment]::NewLine)
        throw "Python cache files must not be embedded in the release ZIP. Found:$([Environment]::NewLine)$ForbiddenList"
    }

    Add-Type -AssemblyName System.IO.Compression.FileSystem
    # Validate in staging before replacing any earlier build. Keep every file
    # under a versioned folder, even when extracting beside ADsum 4.1.
    [System.IO.Compression.ZipFile]::CreateFromDirectory(
        $PublishDirectory, $StagedZip, [System.IO.Compression.CompressionLevel]::Optimal, $true)
    $Archive = [System.IO.Compression.ZipFile]::OpenRead($StagedZip)
    try {
        $EntryNames = @($Archive.Entries | ForEach-Object {
            $name = $_.FullName.Replace("\", "/")
            if (-not $name.StartsWith("$BundleName/")) { throw "File outside the versioned folder: $name" }
            $name.Substring($BundleName.Length + 1)
        })
        $RequiredEntries = @(
            "ADsum5.exe",
            "Sync-Transcripts.ps1",
            "transcript-sync.md",
            "Moss/local_speech_worker.py",
            "Moss/requirements.txt",
            "setup_moss_runtime.ps1",
            "Inter-OFL.txt",
            "NAudio-LICENSE.txt",
            "dotnet-LICENSE.txt",
            "dotnet-NOTICES.txt",
            "README.md",
            "LICENSE"
        )
        $MissingEntries = @($RequiredEntries | Where-Object { $_ -notin $EntryNames })
        if ($MissingEntries) {
            throw "Release ZIP is missing required entries: $($MissingEntries -join ', ')"
        }

        # Allow only the checked release files. This also excludes local
        # settings, .env files, private recordings, weights and caches.
        $ForbiddenEntries = @($EntryNames | Where-Object { $_ -notin $RequiredEntries })
        if ($ForbiddenEntries) {
            throw "Release ZIP contains forbidden entries: $($ForbiddenEntries -join ', ')"
        }
    }
    finally {
        $Archive.Dispose()
    }

    $Hash = (Get-FileHash -LiteralPath $StagedZip -Algorithm SHA256).Hash.ToLowerInvariant()
    $HashLine = "$Hash  $ArtifactName$([Environment]::NewLine)"
    [System.IO.File]::WriteAllText("$StagedZip.sha256", $HashLine, [System.Text.UTF8Encoding]::new($false))
    Move-Item -LiteralPath $StagedZip -Destination $ZipPath -Force
    Move-Item -LiteralPath "$StagedZip.sha256" -Destination $ShaPath -Force

    Write-Host "Built $ZipPath"
    Write-Host "SHA-256 $Hash"
    Write-Host "Checksum file $ShaPath"
}
finally {
    if (Test-Path -LiteralPath $StageDirectory) {
        $resolvedStage = (Resolve-Path -LiteralPath $StageDirectory).Path
        $resolvedDist = (Resolve-Path -LiteralPath $DistDirectory).Path
        if ([IO.Path]::GetDirectoryName($resolvedStage) -ne $resolvedDist -or
            [IO.Path]::GetFileName($resolvedStage) -notmatch '^\.publish-[0-9a-f]{32}$' -or
            ((Get-Item -LiteralPath $resolvedStage -Force).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw 'Unexpected publish staging path. No directory was removed.'
        }
        Remove-Item -LiteralPath $resolvedStage -Recurse -Force
    }
}
