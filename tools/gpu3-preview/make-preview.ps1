# Build the Simutrans SDL3 / SDL_GPU Windows preview package.
#
# This script only COPIES. It does not build the executable and it does not
# touch a single line of renderer or shader source: packaging that could change
# what is rendered would make the validation that preceded it worthless.
#
# What it does do is refuse to run on the wrong tree. The package claims to be a
# particular freeze, so the freeze is checked - commit, tag and a clean working
# tree - before anything is copied.
#
# Usage, from the repository root:
#   pwsh -File tools\gpu3-preview\make-preview.ps1 -BuildDir build-preview1
[CmdletBinding()]
param(
	[string]$BuildDir  = "build-demo4",
	[string]$Tag       = "demo-4",
	[string]$Commit    = "",          # empty: resolved from $Tag
	[string]$SvnBase   = "r12194",
	[string]$GitBase   = "ce3f3071834ac3002937385a21172b5532f341c0",
	[string]$Version   = "Demo 4",
	[string]$OutDir    = "dist",
	[switch]$SkipGitCheck
)

$ErrorActionPreference = "Stop"
$repo = (Resolve-Path "$PSScriptRoot\..\..").Path
$name = "Simutrans-SDL3-GPU3-Demo-4-Windows-x64"
$stage = Join-Path $repo "$OutDir\$name"
$zip   = Join-Path $repo "$OutDir\$name.zip"

# ---------------------------------------------------------------- the freeze
if (-not $SkipGitCheck) {
	Push-Location $repo
	$head = (& git rev-parse HEAD).Trim()
	# Only TRACKED changes matter: build directories and installed paksets are
	# untracked by design and their presence says nothing about the source.
	$dirty = @(& git status --porcelain --untracked-files=no)
	# A release cannot carry its own commit hash as a default - the hash does not
	# exist until the commit does. So when -Commit is not given, the expected
	# revision is resolved from the tag, which is what the package claims to be.
	# The check itself is unchanged: package this exact revision or nothing.
	if ($Commit -eq "") {
		$Commit = (& git rev-parse "$Tag^{commit}" 2>$null)
		if ($LASTEXITCODE -ne 0 -or -not $Commit) { Pop-Location; throw "tag $Tag does not exist - tag the freeze before packaging." }
		$Commit = $Commit.Trim()
	}
	Pop-Location
	if ($head -ne $Commit) { throw "HEAD is $head, expected $Commit ($Tag). Refusing to package a different revision." }
	if ($dirty.Count -gt 0) { throw "tracked files are modified:`n$($dirty -join "`n")`nRefusing to package a dirty tree." }
	Write-Host "freeze OK: $Commit ($Tag)"
}

$exe = Join-Path $repo "$BuildDir\simutrans\simutrans.exe"
if (-not (Test-Path $exe)) { throw "no executable at $exe - build Release first" }

$src = Join-Path $repo "simutrans"           # the runtime data of a normal install
$shaders = Join-Path $repo "src\simutrans\display\shaders\compiled"

if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
New-Item -ItemType Directory -Force $stage | Out-Null

# ------------------------------------------------------------------ contents
#
# The file-type list is tools/distribute.sh's, which is what the project itself
# ships: .tab .mid .bdf .fnt .txt .pak .nut. Two additions, both deliberate:
#
#   .wav  the pakset's sound effects. distribute.sh drops them; a preview whose
#         whole point is manual play should not ship a silent game.
#   .sve  the scenario saves inside the pakset, and the one game this renderer
#         was validated against.
#
# and one subtraction: .sh, a build helper that has no business in a package.
$patterns = @("*.tab", "*.mid", "*.bdf", "*.fnt", "*.txt", "*.pak", "*.nut", "*.wav")

# Directories of a normal install that the game needs to run.
$dirs = @("config", "font", "text", "themes", "script", "ai", "music", "pak")

foreach ($d in $dirs) {
	$from = Join-Path $src $d
	if (-not (Test-Path $from)) { throw "missing runtime directory $from" }
	foreach ($f in Get-ChildItem -Recurse -File -Path $from -Include $patterns) {
		$rel = $f.FullName.Substring($src.Length + 1)
		$dst = Join-Path $stage $rel
		New-Item -ItemType Directory -Force (Split-Path $dst) | Out-Null
		Copy-Item $f.FullName $dst
	}
}

# The scenario saves inside the pakset, which the tutorial needs.
foreach ($f in Get-ChildItem -Recurse -File -Path (Join-Path $src "pak") -Filter "*.sve") {
	$rel = $f.FullName.Substring($src.Length + 1)
	$dst = Join-Path $stage $rel
	New-Item -ItemType Directory -Force (Split-Path $dst) | Out-Null
	Copy-Item $f.FullName $dst
}

# The one save the renderer was validated against, where the game looks for it.
New-Item -ItemType Directory -Force (Join-Path $stage "save") | Out-Null
Copy-Item (Join-Path $src "save\tutorial64.sve") (Join-Path $stage "save\tutorial64.sve")

# Notices, verbatim and unedited. Named one by one rather than by wildcard so
# that a stray problem_report.txt or a personal note cannot ride along.
foreach ($n in @("copyright.txt", "license.txt", "license_squirrel.txt", "readme.txt", "history.txt", "thanks.txt")) {
	$p = Join-Path $src $n
	if (Test-Path $p) { Copy-Item $p (Join-Path $stage $n) }
}

# The executable and the shaders it looks for in ".\shaders" relative to the
# working directory - which is why every launcher does cd /d "%~dp0".
Copy-Item $exe (Join-Path $stage "simutrans.exe")
New-Item -ItemType Directory -Force (Join-Path $stage "shaders") | Out-Null
Copy-Item "$shaders\*" (Join-Path $stage "shaders")

foreach ($n in @("Start-Software.bat", "Start-D3D12.bat", "Start-Vulkan.bat",
                 "Diagnostics-D3D12.bat", "Diagnostics-Vulkan.bat",
                 "README.txt", "KNOWN_ISSUES.txt")) {
	Copy-Item (Join-Path $PSScriptRoot $n) (Join-Path $stage $n)
}

# ------------------------------------------------------------------- VERSION
$built = (Get-Item $exe).LastWriteTime.ToString("yyyy-MM-dd HH:mm:ss")
@"
Simutrans SDL3 / GPU Renderer

Demo: $Version
Release tag: $Tag
Release commit: $Commit
Upstream SVN base: $SvnBase
Upstream Git mirror: $GitBase

Platform: Windows x64
Executable built: $built
GPU backends:
- Direct3D 12
- Vulkan
Reference renderer: software (unchanged Simutrans)

Experimental build.
Not an official Simutrans release.
Not code-signed.
"@ | Set-Content (Join-Path $stage "VERSION.txt") -Encoding ascii

# ------------------------------------------------- manifest and check-sums
#
# The manifest is the reproducibility record: two people who build this package
# from the same freeze should be able to diff it. It is written before the ZIP,
# and the ZIP's own checksum goes beside the package rather than inside it,
# because a file cannot contain its own archive's hash.
$rows = @()
foreach ($f in Get-ChildItem -Recurse -File $stage | Sort-Object FullName) {
	$rel = $f.FullName.Substring($stage.Length + 1).Replace("\", "/")
	$rows += [pscustomobject]@{
		path   = $rel
		bytes  = $f.Length
		sha256 = (Get-FileHash $f.FullName -Algorithm SHA256).Hash.ToLower()
	}
}
$manifest = Join-Path $stage "MANIFEST.txt"
# Built in memory and written once: Add-Content in a loop reopens the file per
# line and collides with its own still-open handle.
$lines = @("# path  bytes  sha256")
foreach ($r in $rows) { $lines += ("{0}  {1}  {2}" -f $r.path, $r.bytes, $r.sha256) }

$exeHash = (Get-FileHash (Join-Path $stage "simutrans.exe") -Algorithm SHA256).Hash.ToLower()
@"
# SHA-256, lowercase hex.
# The archive's own checksum is written beside the archive, in
# $name.zip.sha256 - a file cannot contain the hash of the archive that
# contains it.
$exeHash  simutrans.exe
"@ | Set-Content (Join-Path $stage "SHA256SUMS.txt") -Encoding ascii

# The manifest would list itself and SHA256SUMS.txt with the values they had
# before they were written, which would be a lie. Both are left out instead.
$lines | Where-Object { $_ -notmatch "^(MANIFEST|SHA256SUMS)\.txt " } | Set-Content $manifest -Encoding ascii

# ----------------------------------------------------------------------- ZIP
if (Test-Path $zip) { Remove-Item $zip }
Compress-Archive -Path $stage -DestinationPath $zip -CompressionLevel Optimal
$zipHash = (Get-FileHash $zip -Algorithm SHA256).Hash.ToLower()
"$zipHash  $name.zip" | Set-Content "$zip.sha256" -Encoding ascii

$uncompressed = (Get-ChildItem -Recurse -File $stage | Measure-Object Length -Sum).Sum
[pscustomobject]@{
	package      = $stage
	zip          = $zip
	files        = $rows.Count
	uncompressed = $uncompressed
	zip_bytes    = (Get-Item $zip).Length
	exe_bytes    = (Get-Item (Join-Path $stage "simutrans.exe")).Length
	exe_sha256   = $exeHash
	zip_sha256   = $zipHash
}
