# Run only on an ephemeral Windows runner without a previous Buzz installation.
param([Parameter(Mandatory)][ValidatePattern('^[0-9]+\.[0-9]+\.[0-9]+$')][string]$Version)
$ErrorActionPreference = 'Stop'
if ($env:SMOKE_RUNNER -ne 'github-hosted' -or $env:RUNNER_OS -ne 'Windows') {
    throw 'Installer check requires a fresh GitHub-hosted Windows runner'
}
$name = "Buzz-$Version-windows.exe"
$installer = Get-Item -LiteralPath "package\$name"
$hash = (Get-FileHash -LiteralPath $installer.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
if ((Get-Content package\SHA256SUMS.txt -Raw).TrimEnd() -cne "$hash  $name") {
    throw 'Installer checksum mismatch'
}
$root = Join-Path $env:RUNNER_TEMP 'Buzz smoke'
$app = Join-Path $root 'Buzz.exe'
$setup = Start-Process -FilePath $installer.FullName -Wait -PassThru -ArgumentList (
    "/SP- /CURRENTUSER /VERYSILENT /SUPPRESSMSGBOXES /NORESTART /NOICONS /DIR=""$root"""
)
if ($setup.ExitCode -ne 0) { throw "Setup failed with code $($setup.ExitCode)" }
foreach ($file in @('Buzz.exe', '_internal\PyQt6\Qt6\plugins\platforms\qwindows.dll',
                     '_internal\PyQt6\Qt6\plugins\sqldrivers\qsqlite.dll')) {
    if (-not (Test-Path -LiteralPath (Join-Path $root $file) -PathType Leaf)) {
        throw "Missing installed file $file"
    }
}
& "$root\_internal\native\windows\buzz-windows-audio-capture.exe" --self-test
if ($LASTEXITCODE -ne 0) { throw 'Installed audio helper failed' }

$env:BUZZ_DISABLE_TELEMETRY = '1'
$env:BUZZ_DISABLE_UPDATE_CHECK = '1'
$env:BUZZ_FORCE_CPU = 'true'
$env:HF_HUB_OFFLINE = '1'
$process = Start-Process -FilePath $app -WorkingDirectory $root -PassThru
try {
    $deadline = (Get-Date).AddSeconds(120)
    do {
        Start-Sleep -Seconds 1
        $process.Refresh()
        if ($process.HasExited) { throw "Buzz exited early with code $($process.ExitCode)" }
        if ((Get-Date) -gt $deadline) { throw 'Buzz main window did not appear' }
    } until ($process.MainWindowHandle -ne 0 -and $process.MainWindowTitle -eq 'Buzz' -and $process.Responding)
    if (-not $process.CloseMainWindow() -or -not $process.WaitForExit(30000) -or $process.ExitCode -ne 0) {
        throw 'Buzz did not close cleanly'
    }
} finally {
    if (-not $process.HasExited) { $process.Kill() }
}
