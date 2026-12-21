#Requires -Version 5.1
<#
.SYNOPSIS
    Sync the mod into Steam Noita, open MLflow, launch the game, and train Stage 0.
.PARAMETER Stage
    Curriculum stage, 0 through 4. Default 0.
.PARAMETER Device
    Agent device: auto, cpu, mps, or cuda. Default cuda.
.PARAMETER NoitaDir
    Steam Noita install. The mod is copied to NoitaDir\mods\noita_rl.
.PARAMETER NoSync
    Pass --no-sync to uv run so a local CUDA torch is not replaced from uv.lock.
    Defaults to true. Pass -NoSync:$false to let uv sync.
#>
[CmdletBinding()]
param(
    [ValidateRange(0, 4)]
    [int]$Stage = 0,

    [ValidateSet("auto", "cpu", "mps", "cuda")]
    [string]$Device = "cuda",

    [string]$NoitaDir = "C:\Program Files (x86)\Steam\steamapps\common\Noita",

    [switch]$NoSync
)

if (-not $PSBoundParameters.ContainsKey("NoSync")) {
    $NoSync = $true
}

Set-StrictMode -Version 2.0
$ErrorActionPreference = "Stop"

$Repo = Split-Path -Parent $PSScriptRoot
$Source = Join-Path $Repo "mod"
$Destination = Join-Path $NoitaDir "mods\noita_rl"
$NoitaAppId = 881100

function Test-LocalPort {
    param([int]$Port)
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $wait = $client.BeginConnect("127.0.0.1", $Port, $null, $null)
        if (-not $wait.AsyncWaitHandle.WaitOne(300)) {
            return $false
        }
        $client.EndConnect($wait)
        return $true
    } catch {
        return $false
    } finally {
        $client.Close()
    }
}

function Wait-LocalPort {
    param(
        [int]$Port,
        [int]$TimeoutSec
    )
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    do {
        if (Test-LocalPort -Port $Port) { return }
        Start-Sleep -Milliseconds 250
    } while ((Get-Date) -lt $deadline)
    throw "Nothing accepted a connection on 127.0.0.1:${Port} within $TimeoutSec seconds"
}

function Get-UvPrefix {
    if ($NoSync) { return "uv run --no-sync" }
    return "uv run"
}

function Sync-NoitaMod {
    param(
        [string]$From,
        [string]$To
    )
    if (-not (Test-Path -LiteralPath (Join-Path $From "mod.xml"))) {
        throw "Mod source not found: $From"
    }
    $parent = Split-Path -Parent $To
    if (-not (Test-Path -LiteralPath $parent)) {
        New-Item -ItemType Directory -Force -Path $parent | Out-Null
    }
    if (Test-Path -LiteralPath $To) {
        Remove-Item -LiteralPath $To -Recurse -Force
    }
    Copy-Item -LiteralPath $From -Destination $To -Recurse
    $manifest = Join-Path $To "mod.xml"
    $text = [System.IO.File]::ReadAllText($manifest)
    $updated = $text.Replace(
        'request_no_api_restrictions="0"',
        'request_no_api_restrictions="1"'
    )
    if ($updated.IndexOf('request_no_api_restrictions="1"') -lt 0) {
        throw "Can't enable the file channel: no request_no_api_restrictions in $manifest"
    }
    $utf8 = New-Object System.Text.UTF8Encoding $false
    [System.IO.File]::WriteAllText($manifest, $updated, $utf8)
}

if (-not (Test-Path -LiteralPath $NoitaDir)) {
    throw "Noita directory not found: $NoitaDir"
}

Sync-NoitaMod -From $Source -To $Destination

Set-Location -LiteralPath $Repo

if (-not (Test-LocalPort -Port 5000)) {
    $mlflow = "$(Get-UvPrefix) mlflow ui --host 127.0.0.1 --port 5000"
    Start-Process -FilePath "powershell.exe" `
        -WorkingDirectory $Repo `
        -ArgumentList "-NoExit", "-NoProfile", "-Command", $mlflow
    # mlflow ui migrates mlflow.db on startup. Training must not migrate the same
    # new database at the same time.
    Wait-LocalPort -Port 5000 -TimeoutSec 30
}

$noita = Get-Process -Name "noita" -ErrorAction SilentlyContinue
if (-not $noita) {
    Start-Process "steam://rungameid/$NoitaAppId"
    $deadline = (Get-Date).AddSeconds(90)
    do {
        Start-Sleep -Seconds 1
        $noita = Get-Process -Name "noita" -ErrorAction SilentlyContinue
    } while ((-not $noita) -and ((Get-Date) -lt $deadline))
    if (-not $noita) {
        throw "Noita did not start within 90 seconds. Launch it from Steam, then run this script again."
    }
}

$env:ENVIRONMENT__KIND = "noita"
$env:AGENT__DEVICE = $Device
$env:ENVIRONMENT__N_ENVS = "1"
$env:CURRICULUM__STAGE = [string]$Stage
$env:NOITA_EXE = Join-Path $NoitaDir "noita.exe"

$train = @("run")
if ($NoSync) { $train += "--no-sync" }
$train += @("noita-rl", "train")
& uv @train
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
