[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [string]$OutputPath,
    [switch]$MeasureDisk
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$os = Get-CimInstance Win32_OperatingSystem
$cpu = Get-CimInstance Win32_Processor
$partition = Get-Partition -DriveLetter D
$disk = Get-Disk -Number $partition.DiskNumber
$volume = Get-Volume -DriveLetter D
$mediaType = 'unavailable'
$driveModel = (Get-CimInstance Win32_DiskDrive -Filter "Index=$($disk.Number)").Model
if ($driveModel) {
    $physical = @(Get-PhysicalDisk | Where-Object FriendlyName -eq $driveModel)
    if ($physical.Count -eq 1) { $mediaType = [string]$physical[0].MediaType }
}

function Get-ToolVersion([string]$Name, [string[]]$Arguments) {
    if (-not (Get-Command $Name -ErrorAction SilentlyContinue)) { return 'unavailable' }

    $lines = @(& $Name @Arguments)
    if ($LASTEXITCODE -ne 0) { return "failed (exit $LASTEXITCODE)" }
    return ($lines -join "`n").Trim()
}

$vswhere = Join-Path ([Environment]::GetFolderPath('ProgramFilesX86')) 'Microsoft Visual Studio\Installer\vswhere.exe'
$vsVersion = 'unavailable'
$msvcVersion = 'unavailable'
if (Test-Path -LiteralPath $vswhere) {
    $vsArgs = @('-latest', '-products', '*', '-requires', 'Microsoft.VisualStudio.Component.VC.Tools.x86.x64')
    $vsVersion = & $vswhere @vsArgs -property installationVersion
    $vsPath = & $vswhere @vsArgs -property installationPath
    if ($vsPath) {
        $versionFile = Join-Path $vsPath 'VC\Auxiliary\Build\Microsoft.VCToolsVersion.default.txt'
        if (Test-Path -LiteralPath $versionFile) {
            $toolset = (Get-Content -LiteralPath $versionFile -Raw).Trim()
            $compilerPath = Join-Path $vsPath "VC\Tools\MSVC\$toolset\bin\Hostx64\x64\cl.exe"
            if (Test-Path -LiteralPath $compilerPath) {
                $msvcVersion = (Get-Item -LiteralPath $compilerPath).VersionInfo.ProductVersion
            }
        }
    }
}

$throughput = @{ status = 'not_run' }
if ($MeasureDisk) {
    $probe = Join-Path $projectRoot ('.disk-probe-' + [guid]::NewGuid() + '.tmp')
    $buffer = New-Object byte[] (1MB)
    $random = [Security.Cryptography.RandomNumberGenerator]::Create()
    try { $random.GetBytes($buffer) } finally { $random.Dispose() }

    $sizeMiB = 32
    $options = [IO.FileOptions]::DeleteOnClose -bor [IO.FileOptions]::WriteThrough
    $stream = [IO.FileStream]::new($probe, [IO.FileMode]::CreateNew, [IO.FileAccess]::ReadWrite, [IO.FileShare]::None, $buffer.Length, $options)
    try {
        $timer = [Diagnostics.Stopwatch]::StartNew()
        for ($i = 0; $i -lt $sizeMiB; $i++) { $stream.Write($buffer, 0, $buffer.Length) }
        $stream.Flush($true)
        $timer.Stop()
        $writeSeconds = $timer.Elapsed.TotalSeconds

        $stream.Position = 0
        $timer.Restart()
        $totalRead = 0
        while (($read = $stream.Read($buffer, 0, $buffer.Length)) -gt 0) { $totalRead += $read }
        $timer.Stop()
        if ($totalRead -ne $sizeMiB * 1MB) { throw 'A leitura do diagnóstico ficou incompleta.' }

        $throughput = @{
            status = 'measured'
            sizeMiB = $sizeMiB
            writeMiBPerSecond = [math]::Round($sizeMiB / $writeSeconds, 2)
            readMiBPerSecond = [math]::Round($sizeMiB / $timer.Elapsed.TotalSeconds, 2)
            method = 'Leitura sequencial sujeita ao cache. Escrita sequencial com WriteThrough e Flush(true).'
        }
    } finally {
        $stream.Dispose()
    }
}

$report = [ordered]@{
    measuredUtc = [datetime]::UtcNow.ToString('o')
    windows = $os | Select-Object Caption, Version, BuildNumber, OSArchitecture
    cpu = $cpu | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors
    ram = @{ totalMiB = [math]::Round($os.TotalVisibleMemorySize / 1KB); availableMiB = [math]::Round($os.FreePhysicalMemory / 1KB) }
    gpu = Get-ToolVersion 'nvidia-smi' @('--query-gpu=name,driver_version,memory.total,memory.free,compute_cap', '--format=csv')
    diskD = @{ model = $driveModel; busType = [string]$disk.BusType; mediaType = $mediaType; fileSystem = $volume.FileSystem; totalGiB = [math]::Round($volume.Size / 1GB, 2); freeGiB = [math]::Round($volume.SizeRemaining / 1GB, 2); throughput = $throughput }
    tools = @{
        git = Get-ToolVersion 'git' @('--version')
        cmake = Get-ToolVersion 'cmake' @('--version')
        ninja = Get-ToolVersion 'ninja' @('--version')
        cuda = Get-ToolVersion 'nvcc' @('--version')
        visualStudio = $vsVersion
        msvcX64 = $msvcVersion
    }
}
$report | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $OutputPath -Encoding UTF8
