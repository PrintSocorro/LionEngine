[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$ExePath,
    [Parameter(Mandatory=$true)][string]$ModelPath,
    [Parameter(Mandatory=$true)][string]$OracleDir,
    [Parameter(Mandatory=$true)][string]$PromptFile,
    [Parameter(Mandatory=$true)][string]$OutputDir,
    [string]$WorkingDirectory = '',
    [string]$LogDir = '',
    [ValidateRange(1,900)][int]$TotalTimeoutSec = 900,
    [ValidateRange(1,300)][int]$LoadTimeoutSec = 300,
    [ValidateRange(1,180)][int]$NoProgressTimeoutSec = 180,
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if (-not [Environment]::Is64BitProcess) {
    throw 'Execute este runner em PowerShell x64.'
}

function Resolve-ExistingFile([string]$Path, [string]$Label) {
    $resolved = Resolve-Path -LiteralPath $Path -ErrorAction Stop
    if ((Get-Item -LiteralPath $resolved.ProviderPath).PSIsContainer) {
        throw "$Label precisa ser arquivo: $Path"
    }
    return $resolved.ProviderPath
}

function Quote-WindowsArgument([string]$Value) {
    if ($null -eq $Value) { $Value = '' }
    if ($Value.Length -gt 0 -and $Value -notmatch '[\s"]') { return $Value }
    $builder = New-Object System.Text.StringBuilder
    [void]$builder.Append([char]34)
    $slashCount = 0
    foreach ($ch in $Value.ToCharArray()) {
        if ($ch -eq [char]92) {
            $slashCount++
            continue
        }
        if ($ch -eq [char]34) {
            if ($slashCount -gt 0) { [void]$builder.Append([string]::new([char]92, (2 * $slashCount) + 1)) }
            else { [void]$builder.Append([char]92) }
            [void]$builder.Append([char]34)
        }
        else {
            if ($slashCount -gt 0) { [void]$builder.Append([string]::new([char]92, $slashCount)) }
            [void]$builder.Append($ch)
        }
        $slashCount = 0
    }
    if ($slashCount -gt 0) { [void]$builder.Append([string]::new([char]92, 2 * $slashCount)) }
    [void]$builder.Append([char]34)
    return $builder.ToString()
}

$ExePath = Resolve-ExistingFile $ExePath 'ExePath'
$ModelPath = Resolve-ExistingFile $ModelPath 'ModelPath'
$PromptFile = Resolve-ExistingFile $PromptFile 'PromptFile'
$OracleDir = (Resolve-Path -LiteralPath $OracleDir -ErrorAction Stop).ProviderPath
if (-not (Get-Item -LiteralPath $OracleDir).PSIsContainer) { throw "OracleDir precisa ser diretorio: $OracleDir" }
$OracleLogits = Resolve-ExistingFile (Join-Path $OracleDir 'fox.f32') 'Oracle fox.f32'
$OracleRows = Resolve-ExistingFile (Join-Path $OracleDir 'fox.tsv') 'Oracle fox.tsv'
$OutputDir = [IO.Path]::GetFullPath($OutputDir)
if (-not $WorkingDirectory) { $WorkingDirectory = (Resolve-Path (Join-Path $PSScriptRoot '..')).ProviderPath }
$WorkingDirectory = (Resolve-Path -LiteralPath $WorkingDirectory -ErrorAction Stop).ProviderPath
if (-not $LogDir) { $LogDir = Join-Path 'D:\logs' ('le005-e-cuda-output-' + (Get-Date -Format 'yyyyMMdd-HHmmss')) }
$LogDir = [IO.Path]::GetFullPath($LogDir)
if (Test-Path -LiteralPath $OutputDir) { throw "OutputDir precisa ser novo para preservar artefatos: $OutputDir" }
if (Test-Path -LiteralPath $LogDir) { throw "LogDir precisa ser novo para preservar logs: $LogDir" }

$argValues = @('--moe-output-cuda', $ModelPath, $OracleDir, $OutputDir)
$argumentLine = (($argValues | ForEach-Object { Quote-WindowsArgument ([string]$_) }) -join ' ')
$jobLimitBytes = [UInt64](14 * 1024 * 1024 * 1024)
$wsLimitBytes = [UInt64](10 * 1024 * 1024 * 1024)
$privateCommitAbortBytes = [UInt64](18 * 1024 * 1024 * 1024)
$swapLimitBytes = [UInt64](1 * 1024 * 1024 * 1024)
$vramLimitMB = 2048
$monitorIntervalMs = 250
$loadThresholdBytes = [UInt64](500 * 1024 * 1024)
$wsGrowthThresholdBytes = [UInt64](64 * 1024 * 1024)

if ($DryRun) {
    Write-Output 'DRY RUN: nenhum processo será iniciado e nenhum modelo será lido.'
    Write-Output ("Executable: {0}" -f $ExePath)
    Write-Output ("Arguments:  {0}" -f $argumentLine)
    Write-Output ("WorkingDir: {0}" -f $WorkingDirectory)
    Write-Output 'PATH: unchanged; the replay runs CPU first, then CUDA output projection.'
    Write-Output ("Job cap: {0:N2} GiB; total timeout: {1}s; load timeout: {2}s; no-progress: {3}s; LionEngine CPU x CUDA output only." -f ($jobLimitBytes / 1GB), $TotalTimeoutSec, $LoadTimeoutSec, $NoProgressTimeoutSec)
    exit 0
}

$jobHelperSource = @'
using System;
using System.ComponentModel;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;

namespace E4.SafeRunner
{
    public static class JobObjectApi
    {
        [StructLayout(LayoutKind.Sequential)]
        private struct BASIC_LIMIT_INFORMATION
        {
            public long PerProcessUserTimeLimit;
            public long PerJobUserTimeLimit;
            public uint LimitFlags;
            public UIntPtr MinimumWorkingSetSize;
            public UIntPtr MaximumWorkingSetSize;
            public uint ActiveProcessLimit;
            public UIntPtr Affinity;
            public uint PriorityClass;
            public uint SchedulingClass;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct IO_COUNTERS
        {
            public ulong ReadOperationCount;
            public ulong WriteOperationCount;
            public ulong OtherOperationCount;
            public ulong ReadTransferCount;
            public ulong WriteTransferCount;
            public ulong OtherTransferCount;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct EXTENDED_LIMIT_INFORMATION
        {
            public BASIC_LIMIT_INFORMATION BasicLimitInformation;
            public IO_COUNTERS IoInfo;
            public UIntPtr ProcessMemoryLimit;
            public UIntPtr JobMemoryLimit;
            public UIntPtr PeakProcessMemoryUsed;
            public UIntPtr PeakJobMemoryUsed;
        }

        private const int JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS = 9;
        private const uint JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100;
        private const uint JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200;
        private const uint JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000;

        [DllImport("kernel32.dll", SetLastError=true, CharSet=CharSet.Unicode)]
        private static extern IntPtr CreateJobObject(IntPtr attributes, string name);
        [DllImport("kernel32.dll", SetLastError=true)]
        [return: MarshalAs(UnmanagedType.Bool)]
        private static extern bool SetInformationJobObject(IntPtr job, int infoClass, IntPtr info, int length);
        [DllImport("kernel32.dll", SetLastError=true)]
        [return: MarshalAs(UnmanagedType.Bool)]
        private static extern bool AssignProcessToJobObject(IntPtr job, IntPtr process);
        [DllImport("kernel32.dll", SetLastError=true)]
        [return: MarshalAs(UnmanagedType.Bool)]
        private static extern bool TerminateJobObject(IntPtr job, uint exitCode);
        [DllImport("kernel32.dll", SetLastError=true)]
        [return: MarshalAs(UnmanagedType.Bool)]
        private static extern bool CloseHandle(IntPtr handle);

        public static IntPtr CreateAndConfigureJob(ulong limitBytes)
        {
            IntPtr job = CreateJobObject(IntPtr.Zero, null);
            if (job == IntPtr.Zero) throw new Win32Exception(Marshal.GetLastWin32Error(), "CreateJobObject failed");
            EXTENDED_LIMIT_INFORMATION info = new EXTENDED_LIMIT_INFORMATION();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY | JOB_OBJECT_LIMIT_JOB_MEMORY | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            info.ProcessMemoryLimit = new UIntPtr(limitBytes);
            info.JobMemoryLimit = new UIntPtr(limitBytes);
            int size = Marshal.SizeOf(typeof(EXTENDED_LIMIT_INFORMATION));
            IntPtr memory = Marshal.AllocHGlobal(size);
            try
            {
                Marshal.StructureToPtr(info, memory, false);
                if (!SetInformationJobObject(job, JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS, memory, size))
                    throw new Win32Exception(Marshal.GetLastWin32Error(), "SetInformationJobObject failed");
                return job;
            }
            catch
            {
                CloseHandle(job);
                throw;
            }
            finally { Marshal.FreeHGlobal(memory); }
        }

        public static bool AssignProcess(IntPtr job, IntPtr process) { return AssignProcessToJobObject(job, process); }
        public static bool Terminate(IntPtr job, uint exitCode) { return job != IntPtr.Zero && TerminateJobObject(job, exitCode); }
        public static void Close(IntPtr job) { if (job != IntPtr.Zero) CloseHandle(job); }
    }

    public sealed class OutputCapture : IDisposable
    {
        private readonly object gate = new object();
        private readonly StreamWriter writer;
        private long bytes;
        private long lines;
        private long lastLineUtcTicks;
        private string lastLine = String.Empty;
        private string errorText = String.Empty;

        public OutputCapture(string path)
        {
            writer = new StreamWriter(new FileStream(path, FileMode.CreateNew, FileAccess.Write, FileShare.Read), new UTF8Encoding(false));
            writer.AutoFlush = true;
        }

        public void Attach(Process process, bool standardError)
        {
            if (standardError) process.ErrorDataReceived += HandleLine;
            else process.OutputDataReceived += HandleLine;
        }

        private void HandleLine(object sender, DataReceivedEventArgs e)
        {
            if (e.Data == null) return;
            lock (gate)
            {
                try
                {
                    string line = e.Data + Environment.NewLine;
                    writer.Write(line);
                    writer.Flush();
                    Interlocked.Add(ref bytes, Encoding.UTF8.GetByteCount(line));
                    Interlocked.Increment(ref lines);
                    lastLine = e.Data;
                    Interlocked.Exchange(ref lastLineUtcTicks, DateTime.UtcNow.Ticks);
                }
                catch (Exception ex) { errorText = ex.ToString(); }
            }
        }

        public long ByteCount { get { return Interlocked.Read(ref bytes); } }
        public long LineCount { get { return Interlocked.Read(ref lines); } }
        public long LastLineUtcTicks { get { return Interlocked.Read(ref lastLineUtcTicks); } }
        public string LastLine { get { lock (gate) { return lastLine; } } }
        public string ErrorText { get { lock (gate) { return errorText; } } }
        public void Dispose() { lock (gate) { writer.Dispose(); } }
    }
}
'@

$logDirCreated = $false
$outputDirCreated = $false
$jobHandle = [IntPtr]::Zero
$process = $null
$stdoutCapture = $null
$stderrCapture = $null
$baselineGpu = $null
$script:peakVramProcessOrDeltaMB = 0
$script:peakVramUsedMB = 0
$script:minVramFreeMB = 0
$script:peakWorkingSetBytes = 0
$script:peakPrivateBytes = 0
$events = New-Object System.Collections.ArrayList
$runStatus = 'IN_PROGRESS'
$abortReason = ''
$runnerExitCode = 1
$startUtc = [DateTime]::UtcNow
$stdoutLog = Join-Path $LogDir 'stdout.log'
$stderrLog = Join-Path $LogDir 'stderr.log'
$metricsLog = Join-Path $LogDir 'metrics.csv'
$eventsLog = Join-Path $LogDir 'events.json'
$summaryLog = Join-Path $LogDir 'summary.txt'

function Write-Event([string]$Action, [hashtable]$Details) {
    $record = [pscustomobject]@{ TimestampUTC = [DateTime]::UtcNow.ToString('o'); Action = $Action; Details = $Details }
    [void]$script:events.Add($record)
    $json = ConvertTo-Json -InputObject @($script:events.ToArray()) -Depth 7
    Set-Content -LiteralPath $eventsLog -Value $json -Encoding UTF8
}

function Get-SystemSample {
    $os = Get-CimInstance -ClassName Win32_OperatingSystem -ErrorAction Stop
    $pagefiles = @(Get-CimInstance -ClassName Win32_PageFileUsage -ErrorAction Stop)
    $pagefileUsedMB = 0
    if ($pagefiles.Count -gt 0) {
        $sum = ($pagefiles | Measure-Object -Property CurrentUsage -Sum).Sum
        if ($null -ne $sum) { $pagefileUsedMB = [double]$sum }
    }
    [pscustomobject]@{
        TotalPhysicalBytes = [UInt64]$os.TotalVisibleMemorySize * 1KB
        FreePhysicalBytes  = [UInt64]$os.FreePhysicalMemory * 1KB
        TotalCommitBytes   = [UInt64]$os.TotalVirtualMemorySize * 1KB
        FreeCommitBytes    = [UInt64]$os.FreeVirtualMemory * 1KB
        PagefileUsedBytes  = [UInt64]($pagefileUsedMB * 1MB)
    }
}

function Get-GpuSample([int]$TargetPid = 0) {
    if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { throw 'nvidia-smi indisponível; monitor VRAM obrigatório, abortando.' }
    $gpuLines = @(& nvidia-smi --query-gpu=memory.total,memory.free,memory.used --format=csv,noheader,nounits 2>$null)
    if ($LASTEXITCODE -ne 0 -or $gpuLines.Count -eq 0) { throw 'nvidia-smi não retornou a leitura de VRAM; abortando.' }
    [long]$total = 0; [long]$free = 0; [long]$used = 0
    foreach ($line in $gpuLines) {
        $parts = ([string]$line).Split(',')
        if ($parts.Count -lt 3) { throw "Leitura de VRAM inválida: $line" }
        $total += [long]$parts[0].Trim(); $free += [long]$parts[1].Trim(); $used += [long]$parts[2].Trim()
    }
    [long]$processUsed = -1
    if ($TargetPid -gt 0) {
        $computeLines = @(& nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits 2>$null)
        if ($LASTEXITCODE -eq 0) {
            [long]$found = 0; $hasProcess = $false
            foreach ($line in $computeLines) {
                $parts = ([string]$line).Split(',')
                if ($parts.Count -ge 2) {
                    [int]$pidValue = 0; [long]$memValue = 0
                    if ([int]::TryParse($parts[0].Trim(), [ref]$pidValue) -and [long]::TryParse($parts[1].Trim(), [ref]$memValue) -and $pidValue -eq $TargetPid) {
                        $found += $memValue; $hasProcess = $true
                    }
                }
            }
            if ($hasProcess) { $processUsed = $found }
        }
    }
    [pscustomobject]@{ TotalMB = $total; FreeMB = $free; UsedMB = $used; ProcessUsedMB = $processUsed }
}

try {
    Add-Type -TypeDefinition $jobHelperSource -Language CSharp -ErrorAction Stop
    New-Item -ItemType Directory -Path $LogDir -ErrorAction Stop | Out-Null
    $logDirCreated = $true
    New-Item -ItemType Directory -Path $OutputDir -ErrorAction Stop | Out-Null
    $outputDirCreated = $true
    Set-Content -LiteralPath $metricsLog -Value 'TimestampUTC,ElapsedSec,FreePhysicalBytes,FreeCommitBytes,PagefileUsedBytes,ProcWorkingSetBytes,ProcPrivateBytes,VramTotalMB,VramFreeMB,VramUsedMB,VramProcessOrDeltaMB,Action' -Encoding UTF8

    $modelItem = Get-Item -LiteralPath $ModelPath
    $promptItem = Get-Item -LiteralPath $PromptFile
    $oracleItem = Get-Item -LiteralPath $OracleLogits
    if ($modelItem.Length -ne 18556686240) { throw "Tamanho do modelo divergente: $($modelItem.Length)" }
    if ($promptItem.Length -ne 24) { throw "Tamanho do prompt divergente: $($promptItem.Length)" }
    if ($oracleItem.Length -ne 3038720) { throw "Tamanho do oraculo divergente: $($oracleItem.Length)" }
    $modelHash = (Get-FileHash -LiteralPath $ModelPath -Algorithm SHA256).Hash
    $promptHash = (Get-FileHash -LiteralPath $PromptFile -Algorithm SHA256).Hash
    $oracleHash = (Get-FileHash -LiteralPath $OracleLogits -Algorithm SHA256).Hash
    $exeHash = (Get-FileHash -LiteralPath $ExePath -Algorithm SHA256).Hash
    if ($modelHash -ne '642A1EDA167DB5F55DE673CBD19FD8B4AAC69C766D01BDBEAF5820F457C7790D') { throw "SHA-256 do modelo divergente: $modelHash" }
    if ($promptHash -ne '77D0501E6CDAAF8B9688DE1E75FF93D82317A493089F38B74B776C3A57693861') { throw "SHA-256 do prompt divergente: $promptHash" }
    if ($oracleHash -ne 'ED413C13BFF8E14B19296C331380E3D1A9FCF65A03C5D8853CBB885D4B27D6A0') { throw "SHA-256 do oraculo divergente: $oracleHash" }
    $baselineSystem = Get-SystemSample
    $baselineGpu = Get-GpuSample
    [long]$script:peakVramProcessOrDeltaMB = 0
    [long]$script:peakVramUsedMB = $baselineGpu.UsedMB
    [long]$script:minVramFreeMB = $baselineGpu.FreeMB
    [UInt64]$script:peakWorkingSetBytes = 0
    [UInt64]$script:peakPrivateBytes = 0
    Write-Event 'BASELINE' @{
        ExePath = $ExePath; ExeSha256 = $exeHash; ModelPath = $ModelPath; ModelSha256 = $modelHash
        PromptFile = $PromptFile; PromptSha256 = $promptHash; OracleDir = $OracleDir; OracleFoxF32Sha256 = $oracleHash
        OracleRows = $OracleRows; OutputDir = $OutputDir; WorkingDirectory = $WorkingDirectory
        TotalPhysicalBytes = $baselineSystem.TotalPhysicalBytes; FreePhysicalBytes = $baselineSystem.FreePhysicalBytes
        TotalCommitBytes = $baselineSystem.TotalCommitBytes; FreeCommitBytes = $baselineSystem.FreeCommitBytes
        PagefileUsedBytes = $baselineSystem.PagefileUsedBytes; VramTotalMB = $baselineGpu.TotalMB
        VramFreeMB = $baselineGpu.FreeMB; VramUsedMB = $baselineGpu.UsedMB; JobLimitBytes = $jobLimitBytes
        TotalTimeoutSec = $TotalTimeoutSec; LoadTimeoutSec = $LoadTimeoutSec; NoProgressTimeoutSec = $NoProgressTimeoutSec
        MonitorIntervalMs = $monitorIntervalMs; Backend = 'LionEngine CPU forward, then CUDA output.weight only; experts/router/attention/KV stay CPU'
    }

    $jobHandle = [E4.SafeRunner.JobObjectApi]::CreateAndConfigureJob([UInt64]$jobLimitBytes)
    if ($jobHandle -eq [IntPtr]::Zero) { throw 'CreateAndConfigureJob retornou handle nulo; falha fechada.' }
    Write-Event 'JOB_CREATED' @{ JobHandle = $jobHandle.ToInt64(); CommitLimitBytes = $jobLimitBytes; KillOnJobClose = $true }

    $startInfo = New-Object System.Diagnostics.ProcessStartInfo
    $startInfo.FileName = $ExePath
    $startInfo.Arguments = $argumentLine
    $startInfo.WorkingDirectory = $WorkingDirectory
    $startInfo.UseShellExecute = $false
    $startInfo.CreateNoWindow = $true
    $startInfo.RedirectStandardOutput = $true
    $startInfo.RedirectStandardError = $true
    $startInfo.EnvironmentVariables['PATH'] = $env:PATH

    $stdoutCapture = [E4.SafeRunner.OutputCapture]::new($stdoutLog)
    $stderrCapture = [E4.SafeRunner.OutputCapture]::new($stderrLog)
    $process = New-Object System.Diagnostics.Process
    $process.StartInfo = $startInfo
    if (-not $process.Start()) { throw 'Process.Start retornou false.' }
    $processStartUtc = [DateTime]::UtcNow

    if (-not [E4.SafeRunner.JobObjectApi]::AssignProcess($jobHandle, $process.Handle)) {
        $win32 = [Runtime.InteropServices.Marshal]::GetLastWin32Error()
        try { $process.Kill() } catch {}
        throw "AssignProcessToJobObject falhou ($win32); processo terminado antes do monitor."
    }
    Write-Event 'PROCESS_STARTED' @{ Pid = $process.Id; ExePath = $ExePath; Arguments = $argumentLine; JobLimitBytes = $jobLimitBytes }
    $stdoutCapture.Attach($process, $false)
    $stderrCapture.Attach($process, $true)
    $process.BeginOutputReadLine()
    $process.BeginErrorReadLine()

    $loadPhase = $true
    $loadStartUtc = $processStartUtc
    $lastProgressUtc = $processStartUtc
    [UInt64]$wsAtLastProgress = 0
    [long]$lastOutputLines = 0
    $swapAboveSince = [DateTime]::MinValue
    $lastAction = 'RUNNING'

    while (-not $process.HasExited -and -not $abortReason) {
        $now = [DateTime]::UtcNow
        $elapsed = ($now - $processStartUtc).TotalSeconds
        $process.Refresh()
        [UInt64]$wsBytes = $process.WorkingSet64
        [UInt64]$privateBytes = $process.PrivateMemorySize64
        $system = Get-SystemSample
        $gpu = Get-GpuSample -TargetPid $process.Id
        [long]$gpuProcessOrDeltaMB = $gpu.ProcessUsedMB
        if ($gpuProcessOrDeltaMB -lt 0) { $gpuProcessOrDeltaMB = [Math]::Max(0, $gpu.UsedMB - $baselineGpu.UsedMB) }
        if ($gpuProcessOrDeltaMB -gt $script:peakVramProcessOrDeltaMB) { $script:peakVramProcessOrDeltaMB = $gpuProcessOrDeltaMB }
        if ($gpu.UsedMB -gt $script:peakVramUsedMB) { $script:peakVramUsedMB = $gpu.UsedMB }
        if ($gpu.FreeMB -lt $script:minVramFreeMB) { $script:minVramFreeMB = $gpu.FreeMB }
        if ($wsBytes -gt $script:peakWorkingSetBytes) { $script:peakWorkingSetBytes = $wsBytes }
        if ($privateBytes -gt $script:peakPrivateBytes) { $script:peakPrivateBytes = $privateBytes }

        if ($elapsed -ge $TotalTimeoutSec) { $abortReason = "TOTAL_TIMEOUT_${TotalTimeoutSec}s" }
        elseif ($loadPhase -and $wsBytes -ge $loadThresholdBytes) {
            $loadPhase = $false; $lastProgressUtc = $now; $wsAtLastProgress = $wsBytes
            $lastAction = 'LOAD_PHASE_COMPLETE'
            Write-Event 'LOAD_PHASE_COMPLETE' @{ ElapsedSec = [Math]::Round($elapsed, 3); WorkingSetBytes = $wsBytes }
        }
        elseif ($loadPhase -and ($now - $loadStartUtc).TotalSeconds -ge $LoadTimeoutSec) { $abortReason = "LOAD_TIMEOUT_${LoadTimeoutSec}s" }

        if (-not $loadPhase -and -not $abortReason) {
            $outputLines = $stdoutCapture.LineCount + $stderrCapture.LineCount
            if ($outputLines -gt $lastOutputLines) {
                $lastOutputLines = $outputLines; $lastProgressUtc = $now; $wsAtLastProgress = $wsBytes; $lastAction = 'OUTPUT_PROGRESS'
            }
            elseif ($wsBytes -ge ($wsAtLastProgress + $wsGrowthThresholdBytes)) {
                $wsAtLastProgress = $wsBytes; $lastProgressUtc = $now; $lastAction = 'WORKING_SET_PROGRESS'
            }
            elseif (($now - $lastProgressUtc).TotalSeconds -ge $NoProgressTimeoutSec) { $abortReason = "NO_REAL_PROGRESS_${NoProgressTimeoutSec}s" }
        }

        if (-not $abortReason -and $wsBytes -gt $wsLimitBytes) { $abortReason = 'WORKING_SET_LIMIT_10_GiB' }
        if (-not $abortReason -and $privateBytes -gt $privateCommitAbortBytes) { $abortReason = 'PRIVATE_COMMIT_LIMIT_18_GiB' }
        if (-not $abortReason -and $gpuProcessOrDeltaMB -gt $vramLimitMB) { $abortReason = 'VRAM_LIMIT_2_GiB' }
        if ($system.PagefileUsedBytes -gt $swapLimitBytes) {
            if ($swapAboveSince -eq [DateTime]::MinValue) { $swapAboveSince = $now }
            elseif (-not $abortReason -and ($now - $swapAboveSince).TotalSeconds -ge 60) { $abortReason = 'PAGEFILE_OVER_1_GiB_60s' }
        }
        else { $swapAboveSince = [DateTime]::MinValue }

        $line = '{0},{1:F3},{2},{3},{4},{5},{6},{7},{8},{9},{10},{11}' -f `
            $now.ToString('o'), $elapsed, $system.FreePhysicalBytes, $system.FreeCommitBytes, $system.PagefileUsedBytes,
            $wsBytes, $privateBytes, $gpu.TotalMB, $gpu.FreeMB, $gpu.UsedMB, $gpuProcessOrDeltaMB, $lastAction
        Add-Content -LiteralPath $metricsLog -Value $line -Encoding UTF8
        if ($abortReason) { break }
        Start-Sleep -Milliseconds $monitorIntervalMs
    }

    if ($abortReason) {
        $runStatus = 'ABORTED'
        Write-Event 'ABORT' @{ Reason = $abortReason; ElapsedSec = [Math]::Round(([DateTime]::UtcNow - $processStartUtc).TotalSeconds, 3) }
        [void][E4.SafeRunner.JobObjectApi]::Terminate($jobHandle, 124)
        try { if (-not $process.HasExited) { $process.Kill() } } catch {}
        $runnerExitCode = 124
    }

    $process.WaitForExit()
    if ($stdoutCapture.ErrorText -or $stderrCapture.ErrorText) { throw 'Falha ao persistir stdout/stderr: ' + $stdoutCapture.ErrorText + $stderrCapture.ErrorText }
    $processExitCode = $process.ExitCode
    if (-not $abortReason) {
        $runnerExitCode = $processExitCode
        if ($processExitCode -eq 0) { $runStatus = 'PASS' } else { $runStatus = 'PROCESS_FAILED' }
    }
    Write-Event 'PROCESS_EXITED' @{
        Pid = $process.Id; ProcessExitCode = $processExitCode; RunnerExitCode = $runnerExitCode; Status = $runStatus
        AbortReason = $abortReason; ElapsedSec = [Math]::Round(([DateTime]::UtcNow - $processStartUtc).TotalSeconds, 3)
        StdoutBytes = $stdoutCapture.ByteCount; StdoutLines = $stdoutCapture.LineCount; LastStdoutLine = $stdoutCapture.LastLine
        StderrBytes = $stderrCapture.ByteCount; StderrLines = $stderrCapture.LineCount; LastStderrLine = $stderrCapture.LastLine
    }
}
catch {
    $runStatus = if ($abortReason) { 'ABORTED' } else { 'FAILED' }
    if (-not $abortReason) { $abortReason = $_.Exception.Message }
    try { Write-Event 'ERROR' @{ Message = $_.Exception.Message; Status = $runStatus; AbortReason = $abortReason } } catch {}
    if ($process -and -not $process.HasExited) {
        try { [void][E4.SafeRunner.JobObjectApi]::Terminate($jobHandle, 1) } catch {}
        try { $process.Kill() } catch {}
        try { $process.WaitForExit() } catch {}
    }
    $runnerExitCode = 1
    Write-Error $_
}
finally {
    if ($process) { try { $process.WaitForExit() } catch {} }
    if ($stdoutCapture) { try { $stdoutCapture.Dispose() } catch {} }
    if ($stderrCapture) { try { $stderrCapture.Dispose() } catch {} }
    if ($jobHandle -ne [IntPtr]::Zero) { [E4.SafeRunner.JobObjectApi]::Close($jobHandle); $jobHandle = [IntPtr]::Zero }
    if ($logDirCreated) {
        $duration = ([DateTime]::UtcNow - $startUtc).TotalSeconds
        $finalGpu = $null
        if ($null -ne $baselineGpu) { try { $finalGpu = Get-GpuSample } catch {} }
        $finalVramDeltaMB = if ($null -ne $finalGpu) { [Math]::Max(0, $finalGpu.UsedMB - $baselineGpu.UsedMB) } else { -1 }
        $summary = @(
            'LE-005-E MoE CPU x CUDA output safe runner',
            ('Status: {0}' -f $runStatus),
            ('Runner exit code: {0}' -f $runnerExitCode),
            ('Abort/error: {0}' -f $abortReason),
            ('Duration: {0:N3}s' -f $duration),
            ('Job Object process/job commit limit: 14.00 GiB; KillOnJobClose=true'),
            ('VRAM baseline used MB: {0}; peak total used MB: {1}; minimum free MB: {2}' -f $(if ($null -ne $baselineGpu) { $baselineGpu.UsedMB } else { -1 }), $script:peakVramUsedMB, $script:minVramFreeMB),
            ('VRAM peak process-or-delta MB: {0}; final total delta MB: {1}' -f $script:peakVramProcessOrDeltaMB, $finalVramDeltaMB),
            ('Peak process working set bytes: {0}; peak private bytes: {1}' -f $script:peakWorkingSetBytes, $script:peakPrivateBytes),
            ('Abort thresholds: total {0}s; load {1}s; no real progress {2}s; WS 10 GiB; PrivateMemory 18 GiB; pagefile >1 GiB/60s; VRAM >2 GiB.' -f $TotalTimeoutSec, $LoadTimeoutSec, $NoProgressTimeoutSec),
            ('Monitor interval: {0}ms; real progress means stdout/stderr line or accumulated WS growth >=64 MiB.' -f $monitorIntervalMs),
            ('Stdout: {0}' -f $stdoutLog),
            ('Stderr: {0}' -f $stderrLog),
            ('Metrics: {0}' -f $metricsLog),
            ('Events: {0}' -f $eventsLog),
            ('Output: {0}' -f $OutputDir)
        )
        Set-Content -LiteralPath $summaryLog -Value $summary -Encoding UTF8
        try { Write-Event 'SUMMARY' @{ Status = $runStatus; RunnerExitCode = $runnerExitCode; AbortOrError = $abortReason; DurationSec = [Math]::Round($duration, 3); PeakVramProcessOrDeltaMB = $script:peakVramProcessOrDeltaMB; PeakVramUsedMB = $script:peakVramUsedMB; MinimumVramFreeMB = $script:minVramFreeMB; FinalVramDeltaMB = $finalVramDeltaMB; PeakWorkingSetBytes = $script:peakWorkingSetBytes; PeakPrivateBytes = $script:peakPrivateBytes } } catch {}
        Write-Output ($summary -join [Environment]::NewLine)
    }
}

exit $runnerExitCode
