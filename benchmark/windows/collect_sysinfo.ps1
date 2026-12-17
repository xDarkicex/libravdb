param([string]$Path = '.')
$ErrorActionPreference = 'SilentlyContinue'
function Line($key, $value) { if ($null -eq $value -or (($value -is [string]) -and [string]::IsNullOrWhiteSpace($value))) { $value = 'N/A' }; "$key`t$(($value | Out-String).Trim() -replace '[\r\n]+', '; ')" }
$os = Get-CimInstance Win32_OperatingSystem
$cpu = Get-CimInstance Win32_Processor
Line 'OS' "$($os.Caption) $($os.Version)"
Line 'Kernel / architecture' "$($os.BuildNumber) $env:PROCESSOR_ARCHITECTURE"
Line 'CPU' $cpu.Name
Line 'CPU cores / threads' "$($cpu.NumberOfCores) / $($cpu.NumberOfLogicalProcessors)"
Line 'CPU frequency / governor / EPP' "$($cpu.CurrentClockSpeed) MHz; $(powercfg /getactivescheme)"
Line 'CPU temperature' ''
Line 'Power / profile' "$(Get-CimInstance Win32_Battery | Select-Object Status,EstimatedChargeRemaining | Out-String) $(powercfg /getactivescheme)"
Line 'Memory / swap' "total=$($os.TotalVisibleMemorySize) KiB free=$($os.FreePhysicalMemory) KiB; swap total=$($os.SizeStoredInPagingFiles) KiB free=$($os.FreeSpaceInPagingFiles) KiB"
Line 'Page faults / pressure' (Get-Counter '\Memory\Page Faults/sec').CounterSamples.CookedValue
Line 'Disk model' (Get-PhysicalDisk | Select-Object FriendlyName,MediaType,Size)
Line 'Filesystem' (Get-Volume | Select-Object DriveLetter,FileSystem)
Line 'CPU queue length' (Get-Counter '\System\Processor Queue Length').CounterSamples.CookedValue
Line 'CPU usage' (Get-Counter '\Processor(_Total)\% Processor Time').CounterSamples.CookedValue
Line 'Top CPU processes' (Get-Process | Sort-Object CPU -Descending | Select-Object -First 5 ProcessName,CPU)
Line 'Top IO processes' ''
Line 'Aggregate CPU counters' (Get-Counter '\Processor(_Total)\% Processor Time').CounterSamples.CookedValue
Line 'Aggregate IO counters' (Get-Counter '\PhysicalDisk(_Total)\Disk Bytes/sec').CounterSamples.CookedValue
