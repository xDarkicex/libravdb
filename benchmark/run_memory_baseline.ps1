# Run from the repository root. Builds both versions from the same source.
param([int]$Pairs = 6, [string]$Output = "memory-baseline.csv", [switch]$LongReads, [switch]$GetBursts)
$ErrorActionPreference = 'Stop'
$previousIndex = $env:LIBRAVDB_BASELINE
$previousRows = $env:LIBRAVDB_ROWS
$previousLongReads = $env:LIBRAVDB_BASELINE_LONG_READS
$previousGetBursts = $env:LIBRAVDB_BASELINE_GET_BURSTS
if ($LongReads -and $GetBursts) { throw "Choose one read mode" }
if ($Pairs -lt 1 -or (Test-Path $Output)) { throw "Specify a positive pair count and a new output file" }
$work = New-Item -ItemType Directory -Path (Join-Path ([IO.Path]::GetTempPath()) ("libra-" + [guid]::NewGuid()))
try {
    $env:LIBRAVDB_BASELINE_LONG_READS = [int]$LongReads.IsPresent
    $env:LIBRAVDB_BASELINE_GET_BURSTS = [int]$GetBursts.IsPresent
    $fixtures = 'flat:10000','hnsw:10000','flat:100000'
    $phases = 9
    if ($GetBursts) {
        $fixtures = @('flat:100000')
        $phases = 3
    } elseif ($LongReads) {
        $fixtures = 'flat:10000','hnsw:10000'
        $phases = 3
    }
    foreach ($version in 'v1.3.0','v1.4.1') {
        $mod = Join-Path $work "$version.mod"
        Copy-Item go.mod $mod
        Copy-Item go.sum (Join-Path $work "$version.sum")
        go mod edit "-modfile=$mod" "-require=github.com/xDarkicex/memory@$version"
        if ($LASTEXITCODE) { throw "Cannot set $version" }
        go test -mod=mod "-modfile=$mod" -c -o (Join-Path $work "$version.exe") ./benchmark/cmd/report
        if ($LASTEXITCODE) { throw "Cannot build $version" }
        $selected = go list -m "-modfile=$mod" github.com/xDarkicex/memory
        if ($selected -ne "github.com/xDarkicex/memory $version") { throw "Unexpected module $selected" }
    }
    foreach ($pair in 1..$Pairs) {
        $order = 'v1.3.0','v1.4.1'
        if ($pair % 2 -eq 0) { [array]::Reverse($order) }
        foreach ($fixture in $fixtures) {
            $env:LIBRAVDB_BASELINE, $env:LIBRAVDB_ROWS = $fixture.Split(':')
            foreach ($version in $order) {
                Write-Host "Pair $pair $fixture $version"
                $lines = & (Join-Path $work "$version.exe") '-test.run=^TestMemoryBaseline$' '-test.v' '-test.timeout=15m'
                if ($LASTEXITCODE) { throw ($lines -join [Environment]::NewLine) }
                $results = $lines | Where-Object { $_.StartsWith('{') } | ConvertFrom-Json
                if ($results.Count -ne $phases) { throw "Incomplete fixture" }
                $results | Select-Object @{n='Pair';e={$pair}},@{n='Version';e={$version}},* |
                    Export-Csv -NoTypeInformation -Append -Path $Output
            }
        }
    }
} finally {
    $env:LIBRAVDB_BASELINE = $previousIndex
    $env:LIBRAVDB_ROWS = $previousRows
    $env:LIBRAVDB_BASELINE_LONG_READS = $previousLongReads
    $env:LIBRAVDB_BASELINE_GET_BURSTS = $previousGetBursts
    foreach ($file in Get-ChildItem -LiteralPath $work -File) { Remove-Item -LiteralPath $file.FullName }
    Remove-Item -LiteralPath $work.FullName
}
