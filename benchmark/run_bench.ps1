$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')
go run ./benchmark/cmd/report @args
exit $LASTEXITCODE
