$ErrorActionPreference = 'Stop'
$tools = Join-Path $env:GITHUB_WORKSPACE '.tmp/tools'
New-Item -ItemType Directory -Force $tools | Out-Null
$archive = Join-Path $tools 'ccache.zip'
Invoke-WebRequest 'https://github.com/ccache/ccache/releases/download/v4.14.3/ccache-4.14.3-windows-x86_64.zip' -OutFile $archive
Expand-Archive $archive -DestinationPath $tools -Force
$binary = @(Get-ChildItem $tools -Recurse -Filter ccache.exe)
if ($binary.Count -ne 1) { throw 'Expected exactly one ccache executable' }
$binary[0].DirectoryName | Out-File $env:GITHUB_PATH -Encoding utf8 -Append
"CCACHE_DIR=$(Join-Path $env:GITHUB_WORKSPACE '.tmp/ccache')" | Out-File $env:GITHUB_ENV -Encoding utf8 -Append
"CCACHE_BASEDIR=$env:GITHUB_WORKSPACE" | Out-File $env:GITHUB_ENV -Encoding utf8 -Append
'CCACHE_COMPILERCHECK=content' | Out-File $env:GITHUB_ENV -Encoding utf8 -Append
'CCACHE_MAXSIZE=2G' | Out-File $env:GITHUB_ENV -Encoding utf8 -Append
& $binary[0].FullName --version
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
