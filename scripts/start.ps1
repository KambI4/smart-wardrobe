$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot)
$root = (Get-Location).Path
$runtime = Join-Path $root 'runtime'
New-Item -ItemType Directory -Force $runtime | Out-Null

function Check-Exit($step) {
    if ($LASTEXITCODE -ne 0) { throw "$step failed (exit $LASTEXITCODE)." }
}

function Install-Archive($url, $hash, $directory) {
    $archive = Join-Path $runtime "$directory.zip"
    curl.exe --fail --location --retry 3 --output $archive $url
    Check-Exit 'Download'
    if ((Get-FileHash $archive).Hash -ne $hash) { throw "Invalid checksum for $directory." }
    Expand-Archive -LiteralPath $archive -DestinationPath (Join-Path $runtime $directory) -Force
    Remove-Item -LiteralPath $archive
}

$lock = [IO.File]::Open((Join-Path $runtime 'launcher.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
try {
    $python = Join-Path $root '.venv\Scripts\python.exe'
    if (!(Test-Path $python)) {
        $systemPython = Get-Command py.exe -ErrorAction SilentlyContinue
        if ($systemPython) { & $systemPython.Source -3.12 -V }
        if ($systemPython -and $LASTEXITCODE -eq 0) {
            & $systemPython.Source -3.12 -m venv .venv
        } else {
            $uv = Join-Path $runtime 'uv\uv-0.9.18.data\scripts\uv.exe'
            if (!(Test-Path $uv)) {
                Install-Archive 'https://files.pythonhosted.org/packages/11/0b/50e13ebc1eedb36d88524b7740f78351be33213073e3faf81ac8925d0c6e/uv-0.9.18-py3-none-win_amd64.whl' 'c82b0e2e36b33e2146fba5f0ae6906b9679b3b5fe6a712e5d624e45e441e58e9' 'uv'
            }
            $env:UV_PYTHON_INSTALL_DIR = Join-Path $runtime 'python'
            & $uv --native-tls venv --python 3.12 --seed .venv
        }
        Check-Exit 'Create Python environment'
    }
    $node = Get-Command node.exe -ErrorAction SilentlyContinue
    if ($node) { $nodeVersion = & $node.Source --version }
    if (!$node -or $nodeVersion -notmatch '^v24\.' -or !(Get-Command npm.cmd -ErrorAction SilentlyContinue)) {
        $nodeDir = Join-Path $runtime 'node\node-v24.11.1-win-x64'
        if (!(Test-Path "$nodeDir\npm.cmd")) {
            Install-Archive 'https://nodejs.org/dist/v24.11.1/node-v24.11.1-win-x64.zip' '5355ae6d7c49eddcfde7d34ac3486820600a831bf81dc3bdca5c8db6a9bb0e76' 'node'
        }
        $env:PATH = "$nodeDir;$env:PATH"
    }
    $pythonStamp = Join-Path $root '.venv\wardrobe-dependencies.txt'
    $pythonHash = (Get-FileHash requirements-lock.txt).Hash + '-cpu-v1'
    if (!(Test-Path $pythonStamp) -or (Get-Content $pythonStamp -Raw).Trim() -ne $pythonHash) {
        & $python -c "import importlib.util,sys; sys.exit(0 if importlib.util.find_spec('torch') and importlib.util.find_spec('torchvision') else 1)"
        if ($LASTEXITCODE -ne 0) {
            & $python -m pip install 'torch==2.9.1' 'torchvision==0.24.1'
            Check-Exit 'Install CPU PyTorch'
        }
        & $python -m pip install -r requirements-lock.txt
        Check-Exit 'Install Python dependencies'
        & $python -c "from transformers import CLIPModel, CLIPProcessor, MarianMTModel; import torchvision"
        Check-Exit 'Verify Python dependencies'
        Set-Content $pythonStamp $pythonHash
    }
    Push-Location frontend
    try {
        $npmStamp = 'node_modules\.wardrobe-lock'
        $npmHash = (Get-FileHash package-lock.json).Hash
        if (!(Test-Path $npmStamp) -or (Get-Content $npmStamp -Raw).Trim() -ne $npmHash) {
            npm.cmd ci --no-fund --no-audit
            Check-Exit 'Install frontend dependencies'
            Set-Content $npmStamp $npmHash
        }
    } finally { Pop-Location }
    & $python -m scripts.prepare_assets
    Check-Exit 'Prepare photos, models and index'
    & $python -m scripts.serve
    Check-Exit 'Run local application'
} finally { $lock.Dispose() }
