param([int]$Port = 8001, [switch]$Neo4j)
$ErrorActionPreference = "Stop"
Push-Location (Split-Path -Parent $PSScriptRoot)
$previousPassword = $env:NEO4J_PASSWORD
$previousMode = $env:REPOMIND_NEO4J
try {
    if (-not (Test-Path "venv\Scripts\python.exe")) { throw "Create the Python environment first. See README.md." }
    if (-not (Test-Path "frontend\node_modules\vite")) {
        npm.cmd --prefix frontend ci
        if ($LASTEXITCODE) { throw "npm ci failed" }
    }
    npm.cmd --prefix frontend run build
    if ($LASTEXITCODE) { throw "Build failed" }
    if ($Neo4j) {
        $env:REPOMIND_NEO4J = "1"
        if (-not $env:NEO4J_PASSWORD) {
            $secret = Read-Host "Neo4j password for this session" -AsSecureString
            $env:NEO4J_PASSWORD = [System.Net.NetworkCredential]::new("neo4j",$secret).Password
        }
    }
    Write-Host "Open http://127.0.0.1:$Port/ after startup. Stop an old server first if this port is occupied."
    & .\venv\Scripts\python.exe -m uvicorn backend.studio:serve_ui --factory --host 127.0.0.1 --port $Port --workers 1
    if ($LASTEXITCODE) { throw "Server exited with code $LASTEXITCODE" }
} finally {
    $env:NEO4J_PASSWORD = $previousPassword
    $env:REPOMIND_NEO4J = $previousMode
    Pop-Location
}
