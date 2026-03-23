# Daily BTC Data Collection Script
# Run this script to fetch and merge latest BTC/USDT 1-minute data

$ErrorActionPreference = "Stop"
$ProjectRoot = "D:\ydj\AutoBTCTrading"
$LogFile = "$ProjectRoot\logs\daily_data_collection.log"
$VenvPython = "$ProjectRoot\.venv\Scripts\python.exe"

# Ensure logs directory exists
if (-not (Test-Path "$ProjectRoot\logs")) {
    New-Item -ItemType Directory -Path "$ProjectRoot\logs" | Out-Null
}

# Log function
function Log {
    param([string]$Message)
    $Timestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $LogEntry = "[$Timestamp] $Message"
    Write-Host $LogEntry
    Add-Content -Path $LogFile -Value $LogEntry
}

Log "=== Starting Daily BTC Data Collection ==="

try {
    # Change to project directory
    Set-Location $ProjectRoot

    # Run the fetcher script
    Log "Running data fetcher..."
    $Output = & $VenvPython backend/data_mining/fetch_recent_btc.py 2>&1

    foreach ($Line in $Output) {
        Log $Line
    }

    Log "=== Data Collection Complete ==="
    Log ""
}
catch {
    Log "ERROR: $_"
    exit 1
}
