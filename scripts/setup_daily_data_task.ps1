# Setup Daily BTC Data Collection Scheduled Task
# Run this script as Administrator to create the scheduled task

$TaskName = "DailyBTCDataCollection"
$ProjectRoot = "D:\ydj\AutoBTCTrading"
$ScriptPath = "$ProjectRoot\scripts\daily_data_collection.ps1"

# Check if task already exists
$ExistingTask = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
if ($ExistingTask) {
    Write-Host "Scheduled task '$TaskName' already exists. Updating..."
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
}

# Create action
$Action = New-ScheduledTaskAction `
    -Execute "powershell.exe" `
    -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$ScriptPath`"" `
    -WorkingDirectory $ProjectRoot

# Create trigger (daily at 00:05 UTC)
$Trigger = New-ScheduledTaskTrigger `
    -Daily `
    -At "00:05"

# Create settings
$Settings = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -DontStopOnIdleEnd `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries

# Register the task
Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $Action `
    -Trigger $Trigger `
    -Settings $Settings `
    -Description "Daily BTC/USDT 1-minute data collection for AutoBTCTrading" `
    -RunLevel Highest

Write-Host "Scheduled task '$TaskName' created successfully!"
Write-Host "Task will run daily at 00:05 UTC"
Write-Host ""
Write-Host "To run manually: powershell -File `"$ScriptPath`""
Write-Host "To view task: Get-ScheduledTask -TaskName '$TaskName'"
