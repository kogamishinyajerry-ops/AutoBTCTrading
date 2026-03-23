# AutoBTCTrading Nightly Evolution - Task Scheduler Setup
# Run this in an elevated PowerShell to create the scheduled task

$action = New-ScheduledTaskAction `
    -Execute "C:\Users\sadri\AppData\Local\Programs\Python\Python310\python.exe" `
    -Argument "-m backend.rl.scheduler" `
    -WorkingDirectory "d:\ydj\AutoBTCTrading"

$trigger = New-ScheduledTaskTrigger -Daily -At "00:05"

$settings = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -DontStopOnIdleEnd `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries

$env_vars = @{
    PYTHONPATH = "d:\ydj\AutoBTCTrading"
}

Register-ScheduledTask `
    -TaskName "AutoBTCTrading_NightlyEvolution" `
    -Action $action `
    -Trigger $trigger `
    -Settings $settings `
    -Description "Runs the AutoBTCTrading nightly self-improvement autopsy cycle" `
    -RunLevel Highest
