$python = "C:\Users\sadri\AppData\Local\Programs\Python\Python310\python.exe"
$projectRoot = "D:\ydj\AutoBTCTrading"
$scriptPath = "D:\ydj\AutoBTCTrading\backend\execution\daily_report_job.py"
$ledgerPath = "D:\ydj\AutoBTCTrading\backend\execution_ledger.jsonl"
$outputDir = "D:\ydj\AutoBTCTrading\backend\reports\daily"

$action = New-ScheduledTaskAction `
    -Execute $python `
    -Argument "`"$scriptPath`" --ledger-path `"$ledgerPath`" --output-dir `"$outputDir`"" `
    -WorkingDirectory $projectRoot

$trigger = New-ScheduledTaskTrigger -Daily -At "00:10"

$settings = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -DontStopOnIdleEnd `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries

Register-ScheduledTask `
    -TaskName "AutoBTCTrading_DailyExecutionReport" `
    -Action $action `
    -Trigger $trigger `
    -Settings $settings `
    -Description "Generates the AutoBTCTrading daily execution JSON/Markdown report from execution_ledger.jsonl"
