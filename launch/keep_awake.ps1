param([Parameter(Mandatory)][string[]]$Logs, [double]$Hours = 12)
# Keeps Windows from idling into Modern Standby while GPU training runs (usage: launch/README.md).
# -Logs: Windows paths of the logs to watch, e.g. \\wsl.localhost\Ubuntu-24.04\home\abzhong\projects\nero-catch\runs\rl\<run>\train.log
# Exits by itself once every listed log contains a line starting with EXIT or QUEUE DONE (or after -Hours, default 12).
Add-Type -Name P -Namespace W -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
$ES_CONTINUOUS = [uint32]2147483648; $ES_SYSTEM_REQUIRED = [uint32]1; $ES_AWAYMODE = [uint32]64
$deadline = (Get-Date).AddHours($Hours)
while ((Get-Date) -lt $deadline) {
    [W.P]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED -bor $ES_AWAYMODE) | Out-Null
    $done = @($Logs | Where-Object { (Test-Path $_) -and (Select-String -Path $_ -Pattern '^(EXIT|QUEUE DONE)' -Quiet) }).Count
    if ($done -ge $Logs.Count) { break }
    Start-Sleep -Seconds 60
}
[W.P]::SetThreadExecutionState($ES_CONTINUOUS) | Out-Null
