# Launch the Streamlit Plant Disease Detection web app and open it in Google Chrome
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

$StreamlitExe = Join-Path $ProjectRoot ".venv\Scripts\streamlit.exe"
if (-not (Test-Path $StreamlitExe)) {
    throw "Virtual environment not found at $StreamlitExe. Run setup commands in README.md first."
}

$Port = 8501
$Url = "http://localhost:$Port"

# Start Streamlit only if port 8501 is not already listening
$AlreadyListening = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if (-not $AlreadyListening) {
    Start-Process -FilePath $StreamlitExe -ArgumentList "run app.py --server.port $Port --server.headless true"
    Start-Sleep -Seconds 3
}

$ChromePaths = @(
    "$env:ProgramFiles\Google\Chrome\Application\chrome.exe",
    "${env:ProgramFiles(x86)}\Google\Chrome\Application\chrome.exe",
    "$env:LOCALAPPDATA\Google\Chrome\Application\chrome.exe"
)
$Chrome = $ChromePaths | Where-Object { Test-Path $_ } | Select-Object -First 1

if ($Chrome) {
    Start-Process -FilePath $Chrome -ArgumentList $Url
    Write-Output "Opened $Url in Chrome ($Chrome)."
} else {
    Start-Process $Url
    Write-Output "Chrome not found at standard paths; opened $Url in default browser."
}
