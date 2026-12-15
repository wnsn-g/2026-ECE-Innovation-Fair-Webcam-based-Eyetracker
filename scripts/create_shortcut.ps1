# 바탕화면에 "WBWI 시선추적" 바로가기를 만든다.
#
# 바로가기(.lnk) 자체는 절대 경로가 박힌 바이너리라 저장소에 넣어봐야 다른
# PC에서는 무용지물이다 - 대신 "만드는 스크립트"를 넣어두고, 새 PC에서
# 한 번 돌리면 그 PC 기준으로 바로가기가 생기게 한다.
#
# 실행: 이 파일에서 마우스 오른쪽 > "PowerShell에서 실행"
#       또는  powershell -ExecutionPolicy Bypass -File scripts\create_shortcut.ps1

$ErrorActionPreference = "Stop"

# 이 스크립트는 scripts/ 안에 있으므로 프로젝트 루트는 한 단계 위.
$proj = Split-Path -Parent $PSScriptRoot
$bat  = Join-Path $proj "WBWI 실행.bat"
$icon = Join-Path $proj "assets\icons\app_icon.ico"
$link = Join-Path ([Environment]::GetFolderPath("Desktop")) "WBWI 시선추적.lnk"

if (-not (Test-Path $bat))  { throw "실행 배치 파일을 찾을 수 없습니다: $bat" }
if (-not (Test-Path $icon)) { throw "아이콘 파일을 찾을 수 없습니다: $icon" }

$ws = New-Object -ComObject WScript.Shell
$sc = $ws.CreateShortcut($link)
$sc.TargetPath       = $bat
$sc.WorkingDirectory = $proj
$sc.IconLocation     = "$icon,0"
$sc.Description      = "WBWI 시선추적 앱 실행"
$sc.WindowStyle      = 1   # 일반 창 - 시작 로그(마이크 장치 등)를 볼 수 있게 콘솔을 숨기지 않는다
$sc.Save()

Write-Host "바탕화면에 바로가기를 만들었습니다: $link"
