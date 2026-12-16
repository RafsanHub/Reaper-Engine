@echo off
title Export Reaper 1.1.0 Pro for Kaggle 10.5-Hour Turbo
color 0E
cd /d "%~dp0"

echo ================================================================
echo    REAPER 1.1.0 PRO -> Upload_To_Kaggle.zip (600-Cycle Ready)
echo ================================================================
echo.

powershell -NoProfile -Command "$items = @('src','training','Makefile','reaper_state.pt','reaper.rnue','reaper_data.bin') | Where-Object { Test-Path $_ }; if ($items.Count -eq 0) { Write-Host '[ERROR] Kono file pawa jayni!'; exit 1 }; if (Test-Path 'Upload_To_Kaggle.zip') { Remove-Item 'Upload_To_Kaggle.zip' -Force }; Compress-Archive -Path $items -DestinationPath 'Upload_To_Kaggle.zip' -Force; $sz = (Get-Item 'Upload_To_Kaggle.zip').Length / 1MB; Write-Host ('[OK] Ready! Packed: ' + ($items -join ', ') + (' ({0:N1} MB)' -f $sz))"

echo.
echo [DONE] "Upload_To_Kaggle.zip" toiri hoye geche!
echo Ekhon eta Kaggle-e upload kore Reaper_Kaggle_Turbo.ipynb run dao!
echo.
pause
