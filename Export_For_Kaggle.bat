@echo off
title Export Reaper 1.0.0 Checkpoint for Kaggle / Cloud
color 0E
cd /d "%~dp0"

echo ================================================================
echo    REAPER 1.0.0 PORTABLE EXPORT -> Upload_To_Kaggle.zip
echo ================================================================
echo.

powershell -NoProfile -Command "$items = @('src','training','Makefile','reaper_state.pt','reaper.rnue','reaper_data.bin') | Where-Object { Test-Path $_ }; if ($items.Count -eq 0) { Write-Host '[ERROR] Kono file pawa jayni!'; exit 1 }; if (Test-Path 'Upload_To_Kaggle.zip') { Remove-Item 'Upload_To_Kaggle.zip' -Force }; Compress-Archive -Path $items -DestinationPath 'Upload_To_Kaggle.zip' -Force; Write-Host '[OK] Ready! Packed:' ($items -join ', ')"

echo.
echo [DONE] "Upload_To_Kaggle.zip" toiri hoye geche!
echo Ekhon eta Kaggle Dataset hisebe upload kore training continue korte parbe.
echo.
pause
