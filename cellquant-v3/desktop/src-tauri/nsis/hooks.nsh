; CellQuant installer hooks (Tauri 2 NSIS bundler, installMode perMachine).
;
; The Python engine (several GB) is too big to embed in an NSIS installer, so it ships
; as cellquant-engine.zip next to the setup exe. $EXEDIR is the folder of the setup exe;
; the installer is elevated by its own manifest (requireAdministrator), so it is not
; relaunched from somewhere else and $EXEDIR stays correct.
;
; Layout after install:
;   $INSTDIR\CellQuant.exe       (default Program Files ACLs: users cannot modify)
;   $INSTDIR\engine\python.exe   (from the zip)
;   $INSTDIR\models\             (from the zip, built-in model weights)
;   %ProgramData%\CellQuant      (shared data, local Users group has Modify)

!define CQ_ZIP "cellquant-engine.zip"

; Full path of bsdtar. A 32-bit installer on 64-bit Windows sees SysWOW64 through
; $SYSDIR; Sysnative reaches the real System32. Both ship tar.exe on Windows 10/11.
!macro CQ_FIND_TAR OUTVAR
  StrCpy ${OUTVAR} "$SYSDIR\tar.exe"
  IfFileExists "$WINDIR\Sysnative\tar.exe" 0 +2
    StrCpy ${OUTVAR} "$WINDIR\Sysnative\tar.exe"
!macroend

; Engine install failed after files were written: leave no half-extracted engine.
!macro CQ_ENGINE_FAIL DETAIL
  RMDir /r "$INSTDIR\engine"
  RMDir /r "$INSTDIR\models"
  DetailPrint "CellQuant engine install failed: ${DETAIL}"
  MessageBox MB_OK|MB_ICONSTOP "CellQuant's analysis engine could not be installed (${DETAIL}). Run the setup again; if it keeps failing, check the free disk space and that ${CQ_ZIP} is not damaged." /SD IDOK
  Abort
!macroend

!macro NSIS_HOOK_PREINSTALL
  ; Runs before any file, shortcut or registry entry is written.
  IfFileExists "$EXEDIR\${CQ_ZIP}" cq_zip_found
    DetailPrint "${CQ_ZIP} not found in $EXEDIR"
    MessageBox MB_OK|MB_ICONSTOP "${CQ_ZIP} must be in the same folder as this installer." /SD IDOK
    Abort
  cq_zip_found:

  ; Close a running CellQuant first (Tauri's own check runs only after this hook), so
  ; the engine it started is gone before the folders are removed.
  !insertmacro CheckIfAppIsRunning "$INSTDIR\CellQuant.exe" "CellQuant"

  ; Upgrade: the old engine and models (built-in weights only) must go before the new
  ; ones are extracted. A running engine (python.exe) keeps its files locked, so a
  ; leftover folder means something is still running.
  DetailPrint "Removing the previous analysis engine..."
  RMDir /r "$INSTDIR\engine"
  RMDir /r "$INSTDIR\models"
  IfFileExists "$INSTDIR\engine" 0 cq_engine_removed
    MessageBox MB_OK|MB_ICONSTOP "The previous analysis engine in $INSTDIR\engine could not be removed. Close CellQuant (including any background python.exe it started) and run the installer again." /SD IDOK
    Abort
  cq_engine_removed:
!macroend

!macro NSIS_HOOK_POSTINSTALL
  Push $0
  Push $1
  Push $2

  ; 1. Extract engine\ and models\ into the install folder.
  !insertmacro CQ_FIND_TAR $1
  DetailPrint "Installing the analysis engine (this takes a few minutes)..."
  nsExec::ExecToLog '"$1" -xf "$EXEDIR\${CQ_ZIP}" -C "$INSTDIR"'
  Pop $0
  StrCmp $0 "0" cq_extract_ok
    !insertmacro CQ_ENGINE_FAIL "tar exit code $0"
  cq_extract_ok:
  IfFileExists "$INSTDIR\engine\python.exe" cq_engine_present
    !insertmacro CQ_ENGINE_FAIL "${CQ_ZIP} has no engine\python.exe"
  cq_engine_present:

  ; 2. Shared data folder, modifiable by every local account (the database, GPU lock
  ;    and secret are written by whichever user runs CellQuant). Model weights stay
  ;    in $INSTDIR\models, writable only by administrators. Existing contents of the
  ;    folder are never touched.
  ReadEnvStr $0 "ProgramData"
  StrCmp $0 "" 0 +2
    StrCpy $0 "C:\ProgramData"
  StrCpy $0 "$0\CellQuant"
  ; Refuse to grant through a junction or symlink (0x400 = FILE_ATTRIBUTE_REPARSE_POINT).
  IfFileExists "$0\*.*" 0 cq_data_create
    System::Call 'kernel32::GetFileAttributesW(w r0) i .r2'
    IntOp $2 $2 & 0x400
    StrCmp $2 "0" cq_data_create
      !insertmacro CQ_ENGINE_FAIL "$0 is a link, not a folder"
  cq_data_create:
  CreateDirectory "$0"
  DetailPrint "Granting all users access to $0..."
  ; Inheritable grant on the top-level folder only; new files inherit it. Deliberately
  ; no /T: recursing as administrator through a tree users can write to is unsafe.
  nsExec::ExecToLog '"$SYSDIR\icacls.exe" "$0" /grant "*S-1-5-32-545:(OI)(CI)M" /C /Q'
  Pop $1
  StrCmp $1 "0" cq_acl_ok
    !insertmacro CQ_ENGINE_FAIL "icacls exit code $1"
  cq_acl_ok:

  Pop $2
  Pop $1
  Pop $0
!macroend

!macro NSIS_HOOK_POSTUNINSTALL
  ; Remove only what the installer put in the install folder. %ProgramData%\CellQuant
  ; and every per-user folder (%LOCALAPPDATA%\CellQuant) are deliberately left alone.
  RMDir /r "$INSTDIR\engine"
  RMDir /r "$INSTDIR\models"
!macroend
