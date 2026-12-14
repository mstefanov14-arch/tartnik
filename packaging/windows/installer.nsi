; Tartnik (the ajslice package) — Windows per-user installer.  NSIS 3 (makensis 3.09 on the build host).
; v1.2 (2026-11-05): the display name is Tartnik and the app's launcher is Tartnik.exe; the install folder,
; the registry keys, the CLI (ajslice-cli.exe) and .ajslice files keep the ajslice name, so 1.1 upgrades in place.
;
; Wraps the portable bundle (build_windows_bundle.py) into Tartnik_setup_<version>.exe:
;   * per user, no admin rights: RequestExecutionLevel user; installs to %LOCALAPPDATA%\Programs\ajslice
;   * Start-menu entries: the app (Tartnik.exe) and the command line (a console with ajslice-cli on PATH)
;   * .ajslice project files open with ajslice (HKCU\Software\Classes)
;   * an uninstaller in Settings > Apps (HKCU ...\Uninstall\ajslice) that KEEPS your structure library, presets,
;     settings and logs unless you tick "Also remove my ajslice data" (your registry/prints.csv, exported files and
;     models live elsewhere and are never touched)
;   * an upgrade over an older version replaces the program folders (python\, app\, the launchers) and keeps the data
;   * not code-signed: Windows SmartScreen asks once ("Windows protected your PC" -> More info -> Run anyway)
;
; makensis -DVERSION=1.1.0 -DVERSION4=1.1.0.0 -DBUNDLE=<bundle folder> -DOUTFILE=<setup.exe> installer.nsi
; (build_windows_bundle.py --installer passes these.)

Unicode true
ManifestDPIAware true
SetCompressor /SOLID lzma
SetCompressorDictSize 64
RequestExecutionLevel user

!ifndef VERSION
  !define VERSION "0.0.0"
!endif
!ifndef VERSION4
  !define VERSION4 "0.0.0.0"
!endif
!ifndef BUNDLE
  !error "pass -DBUNDLE=<the portable bundle folder>"
!endif
!ifndef OUTFILE
  !define OUTFILE "Tartnik_setup_${VERSION}.exe"
!endif
!ifndef PUBLISHER
  !define PUBLISHER "Tartnik"
!endif

!define APPNAME "Tartnik"
!define APP_EXE "Tartnik.exe"
!define MUI_ICON "${BUNDLE}\app\ajslice\gui\icons\app\tartnik.ico"
!define MUI_UNICON "${BUNDLE}\app\ajslice\gui\icons\app\tartnik.ico"
!define UNINST_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\ajslice"
!define APP_KEY "Software\ajslice"
!define PROGID "ajslice.project"

!include "MUI2.nsh"
!include "LogicLib.nsh"
!include "FileFunc.nsh"
!include "x64.nsh"

Name "${APPNAME} ${VERSION}"
OutFile "${OUTFILE}"
InstallDir "$LOCALAPPDATA\Programs\ajslice"
InstallDirRegKey HKCU "${APP_KEY}" "InstallDir"
BrandingText "${APPNAME} ${VERSION} — per-user install, no admin rights"
ShowInstDetails show
ShowUninstDetails show

VIProductVersion "${VERSION4}"
VIAddVersionKey "ProductName" "${APPNAME}"
VIAddVersionKey "ProductVersion" "${VERSION}"
VIAddVersionKey "FileVersion" "${VERSION}"
VIAddVersionKey "FileDescription" "${APPNAME} ${VERSION} setup (per user)"
VIAddVersionKey "CompanyName" "${PUBLISHER}"
VIAddVersionKey "LegalCopyright" "See THIRD_PARTY_NOTICES.txt"

!define MUI_ABORTWARNING
!define MUI_WELCOMEPAGE_TITLE "Install ${APPNAME} ${VERSION}"
!define MUI_WELCOMEPAGE_TEXT "${APPNAME} turns an STL into AutoLISP (.lsp) print programs for the Optomec AJ300.$\r$\n$\r$\nThis installs it for your Windows account only (no administrator rights) in %LOCALAPPDATA%\Programs\ajslice, with Start-menu entries and .ajslice project files.$\r$\n$\r$\nAn earlier version installed here (also when it was called ajslice) is upgraded; your structure library, presets and settings are kept.$\r$\n$\r$\nClose ${APPNAME} before you continue."
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!define MUI_FINISHPAGE_RUN "$INSTDIR\${APP_EXE}"
!define MUI_FINISHPAGE_RUN_TEXT "Start ${APPNAME}"
!define MUI_FINISHPAGE_SHOWREADME "$INSTDIR\README_WINDOWS.txt"
!define MUI_FINISHPAGE_SHOWREADME_TEXT "Show README_WINDOWS.txt"
!define MUI_FINISHPAGE_SHOWREADME_NOTCHECKED
!insertmacro MUI_PAGE_FINISH

!insertmacro MUI_UNPAGE_CONFIRM
!define MUI_COMPONENTSPAGE_TEXT_TOP "${APPNAME} keeps your data unless you tick the box. Your registry\prints.csv, exported files and models are never touched."
!insertmacro MUI_UNPAGE_COMPONENTS
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "English"

; ---------------------------------------------------------------------------------------------------------------- ;
; the program folders: moved aside first (fails while ajslice runs from them -> ask to close it), then replaced
; ---------------------------------------------------------------------------------------------------------------- ;
!macro ClearProgram
  ${If} ${FileExists} "$INSTDIR\python\*.*"
    retry_python:
    ClearErrors
    RMDir /r "$INSTDIR\python.old"
    Rename "$INSTDIR\python" "$INSTDIR\python.old"
    ${If} ${Errors}
      MessageBox MB_RETRYCANCEL|MB_ICONEXCLAMATION "${APPNAME} seems to be running (its files are in use).$\r$\nClose every ${APPNAME} window and console, then click Retry." /SD IDCANCEL IDRETRY retry_python
      Abort "${APPNAME} is running — nothing was changed."
    ${EndIf}
    RMDir /r "$INSTDIR\python.old"
  ${EndIf}
  RMDir /r "$INSTDIR\app"
  Delete "$INSTDIR\${APP_EXE}"
  Delete "$INSTDIR\ajslice.exe"
  Delete "$INSTDIR\ajslice-cli.exe"
  Delete "$INSTDIR\ajslice.cmd"
  Delete "$INSTDIR\ajslice-cli.cmd"
  Delete "$INSTDIR\selftest.cmd"
  Delete "$INSTDIR\README_WINDOWS.txt"
  Delete "$INSTDIR\THIRD_PARTY_NOTICES.txt"
!macroend

; the Start-menu entries of an earlier version (before 1.2 the app was called ajslice)
!macro RemoveOldShortcuts
  Delete "$SMPROGRAMS\ajslice\ajslice.lnk"
  Delete "$SMPROGRAMS\ajslice\ajslice command line.lnk"
  Delete "$SMPROGRAMS\ajslice\Uninstall ajslice.lnk"
  RMDir "$SMPROGRAMS\ajslice"
!macroend

Function .onInit
  ${If} ${RunningX64}
    SetRegView 64
  ${Else}
    MessageBox MB_OK|MB_ICONSTOP "${APPNAME} needs 64-bit Windows." /SD IDOK
    Abort
  ${EndIf}
FunctionEnd

Section "${APPNAME}" SecMain
  SectionIn RO
  SetOutPath "$INSTDIR"
  ReadRegStr $0 HKCU "${APP_KEY}" "Version"
  ${If} $0 != ""
    DetailPrint "Upgrading ${APPNAME} $0 -> ${VERSION} (your library, presets and settings are kept)"
  ${EndIf}
  !insertmacro ClearProgram
  ; the program, item by item (an /x filter would match ajslice's own library\ package too); the bundle's empty
  ; library\ is never copied, so an upgrade cannot touch the structure library
  File /r "${BUNDLE}\python"
  File /r "${BUNDLE}\app"
  File "${BUNDLE}\*.exe"
  File "${BUNDLE}\*.cmd"
  File "${BUNDLE}\*.txt"
  CreateDirectory "$INSTDIR\library"
  WriteUninstaller "$INSTDIR\uninstall.exe"

  ; Start menu: the app, and a console with ajslice-cli on PATH (cwd = your profile folder)
  !insertmacro RemoveOldShortcuts
  CreateDirectory "$SMPROGRAMS\${APPNAME}"
  CreateShortCut "$SMPROGRAMS\${APPNAME}\${APPNAME}.lnk" "$INSTDIR\${APP_EXE}" "" "$INSTDIR\${APP_EXE}" 0
  CreateShortCut "$SMPROGRAMS\${APPNAME}\${APPNAME} command line.lnk" "$SYSDIR\cmd.exe" \
    '/k "title ${APPNAME} command line & set "PATH=$INSTDIR;%PATH%" & cd /d "%USERPROFILE%" & ajslice-cli --help"' \
    "$INSTDIR\ajslice-cli.exe" 0
  CreateShortCut "$SMPROGRAMS\${APPNAME}\Uninstall ${APPNAME}.lnk" "$INSTDIR\uninstall.exe"

  ; .ajslice projects (per user)
  WriteRegStr HKCU "Software\Classes\.ajslice" "" "${PROGID}"
  WriteRegStr HKCU "Software\Classes\${PROGID}" "" "${APPNAME} project"
  WriteRegStr HKCU "Software\Classes\${PROGID}\DefaultIcon" "" "$INSTDIR\${APP_EXE},0"
  WriteRegStr HKCU "Software\Classes\${PROGID}\shell\open\command" "" '"$INSTDIR\${APP_EXE}" "%1"'
  System::Call 'shell32::SHChangeNotify(i 0x08000000, i 0, p 0, p 0)'

  ; Settings > Apps (per user)
  WriteRegStr HKCU "${APP_KEY}" "InstallDir" "$INSTDIR"
  WriteRegStr HKCU "${APP_KEY}" "Version" "${VERSION}"
  WriteRegStr HKCU "${UNINST_KEY}" "DisplayName" "${APPNAME} ${VERSION}"
  WriteRegStr HKCU "${UNINST_KEY}" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "${UNINST_KEY}" "Publisher" "${PUBLISHER}"
  WriteRegStr HKCU "${UNINST_KEY}" "DisplayIcon" "$INSTDIR\${APP_EXE}"
  WriteRegStr HKCU "${UNINST_KEY}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${UNINST_KEY}" "UninstallString" '"$INSTDIR\uninstall.exe"'
  WriteRegStr HKCU "${UNINST_KEY}" "QuietUninstallString" '"$INSTDIR\uninstall.exe" /S'
  WriteRegDWORD HKCU "${UNINST_KEY}" "NoModify" 1
  WriteRegDWORD HKCU "${UNINST_KEY}" "NoRepair" 1
  ${GetSize} "$INSTDIR" "/S=0K" $1 $2 $3
  IntFmt $1 "0x%08X" $1
  WriteRegDWORD HKCU "${UNINST_KEY}" "EstimatedSize" "$1"
SectionEnd

; ---------------------------------------------------------------------------------------------------------------- ;
; uninstall: the program always; your data only when ticked
; ---------------------------------------------------------------------------------------------------------------- ;
Function un.onInit
  ${If} ${RunningX64}
    SetRegView 64
  ${EndIf}
FunctionEnd

Section "un.${APPNAME} (the program)" UnSecMain
  SectionIn RO
  !insertmacro ClearProgram
  Delete "$INSTDIR\selftest_report.xml"
  Delete "$INSTDIR\uninstall.exe"
  !insertmacro RemoveOldShortcuts
  Delete "$SMPROGRAMS\${APPNAME}\${APPNAME}.lnk"
  Delete "$SMPROGRAMS\${APPNAME}\${APPNAME} command line.lnk"
  Delete "$SMPROGRAMS\${APPNAME}\Uninstall ${APPNAME}.lnk"
  RMDir "$SMPROGRAMS\${APPNAME}"
  ReadRegStr $0 HKCU "Software\Classes\.ajslice" ""
  ${If} $0 == "${PROGID}"
    DeleteRegKey HKCU "Software\Classes\.ajslice"
  ${EndIf}
  DeleteRegKey HKCU "Software\Classes\${PROGID}"
  System::Call 'shell32::SHChangeNotify(i 0x08000000, i 0, p 0, p 0)'
  DeleteRegKey HKCU "${UNINST_KEY}"
  DeleteRegKey HKCU "${APP_KEY}"
SectionEnd

Section /o "un.Also remove my ${APPNAME} data (structure library, presets, settings, logs)" UnSecData
  RMDir /r "$INSTDIR\library"
  RMDir /r "$APPDATA\ajslice"
  RMDir /r "$LOCALAPPDATA\ajslice"
  ; 1.9: the settings organisation is Tartnik (HKCU\Software\Tartnik\ajslice); the app copied the
  ; settings kept under the earlier organisation name once and left them, so both are cleaned here
  RMDir /r "$APPDATA\Tartnik\ajslice"
  RMDir /r "$LOCALAPPDATA\Tartnik\ajslice"
  RMDir "$APPDATA\Tartnik"
  RMDir "$LOCALAPPDATA\Tartnik"
  DeleteRegKey HKCU "Software\Tartnik\ajslice"
  DeleteRegKey /ifempty HKCU "Software\Tartnik"
  RMDir /r "$APPDATA\PanatLab\ajslice"
  RMDir /r "$LOCALAPPDATA\PanatLab\ajslice"
  RMDir "$APPDATA\PanatLab"
  RMDir "$LOCALAPPDATA\PanatLab"
  DeleteRegKey HKCU "Software\PanatLab\ajslice"
  DeleteRegKey /ifempty HKCU "Software\PanatLab"
SectionEnd

Section "-un.finish"
  RMDir "$INSTDIR"
  ${If} ${FileExists} "$INSTDIR\*.*"
    DetailPrint "Kept $INSTDIR (your structure library is in its library\ folder)"
  ${EndIf}
SectionEnd

LangString DESC_UnSecData ${LANG_ENGLISH} "Deletes $INSTDIR\library, %APPDATA%\ajslice (user presets), %LOCALAPPDATA%\ajslice (logs, recovery) and the app's settings. Never your registry, exports or models."
!insertmacro MUI_UNFUNCTION_DESCRIPTION_BEGIN
  !insertmacro MUI_DESCRIPTION_TEXT ${UnSecData} $(DESC_UnSecData)
!insertmacro MUI_UNFUNCTION_DESCRIPTION_END
