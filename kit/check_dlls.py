"""Every DLL imported by a .pyd / .dll / .exe in the bundle is a Windows system DLL or present in the bundle (ours)."""
import sys, os, re
from pathlib import Path
import pefile
root = Path(sys.argv[1])
SYSTEM = {d.lower() for d in """kernel32.dll user32.dll advapi32.dll shell32.dll ole32.dll oleaut32.dll ws2_32.dll gdi32.dll
comdlg32.dll comctl32.dll crypt32.dll bcrypt.dll ncrypt.dll secur32.dll rpcrt4.dll shlwapi.dll version.dll winmm.dll
ntdll.dll psapi.dll iphlpapi.dll dbghelp.dll userenv.dll netapi32.dll msvcrt.dll imm32.dll setupapi.dll cfgmgr32.dll
powrprof.dll winhttp.dll wininet.dll dnsapi.dll mswsock.dll normaliz.dll wldap32.dll msimg32.dll uxtheme.dll dwmapi.dll
shcore.dll d3d11.dll dxgi.dll opengl32.dll glu32.dll mpr.dll wtsapi32.dll pdh.dll ucrtbase.dll vcomp140.dll
api-ms-win-core-path-l1-1-0.dll cabinet.dll wintrust.dll
bcryptprimitives.dll propsys.dll webservices.dll wsock32.dll uiautomationcore.dll winspool.drv odbc32.dll authz.dll d3d9.dll mscms.dll icuuc.dll icuin.dll icu.dll dwrite.dll d2d1.dll d3d12.dll dxgi.dll d3dcompiler_47.dll""".split()}
present = {p.name.lower() for p in root.rglob("*") if p.suffix.lower() in (".dll", ".pyd")}
missing, n = {}, 0
for f in root.rglob("*"):
    if f.suffix.lower() not in (".pyd", ".dll", ".exe"):
        continue
    n += 1
    try:
        pe = pefile.PE(str(f), fast_load=True)
        pe.parse_data_directories(directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"],
                                               pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT"]])
    except Exception as e:
        missing.setdefault(f"<unreadable {e.__class__.__name__}>", []).append(str(f.relative_to(root))); continue
    for attr in ("DIRECTORY_ENTRY_IMPORT", "DIRECTORY_ENTRY_DELAY_IMPORT"):
        for imp in getattr(pe, attr, []) or []:
            d = imp.dll.decode(errors="replace").lower()
            if d in SYSTEM or d in present or d.startswith(("api-ms-win-", "ext-ms-")):
                continue
            missing.setdefault(d, []).append(str(f.relative_to(root)))
print(f"{n} PE files checked")
for d, users in sorted(missing.items()):
    print(f"MISSING {d}: {len(users)} user(s), e.g. {users[:3]}")
print("all imports resolved" if not missing else f"{len(missing)} unresolved DLL name(s)")
