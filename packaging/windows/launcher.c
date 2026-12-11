/*
 * ajslice Windows launcher (v0.5.3; v0.8 windowed mode) — finds the bundled Python next to this .exe and runs one
 * ajslice module.
 *   Tartnik.exe      -> <dir>\python\pythonw.exe -m ajslice.gui <args>   (v0.8: the desktop app — a native window, no
 *                       console, no browser; cwd = <dir>; built with -DAJ_GUI, Windows GUI subsystem)
 *   ajslice-cli.exe  -> <dir>\python\python.exe -m ajslice.cli <args>    (cwd = the caller's folder; console)
 * Environment for the child: PYTHONPATH=<dir>\app, PYTHONNOUSERSITE=1, PYTHONUTF8=1, PYTHONIOENCODING=utf-8,
 * PYTHONHOME unset; the app also gets AJSLICE_LIBRARY=<dir>\library unless already set.
 * Console mode: Ctrl+C is ignored here and reaches the child (same console), which stops cleanly; the exit code is
 * the child's.  GUI mode: no console at all; if the app exits with an error code, a message box names the log file
 * (%LOCALAPPDATA%\ajslice\ajslice_gui.log, written by the app) and the console fallback ajslice.cmd.
 * Built with: zig cc -target x86_64-windows-gnu -O2 -municode -DAJ_MODULE=L"..." [-DAJ_APP] [-DAJ_GUI -mwindows]
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <wchar.h>
#include <stdio.h>

#ifndef AJ_MODULE
#define AJ_MODULE L"ajslice.cli"
#endif
/* v1.2 (item 8, 2026-11-05): the name in message boxes is the display name, Tartnik */
#ifndef AJ_TITLE
#define AJ_TITLE L"Tartnik"
#endif
#ifdef AJ_GUI
#define AJ_PYEXE L"pythonw.exe"
#ifndef AJ_APP
#define AJ_APP
#endif
#else
#define AJ_PYEXE L"python.exe"
#endif

static BOOL WINAPI ignore_ctrl(DWORD type) { (void)type; return TRUE; }

static const wchar_t *skip_argv0(const wchar_t *cl) {
    if (*cl == L'"') {                       /* "C:\path with spaces\ajslice.exe" rest */
        cl++;
        while (*cl && *cl != L'"') cl++;
        if (*cl == L'"') cl++;
    } else {
        while (*cl && *cl != L' ' && *cl != L'\t') cl++;
    }
    while (*cl == L' ' || *cl == L'\t') cl++;
    return cl;
}

static int fail(const wchar_t *what, const wchar_t *detail) {
#ifdef AJ_GUI
    MessageBoxW(NULL, detail, what, MB_OK | MB_ICONERROR);
#else
    fwprintf(stderr, L"error: %ls: %ls\n", what, detail);
#ifdef AJ_APP
    MessageBoxW(NULL, detail, what, MB_OK | MB_ICONERROR);
#endif
#endif
    return 2;
}

static int run(void) {
    static wchar_t dir[32768], py[32768], app[32768], lib[32768], cmd[32768], cur[32768], msg[4096];
    DWORD n = GetModuleFileNameW(NULL, dir, 32767);
    if (n == 0 || n >= 32767) return fail(AJ_TITLE, L"cannot find this program's folder");
    wchar_t *slash = wcsrchr(dir, L'\\');
    if (!slash) return fail(AJ_TITLE, L"cannot find this program's folder");
    *slash = 0;
    _snwprintf(py, 32767, L"%ls\\python\\%ls", dir, AJ_PYEXE);
    _snwprintf(app, 32767, L"%ls\\app", dir);
    if (GetFileAttributesW(py) == INVALID_FILE_ATTRIBUTES)
        return fail(AJ_TITLE L": bundled Python missing",
                    L"python\\python.exe is not next to this program - extract the whole ZIP folder, not one file");
    if (GetFileAttributesW(app) == INVALID_FILE_ATTRIBUTES)
        return fail(AJ_TITLE L": app folder missing", L"app\\ is not next to this program - extract the whole ZIP folder");

    SetEnvironmentVariableW(L"PYTHONHOME", NULL);
    SetEnvironmentVariableW(L"PYTHONPATH", app);
    SetEnvironmentVariableW(L"PYTHONNOUSERSITE", L"1");
    SetEnvironmentVariableW(L"PYTHONUTF8", L"1");
    SetEnvironmentVariableW(L"PYTHONIOENCODING", L"utf-8");
#ifdef AJ_APP
    if (GetEnvironmentVariableW(L"AJSLICE_LIBRARY", cur, 32767) == 0) {
        _snwprintf(lib, 32767, L"%ls\\library", dir);
        CreateDirectoryW(lib, NULL);
        SetEnvironmentVariableW(L"AJSLICE_LIBRARY", lib);
    }
    const wchar_t *workdir = dir;
#else
    const wchar_t *workdir = NULL;            /* the CLI works in the caller's folder (relative paths) */
#endif
    const wchar_t *rest = skip_argv0(GetCommandLineW());
    _snwprintf(cmd, 32767, L"\"%ls\" -m %ls %ls", py, AJ_MODULE, rest);

#ifndef AJ_GUI
    SetConsoleCtrlHandler(ignore_ctrl, TRUE);
#endif
    STARTUPINFOW si; PROCESS_INFORMATION pi;
    ZeroMemory(&si, sizeof si); si.cb = sizeof si; ZeroMemory(&pi, sizeof pi);
    if (!CreateProcessW(py, cmd, NULL, NULL, FALSE, 0, NULL, workdir, &si, &pi))
        return fail(AJ_TITLE L": could not start Python", py);
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread); CloseHandle(pi.hProcess);
#ifdef AJ_GUI
    if (code != 0) {
        _snwprintf(msg, 4095, AJ_TITLE L" stopped with exit code %lu.\n\nDetails are in the log file:\n"
                   L"%%LOCALAPPDATA%%\\ajslice\\ajslice_gui.log\n\nTo see every message, start ajslice.cmd "
                   L"(same folder) instead - it opens the app with a console window.", code);
        MessageBoxW(NULL, msg, AJ_TITLE, MB_OK | MB_ICONERROR);
    }
#elif defined(AJ_APP)
    if (code != 0 && code != 0xC000013A) {     /* 0xC000013A = closed with Ctrl+C / the window's X */
        fwprintf(stderr, L"\n" AJ_TITLE L" stopped with exit code %lu. Press Enter to close this window.\n", code);
        getwchar();
    }
#endif
    (void)ignore_ctrl;
    return (int)code;
}

#ifdef AJ_GUI
int WINAPI wWinMain(HINSTANCE hInst, HINSTANCE hPrev, PWSTR cmdLine, int show) {
    (void)hInst; (void)hPrev; (void)cmdLine; (void)show;
    return run();
}
#else
int wmain(void) { return run(); }
#endif
