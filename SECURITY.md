# Security Policy

## Supported Versions

| Version | Supported |
|---|---|
| `1.8.x` | Yes (active maintenance) |
| `< 1.8.0` | No — please upgrade to the latest release |

## Security Scope

Tartnik processes user-supplied 3D mesh files (`STL`, `OBJ`, `PLY`, `OFF`), calibration spreadsheets (`.csv`, `.xlsx`), and preset JSON files, and emits **AutoLISP (`.lsp`) scripts that AutoCAD executes**.

Security issues in scope include:

- **AutoLISP code injection** through untrusted filenames, design names (`--name`), or metadata strings written into `.lsp` headers or `(defun c:...)` blocks.
- **Arbitrary code execution or path traversal** when parsing untrusted mesh files, `.ajslice` project archives, preset JSON files, or calibration spreadsheets.
- **Unsafe deserialization or command injection** in subprocess invocations (for example, Blender scene rendering or FFmpeg video export).

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues.**

1. Use **GitHub Private Vulnerability Reporting** on the repository's **Security** tab (*Report a vulnerability*).
2. If Private Vulnerability Reporting is unavailable, email the maintainer directly at **mastefan@andrew.cmu.edu** with `[SECURITY] Tartnik:` in the subject line.

Please include:
- Affected version and operating system
- Steps or a minimal synthetic input file to reproduce the issue
- Potential impact (for example, AutoLISP injection or file write outside `--out`)

We aim to acknowledge reports within **5 business days** and coordinate a fix before public disclosure.
