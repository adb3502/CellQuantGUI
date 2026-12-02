# Installing CellQuant on a lab PC

CellQuant is installed once per computer and then works for every Windows account on it.

## What you receive

Two files. Keep them together in the same folder:

- `CellQuant-Setup-<version>.exe` - the installer
- `cellquant-engine.zip` - the analysis engine and the built-in model weights (several GB)

The installer will refuse to run if the zip is not next to it. Do not unzip the zip yourself.

## Install

1. Copy both files to the computer (a local disk or a USB drive both work).
2. Right-click `CellQuant-Setup-<version>.exe` and choose **Run as administrator**.
3. Click through the installer. The step "Installing the analysis engine" takes a few
   minutes; the window can look idle, so please wait.
4. When it finishes, start **CellQuant** from the Start menu. Every Windows account on
   the computer sees the same Start-menu entry.

The program is installed in `C:\Program Files\CellQuant`. Ordinary accounts can run it but
cannot change it. Fine-tuned models are stored per Windows account and are not shared between accounts. Shared data (the user database and the GPU queue) lives in
`C:\ProgramData\CellQuant`, which every account can read and write.

## First launch

The first person to open CellQuant on a computer sees one of two screens:

- **Create the administrator account** - choose a username and password. Do this on a
  fresh computer.
- **Import the old database** - to keep users, projects and history from the earlier
  Docker/WSL version of CellQuant, first copy the database out of the old container, then
  pick the file in CellQuant:

  ```powershell
  wsl -e bash -lc 'docker cp cellquant:/data/cellquant.db /mnt/c/Users/Public/cellquant.db'
  ```

  This writes `C:\Users\Public\cellquant.db`. Select that file when asked, and delete the
  copy afterwards because it contains password hashes.

## Updating

Copy the new `CellQuant-Setup-<version>.exe` and the new `cellquant-engine.zip` to the
computer and run the installer as administrator over the existing installation. Close
CellQuant on all accounts first (use Task Manager if another user is signed in). The
installer replaces the program and the engine and keeps all data and settings. If it
reports that the old engine could not be removed, something is still running: close it
and run the installer again.

## Uninstalling

Open **Settings > Apps > Installed apps**, find **CellQuant** and choose Uninstall (or run
the uninstaller from the Start menu). This removes the program, the engine and the model
weights.

It deliberately leaves behind:

- `C:\ProgramData\CellQuant` - the shared database, secret and GPU lock
- `%LOCALAPPDATA%\CellQuant` in each user profile - logs and caches
- Every user's own image folders and `<folder>_output` results

Delete those folders by hand only if you want the data gone for good.

## Troubleshooting

Logs are per user, in `%LOCALAPPDATA%\CellQuant\logs` (paste that path into the File
Explorer address bar). Send the newest files from there when reporting a problem.
