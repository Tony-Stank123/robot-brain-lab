# The Windows app

`Robot Brain Lab Setup.exe` installs the lab as an ordinary Windows app: its own window, a Start menu entry, and an entry under
**Installed apps** to remove it. It needs no administrator rights, no Python and no terminal.

## Make the setup file

On Windows, from the project folder:

```powershell
uv run python packaging/windows/build.py
```

The result is `dist/Robot Brain Lab Setup.exe`, or in another folder with `--out FOLDER`. Add `--same-packages` when only our own code changed; that
takes well under a minute. The version number comes from `pyproject.toml`.
If the web page changed, build it first (see the main README).

## What is in it

| Part | What it is |
|---|---|
| `App.cs` | The window, the setup and the uninstaller in one small program. It is compiled by the C# compiler inside Windows |
| `engine` | Python, MuJoCo, PyTorch without the graphics card parts, and our code. The same versions as in `uv.lock` |
| `scene.jpg` | The picture in the setup window, taken from the app's own 3D view. The icon is drawn from `web/src/icon.svg` |
| `training.txt` | The list of extra packages that training needs. The app downloads them when you ask for it, and checks every file's hash |

The page is drawn by WebView2, the Edge engine that is part of Windows 11. So the app doesn't need to bring a browser.

## How it stays small

- The NVIDIA parts are left out until someone wants to train. They are by far the biggest.
- Headers, tests and tools that only matter when developing are removed.
- Windows keeps the installed files compressed (`compact /exe:lzx`). They open as usual.

## Where things are

| Folder | What |
|---|---|
| `%LOCALAPPDATA%\RobotBrainLab` | The app. `log.txt` is the place to look when something goes wrong, and `log-before.txt` has the time before that |
| `%USERPROFILE%\Robot Brain Lab` | Your brains, sensors, rewards, worlds and training runs. Uninstalling keeps this folder |

Options for trying things out: `--quiet` installs without a window, and `--dir FOLDER` installs somewhere else, without shortcuts. The
variable `ROBOTLAB_WORK` moves the folder with your work.

## Not signed

The setup file has no code signing certificate. [docs/SELLING.md](../../docs/SELLING.md) compares the ways to get one, and the Microsoft Store, which signs for free. Windows SmartScreen therefore warns people who download it
("Windows protected your PC"), and a PC with Smart App Control turned on may refuse it.

## Mac

The engine and the page should run on a Mac, though nobody has tried it. A Mac needs its own small window program (App.cs is about 1300 lines), and training needs
an NVIDIA card, which Macs don't have. So a Mac version could play, build and test, but not train.
