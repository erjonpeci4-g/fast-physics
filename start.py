"""Sets everything up and opens Fast Physics. Run it again any time; only the first start is slow.

python start.py

First start: installs JAX and NumPy (about 120 MB). It runs on the processor; no graphics card and no simulation software needed.
"""
import subprocess, sys, threading, time, urllib.request, venv, webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENV = HERE / '.venv-app'
PY = ENV / ('Scripts/python.exe' if sys.platform == 'win32' else 'bin/python')
URL = 'http://127.0.0.1:8046'


def up():
    try:
        return urllib.request.urlopen(URL + '/api/state', timeout=3).status == 200
    except OSError:
        return False


def packages():
    done, wanted = ENV / 'installed.txt', (HERE / 'requirements.txt').read_text()
    if PY.exists() and done.exists() and done.read_text() == wanted:
        return
    print('Installing the Python packages (only the first time)...')
    if not PY.exists():
        venv.create(ENV, with_pip=True)
    subprocess.run([PY, '-m', 'pip', 'install', '-q', '--disable-pip-version-check', '-r', HERE / 'requirements.txt'], check=True)
    done.write_text(wanted)


def open_page():
    for _ in range(300):
        if up():
            print('Ready. Press Ctrl+C here to stop.')
            return webbrowser.open(URL)
        time.sleep(1)


if __name__ == '__main__':
    if not (3, 12) <= sys.version_info[:2] <= (3, 14):
        sys.exit('This needs Python 3.12 to 3.14: https://www.python.org/downloads')
    if not list((HERE / 'app/model').glob('*.npz')):
        sys.exit('The trained networks are missing. They are in the zip, or train them: see README.md.')
    if up():
        print(f'Already running: {URL}')
        webbrowser.open(URL)
        sys.exit()
    try:
        packages()
        if '--no-browser' not in sys.argv:
            threading.Thread(target=open_page, daemon=True).start()
        subprocess.run([PY, HERE / 'app/server.py'], cwd=HERE)
    except subprocess.CalledProcessError:
        sys.exit('Installing did not work. Check your internet connection and run this again.')
    except KeyboardInterrupt:
        pass
