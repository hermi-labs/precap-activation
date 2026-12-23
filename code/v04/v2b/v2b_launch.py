# V2b starten (Windows/Linux/macOS, ohne screen): Datenpruefung (SHA-256 aus data_sha256.json), Einfrieren, Selbsttest, Auswertungstest,
# Rauchtest (je Form 1 Epoche mit voller Messung, misst das Tempo), dann 1 Worker als losgeloester Prozess mit Log.
# START NUR NACH AARONS FREIGABE. Mit Claude geschrieben (aus c7_launch.py).
# Aufruf: python v2b_launch.py [--device cuda] [--workers 1] [--nur-tests]
import argparse, hashlib, json, os, subprocess, sys
from datetime import datetime
from pathlib import Path
H = Path(__file__).resolve().parent; PY = sys.executable
DATA = Path(os.environ.get('PRECAP_DATA', str(H.parent.parent / 'data')))
FREEZE = ['v2b_run.py', 'v2b_analyze.py', 'v2b_launch.py', 'test_v2b_analyse.py', 'V2B_Praeregistrierung.md', 'data_sha256.json']
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()
def log(msg):
    (H / 'logs').mkdir(exist_ok=True)
    with open(H / 'logs' / 'launch.txt', 'a', encoding='utf-8') as f: f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}\n")
    print(msg, flush=True)
def stop(msg): log('ABBRUCH: ' + msg); sys.exit(1)
def step(name, args, must, out):
    env = dict(os.environ, PRECAP_DATA=str(DATA), PYTHONIOENCODING='utf-8')
    r = subprocess.run([PY] + args, cwd=H, capture_output=True, text=True, env=env); (H / 'meta').mkdir(exist_ok=True)
    (H / 'meta' / out).write_text(r.stdout + '\n--- stderr ---\n' + r.stderr, encoding='utf-8')
    if r.returncode != 0 or must not in r.stdout: stop(f'{name} nicht ok (siehe meta/{out})')
    log(f'{name} ok')
def main():
    p = argparse.ArgumentParser(); p.add_argument('--device', default='cuda'); p.add_argument('--workers', type=int, default=1); p.add_argument('--nur-tests', action='store_true'); a = p.parse_args()
    if (H / 'workers').exists() or (H / 'tune').exists(): stop('Ergebnisordner workers/ oder tune/ existiert schon')
    soll = json.loads((H / 'data_sha256.json').read_text())
    for rel, h in soll.items():
        q = DATA / rel
        if not q.exists() or sha(q) != h: stop(f'Datei {q} fehlt oder SHA-256 weicht ab')
    log(f'Daten ok ({len(soll)} Dateien, SHA-256 wie auf dem Mac)')
    import torch
    info = dict(python=sys.version.split()[0], torch=torch.__version__, cuda=torch.version.cuda, cuda_ok=torch.cuda.is_available(),
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, platform=sys.platform)
    log('Umgebung ' + json.dumps(info))
    if a.device == 'cuda' and not info['cuda_ok']: stop('CUDA nicht verfuegbar')
    (H / 'meta').mkdir(exist_ok=True)
    with open(H / 'meta' / 'frozen_sha256.txt', 'w', encoding='utf-8') as f:
        for x in FREEZE: f.write(f'{sha(H / x)}  {x}\n')
    (H / 'meta' / 'frozen_at.txt').write_text(datetime.now().astimezone().isoformat(timespec='seconds'), encoding='utf-8'); log('eingefroren')
    step('Selbsttest', ['v2b_run.py', '--selfcheck', '--device', a.device], '"ok": true', 'selfcheck.json')
    step('Auswertungstest', ['test_v2b_analyse.py', str(H / 'meta' / 'analysetest')], 'ANALYSETEST OK', 'auswertungstest.txt')
    step('Rauchtest', ['v2b_run.py', '--smoke', '--device', a.device], 'smoke v2b_confirm_gelu', 'rauchtest.txt')
    n_ok = (H / 'meta' / 'rauchtest.txt').read_text(encoding='utf-8').count(' ok ')
    if n_ok != 4: stop(f'Rauchtest: {n_ok} statt 4 ok-Zeilen')
    if a.nur_tests: log('nur Tests, kein Start'); return
    flags = 0
    if sys.platform == 'win32': flags = 0x00000008 | 0x00000200 | 0x01000000   # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_BREAKAWAY_FROM_JOB
    env = dict(os.environ, PRECAP_DATA=str(DATA), PYTHONIOENCODING='utf-8')
    for w in range(a.workers):
        lf = open(H / 'logs' / f'w{w}.log', 'a', encoding='utf-8')
        args = [PY, 'v2b_run.py', '--worker', str(w), '--workers', str(a.workers), '--device', a.device]
        try: pr = subprocess.Popen(args, cwd=H, stdout=lf, stderr=subprocess.STDOUT, env=env, creationflags=flags, start_new_session=(sys.platform != 'win32'))
        except OSError:
            pr = subprocess.Popen(args, cwd=H, stdout=lf, stderr=subprocess.STDOUT, env=env, creationflags=flags & ~0x01000000); log('WARNUNG: Breakaway nicht erlaubt, SSH-Sitzung offen lassen oder per Aufgabenplanung starten')
        log(f'Worker {w} gestartet, PID {pr.pid}')
    log(f'gestartet, {a.workers} Worker, 24 Tuning- und 32 Bestaetigungslaeufe')
if __name__ == '__main__': main()
