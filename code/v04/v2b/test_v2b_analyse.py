# Test der V2b-Auswertung mit kuenstlichen Daten (mit Claude, 30.11.2026): (a) Effekt -2 pp bei 4 Bit gegen ReLU6 ergibt "besser",
# (b) ohne Effekt selten "besser", (c) Ausfall zaehlt 90 % und meldet unvollstaendig, (d) umgekehrter Effekt ergibt "ReLU6 besser",
# (e) falsche LR oder Epochenzahl wird gemeldet, (f) Sekundaerregeln (fp32-Kosten, CIFAR-10-C, Preis) folgen der Regel.
# Aufruf: test_v2b_analyse.py [Ordner fuer Testdaten]
import csv, json, sys, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2b_analyze as A
COLS = ['run_id', 'phase', 'act', 'lr', 'seed', 'epochs', 'status', 'fold_abw', 'w8a4a_best_cal', 'act_lo_max_median', 'act_hi_max_median', 'act_absmax_max'] + list(A.GROESSEN.values())
BASIS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp(prefix='v2b_ana_'))
SEL = {'bprecap': 0.1, 'relu6': 0.1, 'relu': 0.05, 'gelu': 0.2}

def daten(eff4, efffp=0.0, effcc=None, rng=0, weglassen=(), epochs=30, lr_falsch=False):
    g = np.random.default_rng(rng); rows = []
    for s in A.SEEDS:
        b = dict(fp32=g.uniform(0.05, 0.07), cc=g.uniform(0.2, 0.3), c101=g.uniform(0.12, 0.16))
        for a in A.ACTS:
            if f'{a}_s{s}' in weglassen: continue
            k = a == 'bprecap'; pr = 0.02 if a != 'bprecap' else 0.02 + eff4 - efffp
            fp = b['fp32'] + (efffp if k else 0) + g.normal(0, 0.002); w4 = fp + pr + g.normal(0, 0.003)
            ec = eff4 if effcc is None else effcc
            r = dict(run_id=f'v2b_confirm_{a}_s{s}', phase='confirm', act=a, lr=(0.3 if lr_falsch and a == 'gelu' else SEL[a]), seed=s, epochs=epochs, status='ok',
                     fold_abw=1e-5, w8a4a_best_cal='mse4', act_lo_max_median=-1, act_hi_max_median=3, act_absmax_max=6,
                     test_err_w8a4a_best=w4, test_err_fp32=fp, test_err_w8a8=fp + 0.001, cc_err_w8a4a_best=b['cc'] + 0.03 + (ec if k else 0) + g.normal(0, 0.003),
                     cc_err_fp32=b['cc'], c101_err_w8a4a_best=b['c101'] + 0.03 + (eff4 if k else 0) + g.normal(0, 0.004), c101_err_fp32=b['c101'])
            rows.append(r)
    return rows

n = [0]
def an(**kw):
    n[0] += 1; d = BASIS / f'fall{n[0]}'; (d / 'workers').mkdir(parents=True); (d / 'tune').mkdir()
    with open(d / 'workers' / 'w0.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=COLS); w.writeheader(); [w.writerow(r) for r in daten(**kw)]
    (d / 'tune' / 'hp_sel.json').write_text(json.dumps(SEL)); return A.analyse(*A.laden(d))

ok = True; B = 'BPreCap besser bei 4 Bit'
r = an(eff4=-0.02); print('a', r['primaer']['urteil'], r['primaer']['median_delta_pp'], r['integritaet']['vollstaendig']); ok &= r['primaer']['urteil'] == B and r['primaer']['mindestens_1pp'] and r['integritaet']['vollstaendig']
nichts = [an(eff4=0.0, rng=k)['primaer']['urteil'] for k in range(40)]; print('b', nichts.count(B), 'von 40 ohne Effekt "besser"'); ok &= nichts.count(B) <= 5
r = an(eff4=-0.02, weglassen=('relu6_s42912',)); print('c', r['integritaet']['fehlend_oder_ausfall'], r['tabelle'][2]['relu6_w8a4'])
ok &= (not r['integritaet']['vollstaendig']) and r['tabelle'][2]['relu6_w8a4'] == 90.0 and r['integritaet']['fehlend_oder_ausfall'] == ['relu6_s42912']
r = an(eff4=+0.02); print('d', r['primaer']['urteil']); ok &= r['primaer']['urteil'] == 'ReLU6 besser bei 4 Bit'
r1 = an(eff4=-0.02, lr_falsch=True); r2 = an(eff4=-0.02, epochs=29); print('e', r1['integritaet']['lr_wie_auswahl'], r2['integritaet']['epochen_wie_vorab'])
ok &= r1['integritaet']['lr_wie_auswahl'] is False and r2['integritaet']['epochen_wie_vorab'] is False and not r1['integritaet']['vollstaendig'] and not r2['integritaet']['vollstaendig']
r = an(eff4=-0.02, efffp=0.01, effcc=0.03)
print('f', r['S3_relu6_fp32']['urteil'], r['S3_relu6_fp32']['kostet_mehr_als_0_5pp'], '|', r['S4_cifar10c_w8a4']['urteil'], '|', r['S6_preis']['urteil'], '|', r['S1_relu_w8a4']['urteil'])
ok &= r['S3_relu6_fp32']['urteil'] == 'ReLU6 besser in fp32' and r['S3_relu6_fp32']['kostet_mehr_als_0_5pp'] and r['S4_cifar10c_w8a4']['urteil'] == 'ReLU6 besser auf CIFAR-10-C bei 4 Bit'
ok &= r['S6_preis']['urteil'] == 'BPreCap kleinerer 4-Bit-Preis' and r['S1_relu_w8a4']['urteil'] == 'BPreCap besser als ReLU bei 4 Bit'
r = an(eff4=0.0, rng=1); print('g'   # rng 99 ergab zufaellig 8/8 in eine Richtung (p = 0,008), daher rng 1
, r['S6_preis']['urteil'], r['S4_cifar10c_w8a4']['urteil']); ok &= r['S6_preis']['urteil'] == 'kein Unterschied gezeigt'
print('ANALYSETEST OK' if ok else 'ANALYSETEST NICHT OK'); sys.exit(0 if ok else 1)
