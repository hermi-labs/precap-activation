# V2b-Auswertung (privat, mit Claude, 30.11.2026). Setzt V2B_Praeregistrierung.md woertlich um. Aufruf: v2b_analyze.py <V2b-Ordner absolut> [--out DATEI]
# Braucht scipy. Delta = BPreCap - Vergleichsform in pp, gepaart ueber die 8 Bestaetigungs-Seeds. Ausfall oder fehlender Lauf zaehlt als 90 %.
import csv, json, math, sys
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

ACTS = ('bprecap', 'relu6', 'relu', 'gelu'); SEEDS = tuple(range(42910, 42918)); SOLL = 32; AUSFALL = 0.90; ALPHA = 0.05; EPOCHS = 30
GROESSEN = {'w8a4': 'test_err_w8a4a_best', 'fp32': 'test_err_fp32', 'w8a8': 'test_err_w8a8', 'cc_w8a4': 'cc_err_w8a4a_best', 'cc_fp32': 'cc_err_fp32',
            'c101_w8a4': 'c101_err_w8a4a_best', 'c101_fp32': 'c101_err_fp32'}

def laden(ordner):
    rows = []
    for f in sorted((Path(ordner) / 'workers').glob('w*.csv')): rows += list(csv.DictReader(open(f, encoding='utf-8')))
    sel = json.loads((Path(ordner) / 'tune' / 'hp_sel.json').read_text()) if (Path(ordner) / 'tune' / 'hp_sel.json').exists() else None
    return rows, sel

def wert(r, k):
    try: v = float(r[k])
    except (KeyError, TypeError, ValueError): return None
    return v if math.isfinite(v) else None

def wtest(d, alt):
    return float(wilcoxon(d, alternative=alt, method='exact').pvalue) if np.any(d != 0) else 1.0

def zweiseitig(d, gut, schlecht, keiner):
    p = wtest(d, 'two-sided'); med = float(np.median(d))
    return {'median_delta_pp': round(med, 3), 'siege_bprecap': int(np.sum(d < 0)), 'p_zweiseitig': p,
            'urteil': (gut if med < 0 else schlecht) if p < ALPHA else keiner}

def analyse(rows, sel):
    out = {'integritaet': {}}; it = out['integritaet']
    ids = [r['run_id'] for r in rows]; it['zeilen'] = len(rows); it['soll'] = SOLL; it['run_id_eindeutig'] = len(ids) == len(set(ids))
    ok = {}
    for r in rows:
        if r['phase'] == 'confirm' and r['status'] == 'ok' and all(wert(r, k) is not None for k in GROESSEN.values()): ok[(int(r['seed']), r['act'])] = r
    it['ok'] = len(ok); it['fehlend_oder_ausfall'] = sorted(f'{a}_s{s}' for s in SEEDS for a in ACTS if (s, a) not in ok)
    it['fremde_zeilen'] = sorted(r['run_id'] for r in rows if (int(r['seed']), r['act']) not in {(s, a) for s in SEEDS for a in ACTS})
    it['epochen_wie_vorab'] = all(int(r['epochs']) == EPOCHS for r in ok.values())
    it['lr_wie_auswahl'] = sel is not None and all(abs(float(r['lr']) - float(sel[a])) < 1e-12 for (s, a), r in ok.items())
    it['falten_max_abw'] = max((float(r['fold_abw']) for r in ok.values()), default=None)
    it['vollstaendig'] = it['ok'] == SOLL and it['run_id_eindeutig'] and not it['fremde_zeilen'] and it['epochen_wie_vorab'] and it['lr_wie_auswahl']
    out['auswahl'] = sel
    def x(s, a, k): return float(ok[(s, a)][GROESSEN[k]]) if (s, a) in ok else AUSFALL
    def d(gegen, k): return np.array([100 * (x(s, 'bprecap', k) - x(s, gegen, k)) for s in SEEDS])
    def preis(a): return np.array([100 * (x(s, a, 'w8a4') - x(s, a, 'fp32')) for s in SEEDS])
    # Primaer: BPreCap gegen ReLU6, CIFAR-10-Test, w8a4 (beste Kalibrierung), exakter Wilcoxon einseitig zugunsten BPreCap
    dp = d('relu6', 'w8a4'); p1, p2, med = wtest(dp, 'less'), wtest(dp, 'two-sided'), float(np.median(dp))
    urteil = 'BPreCap besser bei 4 Bit' if (p1 < ALPHA and med < 0) else ('ReLU6 besser bei 4 Bit' if (p2 < ALPHA and med > 0) else 'unklar')
    out['primaer'] = {'delta_pp': [round(float(q), 2) for q in dp], 'median_delta_pp': round(med, 3), 'siege_bprecap': int(np.sum(dp < 0)),
                      'niederlagen_bprecap': int(np.sum(dp > 0)), 'p_einseitig': p1, 'p_zweiseitig': p2, 'urteil': urteil, 'mindestens_1pp': bool(med <= -1.0)}
    # Sekundaer (feste Regeln, ohne Holm)
    out['S1_relu_w8a4'] = zweiseitig(d('relu', 'w8a4'), 'BPreCap besser als ReLU bei 4 Bit', 'ReLU besser bei 4 Bit', 'kein Unterschied gezeigt')
    out['S2_gelu_w8a4'] = zweiseitig(d('gelu', 'w8a4'), 'BPreCap besser als GELU bei 4 Bit', 'GELU besser bei 4 Bit', 'kein Unterschied gezeigt')
    s3 = zweiseitig(d('relu6', 'fp32'), 'BPreCap besser in fp32', 'ReLU6 besser in fp32', 'kein Unterschied gezeigt in fp32')
    s3['kostet_mehr_als_0_5pp'] = bool(s3['median_delta_pp'] > 0.5); out['S3_relu6_fp32'] = s3
    out['S4_cifar10c_w8a4'] = zweiseitig(d('relu6', 'cc_w8a4'), 'BPreCap besser auf CIFAR-10-C bei 4 Bit', 'ReLU6 besser auf CIFAR-10-C bei 4 Bit', 'kein Unterschied gezeigt')
    out['S5_cifar101_w8a4'] = zweiseitig(d('relu6', 'c101_w8a4'), 'BPreCap besser auf CIFAR-10.1 bei 4 Bit', 'ReLU6 besser auf CIFAR-10.1 bei 4 Bit', 'kein Unterschied gezeigt')
    out['S6_preis'] = zweiseitig(preis('bprecap') - preis('relu6'), 'BPreCap kleinerer 4-Bit-Preis', 'ReLU6 kleinerer 4-Bit-Preis', 'kein Unterschied gezeigt')
    # nur beschrieben
    out['median_absolut_pp'] = {f'{a}_{k}': round(float(np.median([100 * x(s, a, k) for s in SEEDS])), 2) for a in ACTS for k in GROESSEN}
    out['preis_median_pp'] = {a: round(float(np.median(preis(a))), 2) for a in ACTS}
    out['beste_kalibrierung'] = {a: sorted(r['w8a4a_best_cal'] for (s, b), r in ok.items() if b == a) for a in ACTS}
    out['cc_fp32_gegen_relu6'] = {'median_delta_pp': round(float(np.median(d('relu6', 'cc_fp32'))), 3)}
    out['c101_fp32_gegen_relu6'] = {'median_delta_pp': round(float(np.median(d('relu6', 'c101_fp32'))), 3)}
    out['bereich'] = {a: {k: round(float(np.median([float(r[k]) for (s, b), r in ok.items() if b == a])), 3) if any(b == a for (s, b) in ok) else None
                          for k in ('act_lo_max_median', 'act_hi_max_median', 'act_absmax_max')} for a in ACTS}
    out['tabelle'] = [{'seed': s, **{f'{a}_{k}': round(100 * x(s, a, k), 2) for a in ACTS for k in ('fp32', 'w8a4')}} for s in SEEDS]
    return out

if __name__ == '__main__':
    o = Path(sys.argv[1]); assert o.is_absolute(), 'Ordner absolut angeben'
    res = analyse(*laden(o)); txt = json.dumps(res, indent=1)
    ziel = Path(sys.argv[sys.argv.index('--out') + 1]) if '--out' in sys.argv else o / 'analysis' / 'v2b_ergebnis.json'
    ziel.parent.mkdir(parents=True, exist_ok=True); ziel.write_text(txt); print(txt)
