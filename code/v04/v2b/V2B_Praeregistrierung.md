# V2b – Präregistrierung (privat, mit Claude)

Entwurf: 30.11.2026. Freeze erst beim Start auf Aarons PC durch `v2b_launch.py`, nach Aarons Freigabe. PreCap, BPreCap, die Hülle und das Rezept gehen auf Aarons Ideen zurück.

## Vorgeschichte

- **v0.4 (öffentlich):** In tiefen CNNs **ohne Normierung und ohne Residuen** (L = 50, CIFAR-10) hat BPreCap bei 4-Bit-PTQ einen kleineren Testfehler als SELU (−2,55 pp) und TAT (−13,73 pp), 12/12. In fp32 ist BPreCap 1,6–3,2 pp schlechter. Der Vorteil ist ein kleinerer Quantisierungspreis. C7 hat das mit PyTorch/CUDA auf der RTX 4070 bestätigt.
- **Offen** (Plan v0.5, Kritik auf Reddit 29.11.): Trägt das in einem Standardnetz mit BatchNorm und Residuen, gegen die Formen, die man dort tatsächlich benutzt (ReLU, ReLU6, GELU)? Und auf neuen Testdaten und unter Störungen?
- **Literatur:** ReLU6 ist die übliche begrenzte Form für Quantisierung (MobileNetV2). PACT lernt die Grenze im Training (QAT). Diese Studie bleibt bei PTQ wie v0.4. QAT wäre eine eigene Frage.

## Frage

Hat ein ResNet-18 mit BatchNorm auf CIFAR-10 mit BPreCap nach 4-Bit-PTQ einen kleineren Testfehler als dasselbe Netz mit ReLU6?

## Die eine Änderung

Die Aktivierungsfunktion. Alles andere ist in allen Armen gleich.

| Arm | Form |
|---|---|
| **bprecap** | BPreCap unverändert in der v0.4-Form: Kern mit λ = 1,7524206867535228, α = 1,6813138724568801, b = 0,4647301472997325 (`studien/v2a2/kL2B_d50.json`), s = 1,5, c = 1, Hülle M = 3, ρ = 0,8. Bereich etwa [−2,29, 3,00] |
| **relu6** | `F.relu6` (primärer Vergleich) |
| **relu** | `F.relu` |
| **gelu** | `F.gelu` (exakt) |

BPreCap wird nicht an dieses Netz angepasst. Die Konstanten sind für ein normierungsfreies Netz mit 50 Schichten berechnet. Hier sorgt BatchNorm vor jeder Aktivierung für Eingänge nahe N(0, 1), wofür der Fixpunkt (E f = 0, E f² = 1) gebaut ist.

**Netz und Training (alle Arme):**
- ResNet-18, CIFAR-Variante: 3×3-Stamm mit 64 Kanälen, kein Max-Pool, 4 Stufen mit je 2 BasicBlocks (64, 128, 256, 512), Abkürzung mit 1×1-Faltung und BN bei Formwechsel, globales Mittel, Linearschicht. 11,17 Mio. Parameter. PyTorch-Standard-Init, Seed über `torch.manual_seed(seed)`.
- Daten: CIFAR-10, Training auf den ersten 45 000 Trainingsbildern, Validierung auf den letzten 5 000. Normierung je Kanal (Standardwerte). Augmentierung: Zufallsausschnitt mit Rand 4 und waagerechtes Spiegeln, Zufall aus `numpy.default_rng(seed + 7)`.
- SGD mit Nesterov-Impuls 0,9, Batch 256, 30 Epochen (5 250 Schritte), Weight Decay 5e-4 auf Faltungs- und Linear-Gewichte (nicht auf BN und Bias). LR: 2 Epochen linearer Anlauf, dann Kosinus auf 0.
- bf16-Autocast auf CUDA. BPreCap rechnet intern in float32 (eigene Ableitung, gegen die Referenz geprüft).
- Bewertet wird das Modell am Ende des Trainings, ohne frühes Stoppen.

**Tuning (je Form getrennt):** Spitzen-LR aus {0,05, 0,1, 0,2}, Tuning-Seeds 42900 und 42901, also 24 Läufe. Gewählt wird je Form die LR mit dem kleinsten mittleren fp32-Val-Fehler. Ausfall zählt als 1,0, bei Gleichstand gilt die kleinere LR. Die Wahl erfolgt automatisch im Code (`tune/hp_sel.json`). Das Tuning sieht keine Testdaten und keine Quantisierung.

**PTQ (Bestätigung):**
- BN wird in die vorangehende Faltung gefaltet (geprüft: gleiche Ausgabe bis 1e-3).
- Gewichte int8 symmetrisch je Ausgangskanal, alle Faltungen und die Linearschicht.
- 19 Quantisierungspunkte, nämlich die Eingänge aller Faltungen und der Linearschicht: das Bild (immer 8 Bit symmetrisch), die 17 Aktivierungsausgänge und der Pool-Ausgang.
- Modi: fp32, w8a8 (symmetrisch, max) und w8a4 asymmetrisch je Tensor mit fünf Kalibrierungen (max, p999, p9999, p99999, mse4), wie in v0.4 und C7.
- Kalibrierung auf den ersten 1 000 Trainingsbildern ohne Augmentierung. Die beste Kalibrierung je Netz wird auf denselben 1 000 Bildern gewählt (`w8a4a_best`). Die Testdaten werden nur gemessen.

**Testdaten:** CIFAR-10-Test (10 000), CIFAR-10.1 v6 (2 000, Recht et al. 2019), CIFAR-10-C (15 Standard-Störungen × 5 Schweregrade × 10 000, Hendrycks und Dietterich 2019, Zenodo 2535967). CIFAR-10.1 und -C werden in fp32 und mit `w8a4a_best` gemessen. Die Hashes stehen in `data/cifar10_1/SHA256.txt` und `data/cifar10_c/SHA256.txt`, das Tar-Archiv hat MD5 56bf5dcef84df0e2308c6dcbcbbd8499.

## Seeds

- Tuning: 42900, 42901. Bestätigung: 42910 bis 42917 (8 Seeds), disjunkt zu allen bisherigen Studien.
- Gepaart je Seed: gleiche Init-Zufallszahlen (soweit die Formen gleich sind), gleiche Batch-Reihenfolge und Augmentierung.

## Primärtest

- Für jeden Bestätigungs-Seed: Δ = Testfehler (CIFAR-10, `w8a4a_best`) BPreCap − ReLU6, in pp.
- Ein Ausfall oder fehlender Lauf zählt als 90 %.
- Exakter Wilcoxon-Vorzeichen-Rang-Test über 8 Seeds, **einseitig zugunsten BPreCap**, zweiseitig mitberichtet.

**Regel:**
- Bei p (einseitig) < 0,05 und negativem Median lautet das Urteil „BPreCap besser bei 4 Bit“.
- Bei p (zweiseitig) < 0,05 und positivem Median lautet es „ReLU6 besser bei 4 Bit“.
- Sonst „unklar“.
- Berichtet wird zusätzlich, ob der Median mindestens 1 pp beträgt.

## Sekundäres (feste Regeln, ohne Holm, jeweils exakter Wilcoxon zweiseitig, BPreCap − Vergleich)

| Test | Größe | Urteil bei p < 0,05 |
|---|---|---|
| S1 | gegen ReLU, CIFAR-10, w8a4 | „BPreCap besser als ReLU bei 4 Bit“ bzw. „ReLU besser bei 4 Bit“ |
| S2 | gegen GELU, CIFAR-10, w8a4 | entsprechend |
| S3 | gegen ReLU6, CIFAR-10, fp32 | „BPreCap besser in fp32“ bzw. „ReLU6 besser in fp32“; dazu berichtet, ob BPreCap im Median mehr als 0,5 pp kostet |
| S4 | gegen ReLU6, CIFAR-10-C (Mittel der 15 Störungen), w8a4 | entsprechend |
| S5 | gegen ReLU6, CIFAR-10.1, w8a4 | entsprechend |
| S6 | 4-Bit-Preis (w8a4 − fp32), BPreCap gegen ReLU6 | „BPreCap kleinerer 4-Bit-Preis“ bzw. „ReLU6 kleinerer 4-Bit-Preis“ |

Sonst jeweils „kein Unterschied gezeigt“.

**Nur beschrieben:** Mediane aller Formen in allen Modi, w8a8, 4-Bit-Preis je Form, beste Kalibrierung je Form, CIFAR-10-C und CIFAR-10.1 in fp32, einzelne Störungen, Wertebereiche der Aktivierungen, gewählte LR, Laufzeit.

## Vorab-Wahrscheinlichkeiten

| Aussage | Wahrscheinlichkeit |
|---|---|
| Primär „BPreCap besser bei 4 Bit“ | 0,35 |
| Primär „ReLU6 besser bei 4 Bit“ | 0,30 |
| S3: BPreCap kostet in fp32 mehr als 0,5 pp | 0,55 |
| S6 „BPreCap kleinerer 4-Bit-Preis“ | 0,45 |
| S1 „BPreCap besser als ReLU bei 4 Bit“ | 0,50 |
| S4 gleiche Richtung wie der Primärtest und p < 0,05 | 0,30 |

Begründung: BPreCaps Vorteil kam bisher aus der Tiefe ohne Normierung, wo sich Fehler über 50 Schichten aufschaukeln. Hier sind es 17 Aktivierungen mit BN und Residuen. ReLU6 ist ebenfalls begrenzt und für Quantisierung gebaut. Gegen das unbegrenzte ReLU sind die Chancen besser.

## Grenzen

- Ein Datensatz für das Training, eine Architektur, 30 Epochen (kein Spitzenrezept, erwartet etwa 5–7 % fp32-Fehler).
- Nur PTQ mit Quantisierung je Tensor. Kein QAT, kein PACT, kein LSQ. Je-Kanal-Aktivierungen oder bessere PTQ-Verfahren (z. B. AdaRound) könnten den Abstand verändern.
- BPreCap mit den Konstanten aus v0.4, nicht für dieses Netz berechnet.
- Die LR ist für fp32 getunt, nicht für 4 Bit. Das gilt für alle Formen gleich.
- Läuft auf einer Plattform (RTX 4070, PyTorch). bf16-Training.
- CIFAR-10-C misst Robustheit gegen künstliche Störungen, keinen echten Einsatz.

## Konstanten und Ablauf

- **Soll:** 24 Tuning-Zeilen, 32 Bestätigungszeilen (4 Formen × 8 Seeds).
- **1 Worker** auf der RTX 4070, gestartet durch Aaron über `v2b_launch.py` (Datenprüfung per SHA-256, Freeze, Selbsttest, Auswertungstest, Rauchtest, Start).
- **Dauer:** wird nach dem Rauchtest eingetragen (Schätzung 5–15 min je Lauf, zusammen 5–14 h).
- Auswertung auf dem Mac mit `v2b_analyze.py` (scipy), danach Hash-Prüfung.
