# V2b – Auswertung (mit Claude)

Stand: 10.12.2026, 06:39. Präregistrierung: `V2B_Praeregistrierung.md`, Freeze 09.12.2026 16:45:20 auf einem Windows-PC mit RTX 4070. Hash-Prüfung der 6 eingefrorenen Dateien: OK (die Hash-Datei vom PC hat Windows-Zeilenenden, geprüft mit `tr -d '\r' < meta/frozen_sha256.txt | shasum -a 256 -c -`). Skript, Auswertung und Präregistrierung sind bytegleich mit den Mac-Kopien.

Rohdaten: `workers/`, `tune/workers/`, `logs/`. Analyse-Ausgabe: `analysis/v2b_analyse.json` und `analysis/v2b_analyse_ausgabe.txt`, erzeugt mit
`python -I v2b_analyze.py <absoluter Pfad zu diesem Ordner> --out analysis/v2b_analyse.json`.

## Urteil

**Primär: „ReLU6 besser bei 4 Bit“.** In ResNet-18 mit BatchNorm auf CIFAR-10 hat BPreCap nach 4-Bit-PTQ einen um 4,0 pp höheren Testfehler als ReLU6, 0 von 8 Seeds zugunsten von BPreCap, p (zweiseitig) = 0,0078 (kleinstmöglicher Wert bei n = 8). Mindestens 1 pp Vorteil für BPreCap: nein.

Der Grund liegt nicht in der Quantisierung, sondern schon in fp32: BPreCap ist dort ebenso 4,0 pp schlechter (S3). Der 4-Bit-Preis ist bei BPreCap und ReLU6 gleich klein (S6, kein Unterschied).

## Primärtest

| Größe | BPreCap | ReLU6 | Δ Median (pp) | Siege BPreCap | p einseitig | p zweiseitig | Urteil |
|---|---|---|---|---|---|---|---|
| Testfehler CIFAR-10, `w8a4a_best` (Median %) | 11,54 | 7,46 | +4,005 | 0/8 | 1,0 | 0,0078 | ReLU6 besser bei 4 Bit |

Δ je Seed (42910–42917): 4,39, 4,17, 3,73, 4,63, 4,03, 3,64, 3,93, 3,98 pp.

## Sekundärtests (feste Regeln, ohne Holm)

| Test | Vergleich | Δ Median (pp) | Siege BPreCap | p zweiseitig | Urteil |
|---|---|---|---|---|---|
| S1 | gegen ReLU, w8a4 | +4,19 | 0/8 | 0,0078 | ReLU besser bei 4 Bit |
| S2 | gegen GELU, w8a4 | +1,465 | 2/8 | 0,039 | GELU besser bei 4 Bit |
| S3 | gegen ReLU6, fp32 | +3,975 | 0/8 | 0,0078 | ReLU6 besser in fp32; BPreCap kostet mehr als 0,5 pp: ja |
| S4 | gegen ReLU6, CIFAR-10-C, w8a4 | +5,756 | 0/8 | 0,0078 | ReLU6 besser auf CIFAR-10-C bei 4 Bit |
| S5 | gegen ReLU6, CIFAR-10.1, w8a4 | +5,175 | 0/8 | 0,0078 | ReLU6 besser auf CIFAR-10.1 bei 4 Bit |
| S6 | 4-Bit-Preis, gegen ReLU6 | +0,005 | 3/8 | 0,398 | kein Unterschied gezeigt |

Hinweis zu S6: Ein Seed hat Δ = 0. scipy kann den exakten Test dann nicht rechnen und weicht auf die Normalnäherung aus (Warnung in der Ausgabe). Das ist das eingefrorene Verhalten von Zeile 24. Am Urteil ändert es nichts (p weit über 0,05).

Nachtrag 22.12.2026 (Nachprüfung, mit Claude): Ohne den Seed mit Δ = 0 bleiben 7 Paare, darunter zwei gleiche Beträge (0,01). Der exakte zweiseitige Test über alle 2⁷ Vorzeichen mit Mittelrängen ergibt p = 0,48 statt 0,398. Das Urteil „kein Unterschied gezeigt“ bleibt. Die eingefrorene Ausgabe ist unverändert (scipy 1.13.1 in der Umgebung der Auswertung).

## Beschrieben (nur deskriptiv)

Mediane Testfehler in %:

| Form | gewählte LR | fp32 | w8a8 | w8a4 best | 4-Bit-Preis | CIFAR-10.1 fp32 / w8a4 | CIFAR-10-C fp32 / w8a4 | Bereich |
|---|---|---|---|---|---|---|---|---|
| BPreCap | 0,2 | 11,21 | 11,18 | 11,54 | 0,25 | 20,27 / 20,60 | 34,59 / 34,74 | [−2,29, 3,00] |
| ReLU6 | 0,1 | 7,29 | 7,25 | 7,46 | 0,19 | 14,90 / 15,38 | 28,47 / 28,77 | [0, 6] |
| ReLU | 0,2 | 6,96 | 7,01 | 7,36 | 0,35 | 14,47 / 14,90 | 28,80 / 28,64 | Median 26,9, größter 29,5 |
| GELU | 0,2 | 6,58 | 6,65 | 9,98 | 3,41 | 13,90 / 18,90 | 28,59 / 34,46 | Median 27,0, größter 29,9 |

- Tuning, mittlerer Val-Fehler über 2 Seeds (LR 0,05 / 0,1 / 0,2): BPreCap 11,32 / 10,82 / 10,31; ReLU6 7,37 / 6,45 / 6,52; ReLU 7,26 / 6,76 / 6,41; GELU 6,82 / 6,57 / 6,12.
- Beste Kalibrierung: BPreCap meist p999 oder mse4, ReLU6 gemischt, ReLU meist p9999, GELU immer p999.
- GELU ist in fp32 die beste Form, verliert bei 4 Bit aber 3,4 pp (unbegrenzte Ausreißer, im Median 27, höchstens 29,9). Die begrenzten Formen (BPreCap, ReLU6) haben den kleinsten 4-Bit-Preis.
- Laufzeit je Bestätigungslauf (Median): BPreCap 1 625 s, ReLU6 317 s, ReLU 316 s, GELU 318 s. BPreCap lief hier als einfache PyTorch-Funktion ohne eigenen Kernel.

## Integrität

32/32 Bestätigungszeilen ok, 24/24 Tuning-Zeilen ok, run_id eindeutig, keine fehlenden Läufe, keine fremden Zeilen, Epochen und LR wie vorab festgelegt, vollständige Paare. Abweichung gefaltet gegen ungefaltet: höchstens 0,005 in den Logits (500 Testbilder, trainierte Netze, größter Wert bei ReLU6). Die Grenze 1e-3 aus dem Selbsttest galt für ein untrainiertes Netz; 0,005 bei Logits in der Größenordnung 10 ist Rundung und für das Urteil ohne Bedeutung.

## Einordnung

- Die Vorab-Wahrscheinlichkeiten waren: „BPreCap besser“ 0,35, „ReLU6 besser“ 0,30, S3 (BPreCap kostet in fp32 mehr als 0,5 pp) 0,55. Eingetreten ist „ReLU6 besser“, und zwar deutlich.
- Zu v0.4: Dort kam der Vorteil von BPreCap aus tiefen Netzen **ohne** Normierung und Residuen (L = 50), und schon dort war BPreCap in fp32 1,6–3,2 pp schlechter. V2b zeigt: In einem Standardnetz mit BatchNorm und Residuen bleibt der fp32-Nachteil (hier ≈ 4 pp), der Vorteil des kleineren 4-Bit-Preises verschwindet aber, weil ReLU6 als begrenzte Form denselben kleinen Preis hat. Das v0.4-Ergebnis überträgt sich also nicht auf diese Umgebung.
- Q1 und Q1b (Quantisierung in tiefen MLPs ohne Normierung, v0.2, `code/v02/`) sind davon nicht berührt; auch dort war die Aussage auf normierungsfreie Netze beschränkt.
- Positiv und erwartungsgemäß: Begrenzung hilft bei 4 Bit (GELU 3,41 pp Preis, ReLU 0,35, ReLU6 0,19, BPreCap 0,25). Das ist aber eine Eigenschaft begrenzter Formen allgemein, nicht von BPreCap.
  - Nachtrag 22.12.2026 (Nachprüfung, mit Claude, explorativ): Gegen das unbegrenzte ReLU ist für BPreCap kein kleinerer Preis gezeigt (Median 0,25 gegen 0,35 pp, BPreCap kleiner auf 5 von 8 Seeds, exakt p = 0,31). Klar ist er nur gegen GELU (8 von 8, p = 0,0078). ReLU6 hat gegen ReLU den kleineren Preis auf 7 von 8 Seeds (p = 0,016).

### Mögliche Ursachen (explorativ, nicht getestet)

1. **LR am Rand des Gitters:** Der Val-Fehler von BPreCap fällt mit der LR (11,32 → 10,82 → 10,31) und das Minimum liegt bei 0,2, dem Rand. Eine größere LR könnte BPreCap verbessern. Dass sie die 4 pp ganz schließt, halte ich für unwahrscheinlich (bei ReLU6 bringt der Schritt 0,05 → 0,1 knapp 1 pp, danach nichts mehr).
   - Nachtrag 22.12.2026 (Nachprüfung, mit Claude, explorativ): Der Trainingsverlust am Ende blieb bei BPreCap bei allen drei Lernraten bei etwa 0,19 (Tuning 0,191 / 0,194 / 0,193; Bestätigung Median 0,181, Spanne 0,177–0,201), bei den anderen Formen bei etwa 0,02 (ReLU6 0,023, ReLU 0,022, GELU 0,015). BPreCap passt sich also schon den Trainingsdaten deutlich schlechter an, und das ändert sich im Gitter nicht. Auch ReLU und GELU wurden am Rand (0,2) gewählt, nur ReLU6 lag innen.
2. **Konstanten für ein anderes Netz:** λ, α, b sind für normierungsfreie 50-Schicht-Netze berechnet. Mit BatchNorm wird die Selbstnormierung überflüssig, und der negative Ast (bis −2,29) plus die Hülle bei 3 können das Netz unnötig einschränken.
3. **Zusammenspiel mit Residuen:** ResNet ist für ReLU entworfen. Ob eine andere Form von BPreCap hier besser passt, ist nicht geprüft.
   - Nachtrag 22.12.2026 (Vermutung aus der Nachprüfung, nicht getestet): In diesem ResNet-18 läuft nach jedem Block die Summe aus Block und Abkürzung durch die Aktivierung (`v2b_run.py`, Zeile 77). ReLU und ReLU6 lassen positive Werte dort unverändert durch (ReLU6 bis 6), BPreCap formt sie in jedem Block um. Prüfen ließe sich das mit einem ResNet mit Vor-Aktivierung, in dem die Abkürzung frei bleibt.

## Grenzen

- Eine Architektur, ein Datensatz, 30 Epochen, kein Spitzenrezept.
- Nur PTQ je Tensor; kein QAT, PACT, LSQ oder AdaRound.
- BPreCap mit den v0.4-Konstanten, nicht für dieses Netz berechnet.
- LR-Gitter für BPreCap am Rand (siehe oben).
- Eine Plattform (RTX 4070, PyTorch, bf16). CUDA ist nicht bitgleich: Zwei Rauchtests ergaben für BPreCap 0,5274 und 0,5508 Fehler nach Kurzlauf. Bei 8 von 8 Seeds in dieselbe Richtung und Abständen um 4 pp spielt das keine Rolle.
  - Nachtrag 22.12.2026: Der erste Rauchtest stammt aus einem Probelauf vor dem eigentlichen Start (nicht enthalten, seine Hash-Liste ist gleich der endgültigen). Bei ReLU6 lagen die beiden Rauchtests bei 0,5284 und 0,5911, also weiter auseinander als der Abstand von 4 pp. Das bessere Argument ist die enge Spanne der acht fertigen Läufe (3,6–4,6 pp).
- n = 8: p = 0,0078 ist der kleinstmögliche Wert. Die Richtung ist eindeutig, die Größe des Abstands ist mit 3,6–4,6 pp eng.

## Nächster Schritt

- V2b ist ein negatives Ergebnis und wird so berichtet (Hinweis in README und Release v0.4.1): In ResNet-18 mit BatchNorm ist BPreCap in der v0.4-Form klar schlechter als ReLU6 und ReLU, in fp32 und bei 4 Bit; gegen GELU klar in fp32, bei 4 Bit weniger deutlich (auf 2 von 8 Seeds besser).
- Offen bleiben ein größeres LR-Gitter für BPreCap und Konstanten, die für dieses Netz berechnet sind.
