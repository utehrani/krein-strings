<!-- PREREG_W4 · v1.0 · Krein-Projekt
status:      FINAL-REIF — alle [PREP]-Slots gefüllt (Sprint W4-PREP, R74).
             W4 (#1531–2030) bleibt UNBERÜHRT, bis: FINAL Ali → SHA-256 dieser
             Datei im README → W4-Sprint. Nichts hier wird danach geändert.
normbasis:   MPI v2.2 · README R74 · Sprint_Report_W4PREP · DR_Nachlese_SpektralDefizit
gefroren:    w4_prediction_curves.json sha256 37ea571f5335514a81e99900…
             (vollständig im Report W4-PREP §3.6)
prinzip:     Was hier steht, ist vor dem ersten Blick auf W4 fixiert. Was nicht
             hier steht, ist explorativ und wird so gelabelt.
-->

# PREREG_W4 — Präregistrierung des Fensters #1531–2030 (v1.0)

## 0. Leitfrage

> Reproduziert das ζ′-freie Instrument auf frischen Daten die bekannten
> Befunde — und zeigt es die bekannte, prim-getriebene Steifheit der
> Nullstellen so genau, wie die explizite Formel es vorhersagt?

Modalausgang: Bestätigung der Instrumentanker, Übereinstimmung mit der
bekannten Physik (Berry-Sättigung; Odlyzko 1987; Bohigas–Leboeuf–Sánchez
2001) — das Instrument ist kalibriert. Rahmung stets: *bekannte Physik
durch ein neues Instrument*. Beide Ausgänge jeder Frage sind publizierbar.

## 1. Daten und Versiegelung

**Fenster** #1531–#2030 (N = 500), Höhen 2014.7–2546.8 (glatte
Zählfunktion). **Puffer** K = 25: Ordinaten #1506–#2055; #2031–#2055
nur als Nachbarn, danach konsumiert. **Gewichte** |ζ′(ρ_j)| für
#1531–#2030 werden bei Öffnung mit `zprime.py` berechnet.

**Versiegelungsprotokoll:** (1) FINAL Ali zu dieser Datei. (2) Main
trägt ihren SHA-256 ins README. (3) Erster Akt des W4-Sprints:
Cache-Erweiterung #1526–#2055 nach `r10c_make_cache.py` (Herkunftsprobe
gegen den Bestand, HARD_MAX = 2055); Hash dieser Datei im Report. Bis (2)
liest kein Skript einen Index ≥ 1526.

**Konsumierte Fenster:** W1′ = #26–525 (W1 hat keinen linken Puffer),
W3 = #501–1000, W2 = #1001–1500, Puffer bis #1525.

## 2. Referenzimplementierungen (alle reproduzieren ihren Anker)

| Observable | Anker | Skript | Nachlauf |
|---|---|---|---|
| Hadamard-Lokalformel | corr 0.996 (W2) | `w4prep_refs.py` A1 | 0.99601 |
| GHK-Brücke | corr(η̂, η_prim) 0.915 / corr(η, η_prim) 0.917; Rang 1/201 | `w4prep_refs.py` A2 | exakt |
| Blindvorhersage | corr 0.987 (W3); Verhältnis gauge-invariant **1.001** | `w4prep_worlds.py blind` + `w4prep_analyze.py` | 0.9868 / 1.0014 |
| θ-Observable | corr −0.77 (W2) | **`theta_ref_R17.py`** (Main, R74) | −0.7734 |
| Drift, Teleskop, z | 14.62 (32/32) | `round7_window.py`, `r10c_run.py` | 14.6226 |
| GUE-Welten, Varianzabgleich, Entfaltung | A = −1.83 | `r10c_run.py`, `w4prep_worlds.py` | −1.829 |
| Primsummen-Vorhersage | — | `w4prep_bls.py` | s. §3 P6 |

**θ-Definition (aus dem R17-Originalcode fixiert):** ganzes Fenster
(N−1 Lücken), μ_j = Eigenwerte von J⁽¹⁾ aus RKPW bei dps 50,
θ_j = (μ_j − λ_j)/(λ_{j+1} − λ_j), Statistik corr(bc logit θ_j, bc Δlog w_j)
mit **vollständiger** Blockzentrierung beider Reihen. Kalibrierung:
W2 −0.773, W3 −0.749, W1′ −0.834.

**GHK-Fake-Frequenzen (R11-Original):** 200 Sätze, gleiche Amplituden,
log-Frequenzen gleichverteilt in [log 2, log 200]; Statistik ΔR² der
Partialregression η ~ η_gap + η_prim gegen die 200 Fake-ΔR²; Original-
Seed 7, für W4 Seeds 9000+s.

## 3. Äste und Kriterien

### Primär I — Bestätigung (Band = Anker ± ~3σ_Fenster; Basis 2–3 Fenster, siehe §4)

| Ast | Statistik auf W4 | Band |
|---|---|---|
| **P1** Hadamard | corr(η, η̂) · Steigung | corr ∈ [0.977, 1.000] · Steigung ∈ [0.90, 1.12] |
| **P2** GHK-Brücke | corr(η, η_prim) · Steigung · Rang | corr ∈ [0.896, 0.938] · Steigung ∈ [0.65, 0.89] · echte Frequenzen über allen 200 Fakes |
| **P3** Blindvorhersage (gauge-invariant, Teleskop-Profile) | Profil-corr · D^L_pred(cut)/D^L_meas(cut) | corr ≥ 0.970 · Verhältnis ∈ [0.85, 1.15] |
| **P4** θ | corr(bc logit θ, bc Δlog w) | ∈ [−0.92, −0.62] |

Regel: im Band → BESTÄTIGT (Anker bleibt VERIFIED-NUM, Quelle um W4
ergänzt); außerhalb → FALSIFIED-on-W4, prominent, ohne Nachbesserung.
Keine Multiplizitätskorrektur über P1–P4; „Instrument bestätigt" verlangt
alle vier.

### Primär II — Klassentests (zweiseitig; Holm über P5 und P6 für jede „außerhalb"/„trifft"-Aussage)

**P5 · Drift gegen die GUE-Klasse (Replikation R10(c)).** η̂-Gewichte,
Varianzabgleich auf σ(η̂_ζ), z nach round7_window (32 permB-Seeds 700+s),
32 GUE-Welten **Seeds 8000+sd**, Entfaltung primär (i) analytisch beid-
seitig (N(T) / Halbkreis-Zählfunktion), Robustheit (ii) Polynom Grad 9
beidseitig mit Pad 200 unten / 0 oben. Statistik A = (z_ζ − mean z_GUE)/
std(ddof=1), Rang. **Kriterium:** „außerhalb der Klasse" ⇔ |A| ≥ 3 UND
z_ζ außerhalb aller 32 (oben oder unten); sonst „innerhalb". Erwartung:
innerhalb, unterer Rand. Bericht: A unter (i) und (ii); Entscheidung
nach (i).

**P6 · Spektralform und Sättigung des η̂-Felds gegen die Primsummen-
Vorhersage (NEU).** Vorhersage: Bohigas–Leboeuf–Sánchez 2001 (Gl. 2.6/
2.7, 2.26–2.29, 3.1; τ* = 1), η̂ linearisiert als Filter der Abstands-
fluktuationen (h_m = Σ_{d≥m} 1/d), K = BS = 25, an den glatten W4-Höhen;
eingefroren in `w4_prediction_curves.json` (sha256 37ea571f…). Vor-
bedingungen **erfüllt** (W2): Linearisierungsfehler 24 % ≤ 30 %; BLS-
Güte RMS 0.0051 ≤ 0.011, < RMT 0.0189, corr 0.983 ≥ 0.9. Bekannter
Formfehler der Vorhersage ≈ 20–25 % (systematisch, log kleiner Abstände).

*P6a — Form (normierte Autokorrelation ρ(k), k = 1…10, blockintern).*
d_prim = ‖ρ̂ − ρ_prim‖₂, d_gue = ‖ρ̂ − ρ_gue‖₂ (ρ_gue höhenunabhängig).
**„trifft"** ⇔ d_prim < d_gue UND d_prim < min über die 32 W4-GUE-Welten
UND d_prim ≤ 0.84 (= 2 × max(W2 0.418, W3 0.384)). **„verfehlt"** ⇔
d_prim ≥ d_gue. Sonst „unentschieden". (Kalibrierung W2: ζ 0.418 gegen
GUE-Minimum 1.514; ρ_gue-Distanz der ζ-Welt 1.474.)

*P6b — Sättigung (k = 0, Berry).* Var(η̂_W4) auf log-Skala näher an der
Vorhersage 0.939 als an RMT 4.09: **„Sättigung wie vorhergesagt"** ⇔
Var(η̂_W4) < 1.96. Zusätzlich berichtet: Var_GUE(W4-Welten)/Var_ζ(W4)
gegen die parameterfreie Vorhersage 4.36 (W2-Messung: 4.39).

*Nicht Kriterium (B2):* IAAFT-Surrogate erhalten das Spektrum und testen
nicht die Frage; 200 Surrogate (Seeds 10000+s) werden nur als Kalibrier-
band berichtet. Unnormierte Distanzen gegen varianzgematchte Welten sind
trivial und werden nicht verwendet.

### Sekundär (explorativ, entscheidet nichts)

S1 Varianzverhältnis GUE/ζ auf W4 (Anker 4.39). S2 B×K-Scan {10,25,50}²
für P1/P5, Westfall–Young. **S3 Primperioden auf der Abstandsfolge**
(nicht η̂): Periodogramm (Hann, NFFT 32768), Peak im p = 2-Band gegen die
Vorhersage log(t/2π)/log 2 gemittelt über W4 (W2: vorhergesagt 8.076,
gemessen 8.08; erwartete Verschiebung +0.425 Niveaus; Power d′ = 4.6).
S4 R10C-Deskriptiva auf W4. S5 P6a/P6b auch unter Entfaltung (ii).

## 4. Bandbasis, Kontrollen, Gauge

**Bandbasis (ehrlich):** P1 und P3 sind bei kleiner Höhe unbrauchbar
(W1′: Hadamard corr 0.49, Blind corr −0.14) → Bänder aus W2 und W3 plus
Block-Bootstrap in W2 (999 Ziehungen, Seeds 11000+); P2 und P4 aus drei
Fenstern. Zwei bzw. drei Fenster sind eine dünne Basis; die Bänder sind
konservativ gerundet und werden im Bericht so benannt.

**Niveauunsicherheit (B3):** Niveaugrößen (D(cut), Raten, Blind-Verhältnis
in total-mass-Gauge) tragen eine permB-Null-Unsicherheit (SEM 0.045–0.056
bei 32 Seeds; kanonisch 0.012–0.017). Bestehende Niveau-Anker erhalten
diese Fehlerangabe; std-Statistiken (z) sind unberührt.

**Entfaltung:** identisch beidseitig, primär (i), Robustheit (ii). Auf W2
überleben R10(c)-Entscheidung (A −1.829 / −1.796 / −1.826) und Spektral-
Defizit (ρ₁ GUE 0.776 ± 0.025 in allen Varianten; ζ 0.416) beide.

**Gauge (MPI §8):** verglichen werden nur Teleskop-Profile, std-Statistik
z, Spektren (θ, μ) und Gewichtsfeld-Größen. Gauge-Probe (beide Gauges)
für jede Saitengröße ist Wächter.

**Seeds (disjunkt):** GUE 8000+sd · Fakes 9000+s · Surrogate 10000+s ·
Bootstrap 11000+ · permB 700+s (Protokoll, unverändert) · Poweranalyse
7000+ (konsumiert).

## 5. Fallback-Leiter

F1 (MUSS): P1, P2, P5 mit allen Wächtern. F2: P3, P4. F3: P6a, P6b.
F4: S1–S5. Kein Kriterium wird angepasst; nicht erreichte Äste werden
berichtet, nicht nachgeholt.

## 6. Wächter des W4-Sprints

W1 Hash dieser Datei im Report. W2 kein Index > 2055 (assert in jeder
Ladefunktion; Negativprobe im Log). W3 vor der W4-Messung reproduziert
jede Referenzimplementierung ihren Anker auf W2 (Tabelle Anker/Nachlauf/
Differenz). W4 identische Entfaltung nachgewiesen (Kontrollausgabe beid-
seitig). W5 Gauge-Probe je Saitengröße. W6 GUE-Seeds 8000+sd, Fakes
9000+s. W7 P6-Vorhersagekurven werden aus der gefrorenen Datei GELESEN,
nicht neu erzeugt; Hash im Report.

## 7. Danach

Nach dem W4-Sprint sind #1–#2055 konsumiert. Weitere Fragen an frische
Daten brauchen W∞ (Odlyzko). Offen bleibt, als Designfrage für später:
eine Vorhersage zweiter Ordnung für η̂ (Sprint W4-PREP §4).

*PREREG_W4 v1.0 · Main R74 · FINAL: Ali (ausstehend) — danach unveränderlich*
