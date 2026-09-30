# krein_checks_MANIFEST.md — Prüfregister des Paper-Sprints Krein · Stand v1.0 (Zyklus 5, Freigabe R119–R122)
<!-- Krein-Projekt · Sprint Krein-Paper · September 2026 · erzeugt im Sprint-Chat; v0.2-Nachträge (Z2b, Z5, §4) am 28.09.2026; v0.3 (H2-Neurechnung, U1/U2, Runner) am 28.09.2026; v0.4 (C5, C1, Toda, R17, R8A) am 29.09.2026; v0.5 (Prop. 6.1, N1/N2, R1–R3) am 29.09.2026; v1.0 (Randgleichungen, Repository final) am 29.09.2026.
     Fensternamen des PAPERS: I = #26–525, II = #501–1000, III = #1001–1500, IV = #1531–2030 (Note R103 C8);
     interne Kürzel (W2 = #1001–1500, W3 = #501–1000, W1′ = #26–525) nur hier.
     Jede Zahl des Papers, die nicht wörtlich aus anchors.json stammt, steht hier mit
     Skript, Eingaben, Hash und Log. Interne Kürzel nur hier, nie im Paper. -->

## 0. Eingaben (Hashes, Wächter Z3)

| Datei | sha256 | Register (anchors.json) | Status |
|---|---|---|---|
| PREREG_W4.md | b08b49c2d423c4291325eedfeb998cc5f422958551d15b04bb52b89447317e60 | preregistered_pending.prereg_w4 | IDENTISCH |
| w4_prediction_curves.json | 37ea571f5335514a81e99900e2981974b901f1754f927a09bb0a0a1d1441151b | p6_result_W4 („37ea571f…151b") | IDENTISCH |
| zeros_cache_2055.json | 511a7c14626841a4ab0381bf54a8c7f428cc89f91f30459dee3d0e4cc1fc5820 | zeros_cache_2055 | IDENTISCH |
| zprime_cache_2030.json | 75d957e8f0f3d52b69f3d141685c6585953183ef9c08af9db8c662814092001e | zprime_cache_2030 | IDENTISCH |
| zeros_cache_1525.json, zprime_cache_1500.json | (Eingaben von r10c_run.py / w4prep_lib.py; unverändert aus dem Projektwissen) | — | gelesen |

Umgebung: Python 3.12, mpmath 1.3.0, sympy 1.14.0, numpy 2.4.4, scipy 1.17.1, matplotlib 3.10.8,
pdflatex (TeX Live). Ein Kern, 4 GB. Kein Hintergrundprozess überlebt eine Tool-Aufruf-Grenze
des Containers; alle Läufe sind deshalb < 300 s je Aufruf gestückelt.

## 1. Wächter Z1 — Proposition A exakt in ℚ (`krein_prop_A_exact.py`)

N = 6, B = 3, zwei Blöcke; Knoten λ_j = (j+1)/7, Basisgewichte (3/5, 7/4, 2/9, 5/3, 1/2, 4/7)
(generisch) bzw. (2/5, 2/5, 2/5, 7/3, 7/3, 7/3) (blockkonstant); Richtungen rational,
blockzentriert wo verlangt. Standard: Differenz == 0 (fractions.Fraction).

| Teil | Prüfung | Vergleichsseite (unabhängig) | Ergebnis | Log |
|---|---|---|---|---|
| (a) | T_ijk = δ_ijk ℓ_i − (drei Kronecker-Terme w w K²) + 2 w_i w_j w_k K_ij K_jk K_ki, **alle 216 geordneten Tripel**, Familien Δ und Δ′, n = 0..5 (2592 Vergleiche); dazu 1./2. Ableitung | sympy: D_k D_j D_i log det H_n, D_i = w_i ∂/∂w_i (übrige Gewichte vor dem Differenzieren rational substituiert) | max\|diff\| = 0 in allen 12 (Familie, n) | prop_A_exact_a0.log, prop_A_exact_a1.log |
| (b) | Taylor-Koeffizienten 1.–3. Ordnung von L^m_e, L^l_e (e = 1..5) aus Gradient-Teleskop / Kernel-Quadrat-Hesse / zyklischer Kubik | exakter Stieltjes-Prozess in ℚ[t]/(t⁴) → Jacobi-Daten → Kettenbruch (Wall Kap. VI §28) → m_r/m_{r−1} = c_{2r−1}/c_{2r}, l_r/l_{r−1} = c_{2r}/c_{2r+1} — **keine Hankel-Determinante** | 0 (beide Basispunkte, beide Familien) | prop_A_exact_bcd.log |
| (c) | E_π quadratisch (1/B, −1/(B(B−1))) und kubisch (…, 2/(B(B−1)(B−2))) | Mittel über **alle 36** Blockpermutationen | 0 / 0 | prop_A_exact_bcd.log |
| (d) | Drift D_e(t) = L^m_e(η̄+tδ) − E_π L^m_e(η̄+tδ_π), Koeffizienten 1–3 | exakte Reihe über 36 Permutationen (Saitenroute) | 0; permutierter Term 1. Ordnung exakt 0 | prop_A_exact_bcd.log |

Negativproben (Pflicht MPI §5):
`--probe cyclic` (Vorzeichen des zyklischen Terms): (a) FAIL 6/6 (n ≤ 2 beide Familien), (b) FAIL 4/4,
(d) FAIL; (c) bleibt PASS — korrekt, (c) prüft Kombinatorik gegen dieselbe Formel.
`--probe moment3` (drittes Blockmoment 1/(B(B−1)(B−2)) statt 2/…): (c) kubisch FAIL, (d) FAIL.
Logs: prop_A_probe_cyclic_a.log, prop_A_probe_cyclic_bcd.log, prop_A_probe_moment3_bcd.log.

Laufzeiten: a0 238 s, a1 241 s, bcd 2 s, Proben 19 s / 2 s / 2 s. Ein Fehler der **Prüfseite** im
ersten Lauf (sympy.nsimplify rundete große Rationale → Schein-FAIL bei n = 1..3) wurde durch
exakte Rational-Extraktion (`together`, `is_Rational`) behoben und mit mpmath-Differenzenquotient
gegengeprüft; das Skript im Projektwissen enthält nur die korrigierte Fassung.

## 1b. Zertifikate v0.3 — Korollar 3.4 (U1) und Lemma 4.1 (U2), `krein_prop_A_exact.py --part u1,u2`

| Teil | Prüfung (exakt in ℚ bzw. sympy) | Ergebnis | Log |
|---|---|---|---|
| u1 | K W K = K (⟺ 𝒫² = 𝒫) beide Familien, n = 0..5, zwei Basispunkte; Zeilensummen von 𝒫∘𝒫 = ℓ, Spur = n+1; Ω = diag(ℓ) − 𝒫∘𝒫 = diag(1−ℓ) − (I−𝒫)∘(I−𝒫), Ω·1 = 0; xᵀΩx = ½Σ𝒫²(x_j−x_k)²; exaktes LDLᵀ: Ω, diag(ℓ)−Ω, diag(1−ℓ)−Ω PSD | alle Differenzen 0, alle PSD | prop_A_exact_u.log |
| u1 | Schranken am Driftbeispiel (d), e = 1..5: erste Ordnung (mpmath 50 St.) Verhältnisse 19.83/1.09/1.84/5.61/2.35; zweite Ordnung Referee-Form (U_e+V_e)/2 exakt, Verhältnisse 1486/279/308/230/31; verfeinerte Variante (Sprint-Vorschlag) ≤ Referee-Form, ≥ |d₂| | PASS | prop_A_exact_u.log |
| u2 | beliebige positive Gewichte: genau eine Nullstelle von W_N je Lücke (Sturm, Zähler Grad N−1); gleiche Gewichte: N·W_N·p_N + p_N′ ≡ 0; Sturm: eine Wurzel von p_N′ je Lücke, p_N′(λ_j) ≠ 0; dP_N/dt = (−1)^N (2t/γ_max²) p_N′(t²/γ_max²)/∏λ_j | PASS | prop_A_exact_u.log |
| Proben | `--probe u1`: gestörtes Gewicht in K W K → FAIL (2×), Ω − I/1000 im LDLᵀ → FAIL (2×); `--probe u2`: ungleiche Gewichte → Identität FAIL | feuern | prop_A_probe_u.log |
| bound | Kor. 3.4 auf den drei Welten (Präambel von drift_satz1_apply.py unverändert per exec; Koeffizienten aus *_satz1.npz): Schranke ≥ Betrag für alle e = 1..424 | PASS | prop_A_bound.log, krein_bound_ratios.json |

Schranke/Betrag am Schnitt (e = 424): erste Ordnung 8.01 / 8.04 / 11.55 (Median über e 9.30 / 9.11 / 11.19); zweite Ordnung
Referee-Form 2170.9 / 2175.9 / 3194.6 (Median 5244 / 5198 / 4971); verfeinerte Variante 1195.7 / 1191.3 / 1810.5 (Median 3962 / 3961 / 3622).
Regression: `--part bcd` nach dem Token-Umbau 11 PASS, ALL PASS.

## 1c. Zertifikate v0.4 — Korollar 3.4(ii) Operatornorm (C5), Hesse-Inkremente (C1), Toda (C3)

| Teil | Prüfung (exakt in ℚ, N = 6, B = 3) | Ergebnis | Log |
|---|---|---|---|
| c5 | C_B H̄_e C_B = diag_b(κ_b C_b), κ_b = tr(C_b(H_e)_bb C_b)/(B−1), gegen das Mittel über alle 36 Permutationen, e = 1..5; d₂,e (Prop. 3.2) = ½δᵀĤ_eδ; Stichprobenversion (7 Permutationen); Δ₀ kürzt sich: C_B(Ω₀ − Ω̄₀)C_B = 0; Schranke Q_tot/2·‖Ĥ|_U‖ und Schärfe per Eigenvektor (double) | alle exakt 0 bzw. PASS; Verhältnisse 88.1/13.1/27.3/17.9/6.0 | prop_A_exact_c.log |
| c1 | Review-Gegenbeispiel (Knoten 1,2,4, gleiche Gewichte): Ω₁ − Ω₀ Rang 2, 2×2-Minor −50/9261 (= Main); Ω_n − Ω_{n−1} = diag(q) − 2D_u𝒫_{n−1}D_u − qqᵀ beide Familien n = 1..5; Varianzschranke auf 2000 rationalen Vektoren | 0; min. Abstand 0 (Gleichheit bei konstantem x) | prop_A_exact_c.log |
| toda | Σ_j(g_e)_j = 0 für beide Teleskope; τ-Ableitung von 𝓛^m_e und 𝓛^ℓ_e entlang η̇ = λ − (w·λ/Σw)·1 und entlang λ (Saitenroute, ℚ[t]/(t⁴)) = g_e·λ; Knoten rational (die Identität gilt für beliebige Knoten, also auch log n) | PASS | prop_A_exact_c.log |
| Proben | `--probe c5` (κ mit B): 2 FAIL; `--probe c1` (Faktor 2 → 1): FAIL; `--probe toda` (Faktor 2 der verschobenen Familie weg): 3 FAIL | feuern | prop_A_probe_c.log |

Regression nach dem Umbau: `--part bcd,u1,u2` ALL PASS. Blockmaxima-Form und Per-Atom-Variante (bisher Kor. 3.4(ii) bzw.
Sprint-Vorschlag K10) bleiben in Teil u1 geprüft und stehen nur noch im Repository, nicht im Paper (Note R108 U1).

## 1d. Zertifikat v0.5 — Proposition 6.1 (Toda-Geschwindigkeiten in Kettenbruchkoeffizienten), `--part toda_cf`

Exakt in ℚ, N = 6, beide Gewichtssätze (generisch; blockkonstant). Unabhängige Seiten: Leverages aus Gram-Inversen
(kernel_data) | Jacobi-Daten aus dem exakten Stieltjes-Prozess, daraus c_k (c₁ = α₀, c_{2r} = β_r/c_{2r−1},
c_{2r+1} = α_r − c_{2r}, c_{2N} = 0) | Saitenroute in ℚ[t]/(t⁴) entlang η̇ = λ | kanonische Saite aus (1).

| Prüfung | Ergebnis |
|---|---|
| d𝓛^m_e/dτ = g_e·λ = c₁ + c_{2e} − c_{2e+1}, e = 1..5 (Leverages UND Saitenroute) | PASS, beide Sätze |
| d𝓛^ℓ_e/dτ = ∇𝓛^ℓ_e·λ = c₂ − c₁ + c_{2e+1} − c_{2e+2} (c_{2N} = 0 bei e = N−1) | PASS |
| Saitenlesart c_{2r+1} = 1/(m_r l_r), r = 0..N−1, und c_{2r} = 1/(m_r l_{r−1}), r = 1..N−1 (einschl. c_{2N−2}, c_{2N−1}); Massengeschwindigkeit = 1/(m₀l₀) + (1/l_{e−1} − 1/l_e)/m_e | PASS |
| Toda-Gleichungen (Lax-Form J̇ = [(J₊−J₋)/2, J]): α̇_r = β_{r+1} − β_r, β̇_r = β_r(α_r − α_{r−1}) | PASS (Sprint-Zusatz, Report K3) |
| Probe `--probe toda_cf` (c_{2e} ↔ c_{2e+1}) | FAIL (2×, beide Sätze) |
| v1.0 (Review Zyklus 5, R1): Toda-Gleichungen mit ausdrücklichen Rändern und der DEKLARIERTEN Konvention β₀ = s₀: α̇₀ = β₁; α̇_r = β_{r+1} − β_r (1 ≤ r ≤ N−2); α̇_{N−1} = −β_{N−1}; β̇_r = β_r(α_r − α_{r−1}) (1 ≤ r ≤ N−1) | PASS, beide Sätze (links/innen/rechts/β einzeln berichtet) |
| Gegenbeispiel des Reviews ν = ½δ₁ + ½δ₂: α̇₀ = β₁ = 1/4, v0.5-Form β₁ − β₀ = −3/4 | PASS |
| Probe `--probe toda_v05` (v0.5-Form α̇₀ = β₁ − β₀ mit β₀ = s₀) | FAIL genau am linken Rand (2×) |
| Mains `toda_boundary_check.py` (N = 2, 4, 5; sympy) | Randfassung PASS (3/3, 7/7, 9/9), v0.5-Form scheitert bei r = 0 |
| Mains `toda_cfrac_check.py` (Referenz, Knoten (j+1)/7) | Identitäten PASS, Lesart PASS, Probe 5/5 FAIL |

Logs: prop_A_exact_todacf.log, prop_A_probe_todacf.log, toda_cfrac_check_main.log. Regression aller Teile
(bcd, u1, u2, c5, c1, toda): ALL PASS.

## 2. Wächter Z2 — Anker reproduziert

### 2.1 Welten (dps 80, permB-Seeds 700+s, beide Gauges)

| Welt | Skript | Cache | z (Anker) | D_tm(cut) (Anker) | D^L(cut) (Anker) | σ(η) | Log |
|---|---|---|---|---|---|---|---|
| W2-η̂ | r10c_run.py zeta | 1525 | 13.8946 (13.89) 32/32 | +0.8316 (0.8316) | −0.2073 (−0.2073) | 1.023958 | world_W2_etahat.log |
| W2-ζ′ | r10c_run.py zprime | 1525/1500 | 14.6226 (14.62) 32/32 | +0.8745 (0.8745) | −0.2149 (−0.2149) | 1.040496 | world_W2_zprime.log |
| W4-η̂ | **krein_world_w4.py** (wörtlich r10c_run-Bausteine, Cache 2055, I0 = 1530) | 2055 | 21.1454 (21.1454) 32/32 | +1.1919 (1.1919) | −0.2162 (−0.2162) | 1.050220 (1.05022) | world_W4_etahat.log |

### 2.2 drift_satz1_apply.py --sample3 (Main, R107) — volles Stichprobenpolynom (Kor. 3.3)

Ausgeführt über `krein_sample3_run.py` (§2.8): Mains Präambel und Ausgabe-Schwanz unverändert per exec, Schleife memoisiert.

| Welt (Paper / intern) | 1.O corr | 2.O corr exakt | 3.O corr exakt | 3.O corr volles Stichprobenpolynom | D(cut) gemessen | D(cut) 2.O exakt / 3.O exakt | D(cut) volles Stichprobenpolynom | kub. Koeff. exakt / Stichprobe | Offset −g·δ̄_S | Log |
|---|---|---|---|---|---|---|---|---|---|---|
| III lokal / W2-η̂ | 0.8516 | 0.9753 | 0.9811 | **0.9852** | −0.2073 | −0.2501 / −0.2622 | **−0.2486** | −0.012131 / −0.021414 | +0.0213 | apply_s3_W2_etahat.log |
| III ζ′ / W2-ζ′ | 0.8541 | 0.9775 | 0.9829 | **0.9865** | −0.2149 | −0.2586 / −0.2721 | **−0.2577** | −0.013469 / −0.023911 | +0.0233 | apply_s3_W2_zprime.log |
| IV lokal / W4-η̂ | 0.8566 | 0.9772 | 0.9861 | **0.9889** | −0.2162 | −0.1869 / −0.2203 | **−0.2393** | −0.033338 / −0.027937 | −0.0127 | apply_s3_W4_etahat.log |

Exakte Ordnungen unverändert gegenüber v0.1/v0.2. ABGELÖST (gemischt: Stichprobe in 1./2., exaktes 𝓔₃ in 3. Ordnung —
Review H2): 3.O+Seeds corr 0.9848 / 0.9863 / 0.9887 und D(cut) −0.2393 / −0.2473 / −0.2447; der Runner reproduziert sie in
seiner Ausgabezeile „GEMISCHT" bitgleich (Konsistenzbeleg). Vorzeichen: Paper nennt den Offset nach Korollar-Definition
−g·δ̄_S (Skriptgröße E1 = g·δ̄_S).

### 2.3 Schließungskurve — Mains korrigiertes drift_closure_check.py (W2-η̂ = Paper Fenster III, lokales Feld)

`drift_hesse_probe3.py` → `drift_closure_check.py`; Log closure_s3_W2.log. Offset +0.0213, D2 (Stichprobe) −0.1361,
kubischer Koeffizient exakt −0.012131 / Stichprobe −0.021414.

| t | volles Stichprobenpolynom | gemessen | Rest | (abgelöst: gemischt) |
|---|---|---|---|---|
| 0.3 | −0.040167 | −0.03970 | +0.000472 | (−0.039917 / +0.00022) |
| 0.6 | −0.108298 | −0.10155 | +0.006743 | (−0.106293 / +0.00474) |
| 1.0 | −0.248633 | −0.20730 | +0.041329 | (−0.239350 / +0.03205) |

Alle sechs Zahlen = Mains Nachrechnung (Note R107). probe3 (a): 4.83e-14.

### 2.4 Fallstudien-Referenzen (`krein_refs.py`, Definitionen wörtlich aus w4prep_lib / theta_ref_R17)

| Größe | W2 (Anker) | W4 (Anker) |
|---|---|---|
| corr(η, η̂) Hadamard | 0.99601 (0.996) | 0.99805 (0.99805) |
| Steigung η ~ η̂ | 1.0121 (Anker: 1.014 — **Abweichung 0.002**, s. Report B9) | 1.0204 (1.0204) |
| corr(η, η_prim) GHK | 0.91699 (0.917) | 0.92583 (0.92583) |
| θ: corr(bc logit θ, bc Δlog w) | −0.7734 (−0.77; vollständige Zentrierung −0.7734) | −0.7667 (−0.7667) |
| Var(η̂) | 1.0485 (1.0485) | 1.1030 (1.103) |
| P6a d_prim_rho / d_gue_rho | — | 0.3653 / 1.4547 (0.3653 / 1.4547) |

Kurven aus w4_prediction_curves.json GELESEN (Hash oben), nicht neu erzeugt. Log: refs.log.

### 2.5 GUE-Kontrollwelten, Abstandsstatistik (`krein_gue_spacing.py`, NEU mit Skript — PFLICHT 6)

32 Welten Dumitriu–Edelman β = 2, M = 3000, Seeds 3000+sd, Entfaltung „semi", 549 Abstände je
Welt (Bausteine wörtlich aus w4prep_worlds.py / w4prep_bls.py):
Var(s) = 0.1831 ± 0.0123 (RMT 0.1775), C(1) = −0.0581 ± 0.0077 (RMT −0.0530). Der Weg über
die γ-Abbildung und nbar ist identisch bis 1.6e-14. Entspricht Mains R74-Zahlen (0.183 / −0.058),
die bisher ohne Skript im Projektwissen standen. Log: gue_spacing.log, Daten: krein_gue_spacing.json.

### 2.6 Anker des W4-Sprints, jetzt mit Skript im Projektwissen (Note R103 C10 — kein Nachbau)

| Anker (Paper) | Wert | Skript (Projektwissen seit R103) | Eingaben |
|---|---|---|---|
| Blindvorhersage IV: Verhältnis 0.971, Profil-corr 0.9991 | `blind_ratio_W4` / `blind_corr` | `w4_worlds.py W4 blind` → `w4_analyze.py P3` | w4_lib.py, zeros_cache_2055, zprime_cache_2030, permB 700+s |
| z der ζ′-Welt IV 20.8104 | `drift_z_zprime_W4` | `w4_worlds.py W4 zprime` (+ zstat wörtlich) | dto. |
| Klassentest IV: A = −0.17 (semi), −0.22 (poly), Rang 15–17/32 | `r10c_gue_class_W4` | `w4_worlds.py W4 gue …` → `w4_analyze.py P5` | GUE Seeds 8000+sd |
| P6a/P6b, IAAFT-Band 24 % | `p6_result_W4` | `w4_analyze.py P6` (Kurven gelesen, Hash) | w4_prediction_curves.json |
| Caches 2055 / 2030 | `zeros_cache_2055`, `zprime_cache_2030` | `w4_make_cache.py`, `w4_zprime.py` | zetazero dps 50; ζ′ dps 45 |

### 2.7 Direktkanal-Rangtest in `krein_refs.py` (Note R105 C11) — wörtlich aus `w4_refs.py`

Fakes: gleiche 60 Amplituden 1/(k p^{k/2}), log-Frequenzen U[log 2, log 200], Seeds 9000+s (Schema
„s9000" der PREREG); Statistik ΔR² = R²(η ~ η̂ + ν_prim) − R²(η ~ η̂); Rang = (#Fakes mit ΔR² ≥ echt)+1 / 201.

| Fenster (Paper) | ΔR² (Register) | Fakes ≥ echt | Rang (Register) | max Fake-ΔR² |
|---|---|---|---|---|
| I (#26–525) | 6.020e-01 (0.602) | 0/200 | 1/201 (— nicht registriert; **Anker-Vorschlag 8**) | 2.05e-02 |
| II (#501–1000) | 2.088e-03 (2.1e-3) | 0/200 | 1/201 (1/201) | 3.60e-04 |
| III (#1001–1500) | 1.953e-04 (1.95e-4) | 0/200 | 1/201 (1/201) | 8.90e-05 |
| IV (#1531–2030) | 1.317e-06 (1.3e-6) | 119/200 | **120/201 (120/201)** | 5.27e-05 |

Dazu auf allen vier Fenstern corr(η, η̂) 0.49256 / 0.98725 / 0.99601 / 0.99805 (Höhentrend, im Paper
„from 0.49 on window I to 0.998 on window IV"). Beobachtung (PFLICHT 5): die Marge auf III ist mit
Schema s9000 Faktor 2.19 über dem größten Fake; das Register nennt „Faktor 1.7" (Wächterlauf des
W4-Sprints, Schema nicht vermerkt) — das Paper zitiert das Register. Log: refs_v2.log.

### 2.8 Ausführungshilfe `krein_sample3_run.py` (neu, v0.3)

Mains `drift_satz1_apply.py --sample3` läuft am Stück ~15 min je Welt und speichert erst am Ende; der Container erlaubt 300 s
je Aufruf, ohne überlebende Prozesse. Der Runner führt die unveränderte Präambel und den unveränderten Schwanz des Skripts per
exec aus; die Schleife ist memoisiert (Main berechnet jede Gram-Form forms(K_n) zweimal), K_n/K1_n entstehen durch dieselben
Rang-1-Updates in derselben Reihenfolge. Nachweis: Stichprobe gegen Mains direkten Schleifenkörper bei e = 1 (Welt III) und
e = 424 (Welt IV): max |direkt − gespeichert| = 0.000e+00 (sample3_spot.log); dazu reproduziert die Ausgabe Mains
Schließungszahlen und alle exakten Ordnungen bitgleich. Laufzeit ~0.93 s je Grad, 2 Aufrufe à ~270 s je Welt.
Zustandsdateien worlds/*_s3state.npz (Zwischenstand, nicht Teil des Repos). Auf einem normalen Rechner genügt Mains Skript.

### 2.9 Kor. 3.4(ii) auf den drei Welten (`krein_prop_A_exact.py --part bound`, v0.4)

Für jedes e = 1..424: H_e aus den Kernen (Präambel von drift_satz1_apply.py unverändert), Blockzentrierung, κ-Formel,
‖Ĥ_e|_U‖ per eigvalsh; d₂ = ½δᵀĤδ gegen D2 (exaktes Permutationsmittel aus forms). Metrik der Spalte ‚rel. Abw.‘ (Paper §3.4, R2): relativer ℓ∞-Fehler max_e |½δᵀĤ_eδ − D2_e| / max_e |D2_e| über e = 1..424.

| Welt (Paper / intern) | rel. Abw. d₂ | Q_tot | Verhältnis min / Median / max | am Schnitt | e = 1, 10, 50, 100, 200, 300, 424 (= Mains c5_bound_check.py) |
|---|---|---|---|---|---|
| III lokal / W2-η̂ | 6.2e-13 | 524.24 | 18.6 / 84.0 / 29818 | 45.2 | 54.2 170.0 45.8 24.4 326.1 74.7 45.2 |
| III ζ′ / W2-ζ′ | 5.9e-13 | 541.32 | 18.6 / 84.5 / 233901 | 44.5 | 68.9 195.0 44.7 24.9 259.0 76.1 44.5 |
| IV lokal / W4-η̂ | 5.3e-13 | 551.48 | 19.5 / 83.1 / 6168 | 83.8 | 173.1 221.2 95.2 60.5 37.3 133.0 83.8 |

Die Maxima liegen an Nulldurchgängen von d₂ (Paper: „larger ratios occur only near sign changes"). Schranke ≤ Blockmaxima-Form
für alle e. Logs: prop_A_bound_c5.log, c5_bound_check_main.log (Mains Referenz, identisch an allen 21 Stützstellen).

### 2.10 Trunkationsvergleich (R4) — Mains `xi_prime_bias_R17.py` (Repository `casestudy/`)

Fenster III, Lücken j = 199..218 (Nullstellen #1200/#1201 … #1219/#1220), t^Ξ_j per Bisektion von Ξ′/Ξ = −Im ξ′/ξ(½+it),
t_j = γ_max√μ_j (Nullstellen von W_N, gleiche Gewichte, mpmath dps 40): (t^Ξ_j − t_j)/(γ_{j+1} − γ_j) Mittel −0.0635,
Standardabweichung (ddof 0) 0.0160, min −0.0900, max −0.0330; Laufzeit 23 s. Anker `xi_prime_window_bias` 6.4 ± 1.6 % hat
damit ein Skript. Log: xi_prime_bias_R17.log.

### 2.11 Hadamard-Steigung (B4) — Mains `hadamard_slope_R8A.py` (Repository `casestudy/`)

Cache 1500 (damals, 475 gültige Atome): corr 0.9959, Steigung 1.0144 (durch Ursprung = mit Achsenabschnitt); Cache 2055 (500
Atome): corr 0.9960, Steigung 1.0121. Paper: „1.012 on window III and 1.020 on window IV" (IV: 1.0204, krein_refs.py).
Log: hadamard_slope_R8A.log.

## 3. Wächter Z4 — Gate

`verify_krein.py paper krein_v1_0.tex --require 0.9753 0.9775 0.9772 0.99805 0.92583 0.3653 1.103
14.62 21.1454 -1.83 -0.17 0.9991 -0.7667 1.001 4.39 4.36` → **PASS** (v1.0: gate_paper_v10.log; v0.5: gate_paper_v5.log; v0.4: gate_paper_v4.log; v0.3: gate_paper_v3.log; v0.2: gate_paper_v2.log; v0.1: gate_paper.log).
`verify_krein.py notation` (Register mit 𝓔₂/𝓔₃, Π_B, D_e, Q_b/M_b nach R103 N8) → PASS.
`verify_krein.py selftest` → 13/13 feuerfähig (v0.5). `verify_krein.py prepush krein_v1_0.tex` → **PASS** (v1.0; DOI 10.5281/zenodo.23038257 statt Platzhalter; v0.5 feuerte wie vorgesehen). Manuelle Wortliste (de Branges weights, signature,
resonance system, Hilbert–Pólya außer Abgrenzungssatz, interne Kürzel, Altwerte): keine Treffer;
„Hilbert–Pólya" genau einmal (Non-Circularity). „4.5" erscheint nur als Abschnittsnummer §4.5.

## 4. Figuren (`krein_figures.py`) — Template v2.4, vier Bedingungen

Ein Skript, je Figur ein Aufruf-Block; Daten als JSON neben dem PDF; im Paper mit \caption/\label
und Textverweis (Fig. 1–3); Resultatfiguren. Schalter `\figuresfalse` erhalten.

| Figur | Quelle | Daten-JSON | sha256 (JSON) |
|---|---|---|---|
| Fig. 1 fig1_closure.pdf (§3.3) | closure_s3_W2.log (volles Stichprobenpolynom) + drift_hesse_probe3_W2.npz | figures/fig1_closure.json | 4f2674a9f6aa6b786c1122295ea728c485ef90cfdcf6a21ca703b390d7a4bf0a |
| (Repository) fig2_worlds.pdf — v0.4 nicht mehr im Paper (Note R108 K8) | worlds/*_satz1.npz (mit D3s, --sample3) | figures/fig2_worlds.json | 0cafa7b5e45ae4a30e88902a62885887b9ed26eb5411f1f29acd9480d32e73b1 |
| Fig. 2 (Paper v0.4) fig3_rho.pdf (§4.3) | krein_refs.json + w4_prediction_curves.json | figures/fig3_rho.json | 5230c589674b39a28edf4864b48587d78b373a5779b296609185ed4364f6d153 |

## 5. Anker-VORSCHLÄGE (kein Patch; Main entscheidet)

1. `kern_empirie_W1_W3.drift_from_satz1_W2`: Ergänzung `profile_corr_order3_seeds: 0.9848`,
   `profile_corr_order1: 0.8516` (vorhanden), Quelle drift_satz1_apply.py (dieser Sprint).
2. `drift_from_satz1_zprime_W2`: Ergänzung `corr_o1: 0.8541`, `corr_o3_exact: 0.9829`,
   `D_cut_o2_exact: -0.2586`, `D_cut_o3_exact: -0.2721`.
3. `drift_from_satz1_etahat_W4`: Ergänzung `corr_o1: 0.8566`, `corr_o3_exact: 0.9861`,
   `D_cut_o2_exact: -0.1869`, `D_cut_o3_exact: -0.2203`.
4. NEU `gue_control_spacing_stats_W2`: {var_s: 0.1831 ± 0.0123, cov1: −0.0581 ± 0.0077,
   rmt: 0.1775 / −0.0530, unfolding: semi, n_worlds: 32, n_spacings: 549},
   Label VERIFIED-NUM, Quelle krein_gue_spacing.py (ersetzt die skriptlose R74-Notiz).
5. NEU `prop_A_exact_certification`: {value: 0, N: 6, B: 3, triples: 2592, negative_probes:
   "cyclic, moment3"}, Label PROVED, Quelle krein_prop_A_exact.py + Logs.
6. `hadamard_local_corr`: Steigung W2 im Register 1.014, Nachlauf polyfit(η̂→η) 1.0121;
   Bildungsweg der 1.014 (R8) prüfen (PFLICHT 5), Wert im Paper als „1.01–1.02" genannt.
7. `theta_logit_corr`: W2-Nachlauf −0.7734 (vollständige Zentrierung, wie PREREG fixiert);
   Paper nennt −0.77 (Register).
   *(1–5 und 7 laut Note R101 N3 übernommen; 6 offen, B4.)*
8. NEU (v0.2) `direct_channel_rank_W1prime`: Rang 1/201 auf #26–525 (Schema s9000, ΔR² 0.602,
   0/200 Fakes ≥ echt), Quelle krein_refs.py; erlaubt in v0.3 die Formulierung „on windows I–III
   the actual frequencies rank first". Dazu `direct_channel_rank_W3/W2`: Ergänzung `source:
   krein_refs.py` (jetzt eigenes Skript des Papers), `fake_dR2_max` 3.60e-4 / 8.90e-5.
9. NEU (v0.2) `hadamard_local_corr_windows`: corr(η, η̂) 0.49256 (I) / 0.98725 (II) als
   Höhentrend-Anker (Paper §5.1), Quelle krein_refs.py.

10. (v0.3, H2) `drift_from_satz1_*`: `corr_o3_sample3` 0.9852 / 0.9865 / 0.9889, `D_cut_o3_sample3` −0.2486 / −0.2577 / −0.2393,
    `cubic_coeff_cut` {exakt, Stichprobe} −0.012131/−0.021414 (liegt), −0.013469/−0.023911, −0.033338/−0.027937;
    `offset_o1` nach Korollar-Definition +0.0213 / +0.0233 / −0.0127; Quelle drift_satz1_apply.py --sample3 (via Runner).
11. (v0.3, U1) NEU `leverage_bound_ratios`: erste Ordnung 8.01/8.04/11.55, zweite Ordnung (Referee-Form) 2170.9/2175.9/3194.6
    am Schnitt; Label VERIFIED-NUM; Quelle krein_prop_A_exact.py --part bound.
12. (v0.3, U1/U2) NEU `cor34_lemma41_exact`: {value: 0, N: 6, probes: "u1, u2"}, PROVED; Quelle krein_prop_A_exact.py --part u1,u2.
13. (v0.3) Die Werte „MIXED_superseded" bleiben als Beleg; `closure_t03/06/10` = Mains Werte (bestätigt, §2.3).

14. (v0.4, U1) NEU `c5_bound_ratios`: min/Median am Schnitt je Welt (18.6/84.0/45.2; 18.6/84.5/44.5; 19.5/83.1/83.8),
    rel. Abw. d₂ ≤ 6.2e-13; VERIFIED-NUM; Quelle krein_prop_A_exact.py --part bound (Referenz c5_bound_check.py).
15. (v0.4, B4) `hadamard_local_corr`: Steigung III → 1.0121 (500 Atome), Bildungsweg 1.014 = 475 Atome (hadamard_slope_R8A.py).
16. (v0.4, R4) `xi_prime_window_bias`: Quelle xi_prime_bias_R17.py (Mittel −0.0635, Std 0.0160, 20 Lücken #1200–#1220).
17. (v0.4) NEU `cor34_c5_c1_toda_exact`: {value: 0, N: 6, probes: "c5, c1, toda"}, PROVED; Quelle krein_prop_A_exact.py --part c5,c1,toda.

18. (v0.5, U1; übernommen R113) NEU `prop61_toda_cf_exact`: {value: 0, N: 6, weight_sets: 2, probe: toda_cf}, PROVED; Quelle
    krein_prop_A_exact.py --part toda_cf (Referenz toda_cfrac_check.py).
19. (v0.5, N1/N2; übernommen R113, R_c und q_n registriert) Paper-Notation: t̄_j (glatte Höhen §4.3) statt t_j; R_c (bidiagonaler Faktor im Beweis von
    Prop. 6.1) und q_n (Leverage-Zuwächse) — zur Registrierung (Report K2).

## 5b. Repository `krein-strings/krein/` — Stand v1.0 (final, kein Push vor PUBLISHABLE in Zyklus 6)

Inventar: README.md: 1 Dateien; casestudy: 8 Dateien; certify: 20 Dateien; checks: 5 Dateien; data: 3 Dateien; drift: 5 Dateien; lib: 1 Dateien; paper: 9 Dateien; prereg: 1 Dateien; run_all.sh: 1 Dateien; worlds: 20 Dateien. Alle Dateien sind in `krein/SHA256SUMS` versiegelt
(`sha256sum -c SHA256SUMS`); Präregistrierung als `prereg/prereg_window_IV.md` bytegleich (sha256 b08b49c2…317e60).
Aus dem Wurzelverzeichnis (Tag v1.0.0) werden `lib/chain_lab.py`, `lib/string_lab.py` und `data/*_1500.json` benutzt;
`round3_build.py` und `zeros_cache_1525.json` fehlen dort und liegen daher in `krein/lib/` bzw. `krein/data/`.
`run_all.sh`: erster, abbrechender Befehl ist `verify_krein.py prepush`, dann `sha256sum -c`, Welten, Drift
(`--sample3`), Fallstudie, Zertifikate mit allen neun Negativproben (Abbruch, wenn eine nicht feuert), Referenzprüfungen,
Figuren, Gates; `--full` ergänzt die Klassentest-Kontrollwelten. Das Skript ist im Sprint-Container nicht am Stück
gelaufen (300-s-Grenze); jeder Schritt wurde in den Zyklen 1–5 einzeln ausgeführt (Logs in `certify/logs/` und im Sprint).
README des Ordners: im Baum `krein/README.md` (GitHub zeigt nur diesen Namen im Ordner an), als Liefer- und
Projektdatei `REPO_README_krein-strings_krein.md` — bytegleich, sha256 a22ea9ca9f1803e28d5ba83fbc01e74858d346e915514621fe0e6bb7d526f474 —
nach der Konvention von `REPO_README_krein-strings.md` (Wurzel-README, Satz I). Nicht zu verwechseln mit der
Projektdatei README.md (SSOT-Rundenprotokoll).

## 5c. Freigabe (R119–R122) — Stand des versiegelten Baums

- **F1/F1b/F3 (README):** `casestudy/`-Zeile ohne Rundennummern („reconstructions of the second-spectrum truncation
  comparison (§ 4.4) and of the local-field regression slope (§ 4.1)"); Release-Zeile v1.0.0/v2.0.0; Lizenzzeile
  (Skripte MIT, `../LICENSE`; Paper, Daten, Weltdateien, Kurven, Präregistrierung CC BY 4.0). C11 feuerte auf die alte
  README (R17, R8A) und besteht auf der neuen.
- **F2:** `checks/verify_krein.py` = Fassung R119 (C11, Selbsttest 14/14). Erster Befehl von `run_all.sh`:
  `python3 checks/verify_krein.py prepush paper/krein_v1_0.tex README.md` (aus `krein/`).
- **F1c:** Zenodo-Beschreibung „(repository release v2.0.0, which adds this folder)"; prepush PASS auf dem Text.
- **F4a:** alle Laufausgaben nach `krein/run_output/` (wird bei jedem Lauf neu angelegt) → `.gitignore`: `krein/run_output/`.
- **Sprint-Befunde beim Test:** (i) `run_all.sh` kopierte `certify/reference/` nicht ins Arbeitsverzeichnis (Abbruch
  bei den Referenzprüfungen) — behoben; (ii) Laufzeit „≈ 25 min" war falsch — `--sample3` braucht ~15 min je Welt; jetzt
  „about 1 h on one core"; (iii) `worlds/gue_fair.py` ohne Paper-Stelle und ohne Importeur — entfernt.
- **Rauchtest im nachgebauten Wurzel-Repo** (lib/ und data/ wie Release v1.0.0): Kopf bis zur 300-s-Grenze — prepush
  PASS, `sha256sum -c` still, Welten 13.8946 / 14.6226 / 21.1454 exakt, Drift gestartet; Schwanz im selben
  Arbeitsverzeichnis wörtlich (schwere Drift-Ausgaben aus den Sprintläufen vorgelegt) — Fallstudie, Zertifikate
  ALL PASS, Schranken, alle 9 Proben feuern, Referenzen, Figuren, Gates PASS/PASS/14/14. Nicht im Container
  testbar: `--sample3` am Stück (~45 min), Teil a (~8 min; einzeln geprüft), der `--full`-Block (Aufrufe aus den
  Skriptköpfen übernommen, ungetestet).
- **Abhängigkeiten (Ali, nach dem lokalen Installationsversuch auf CentOS 7.9):** README-Abschnitt „Requirements and use"
  nach dem Muster der Satz-I-Wurzel-README (Python ≥ 3.10, Syntaxprüfung aller Skripte; Pakete je Teil; getestete
  Versionen; `--only-binary=:all:` für glibc < 2.28). Keine eigene requirements.txt (eine Stelle, wie bei Satz I).
- **F5:** Lieferung als `krein_tree_v2_0_0.tgz` (enthält `SHA256SUMS`) plus `krein_repo_inventory.md` (73 Zeilen:
  Pfad, Rolle, Paper-Stelle, sha256).

## 5d. Alis lokaler Lauf `./run_all.sh --full` (CentOS 7.9, Python 3.13) und Korrektur des `--full`-Blocks

**Hauptteil: vollständig, jede Paper-Zahl reproduziert.**
- Welten 13.8946 / 14.6226 / 21.1454.
- Drift 0.9852 / 0.9865 / 0.9889, kubische Koeffizienten und Offsets exakt; Schließung exakt.
- Fallstudie (0.99805, 0.92583, −0.7667, 0.3653, 1.103, Ränge); GUE-Abstände 0.1831 / −0.0581.
- R17 −0.0635 / 0.0160; R8A 1.0121.
- Alle Zertifikate PASS, Schranken, alle 9 Proben, Referenzen, Figuren, Gates PASS / PASS / 14/14.
- Letzte Stellen je Build: relativer ℓ∞-Fehler von d₂ 7.3e-13 / 6.0e-13 / 4.5e-13 (Container 6.2 / 5.9 / 5.3e-13;
  Paper „about 6·10⁻¹³"); FD-Kontrolle 5.17e-14 (Container 4.83e-14).
- Laufzeit etwa 1.5 h.

**`--full`: Fehler im Block (Sprint).**
- (i) `worlds/w4prep_power.py` fehlte im Baum. Abbruch in `w4_analyze.py S`; die Primperiode 8.503/8.502 und
  8.08/8.076 (§4.3) hatte kein Skript im Baum.
- (ii) Die R10C-Welten lagen nicht in `worlds_r10c/`, daher nur die semi-Variante (A = −1.7958) statt A = −1.83.
- (iii) Die Blindwelten entstanden nach `w4prep_analyze.py`, daher „A3: FEHLT". Die Rohwerte ergeben
  D^L-Verhältnis 1.0015.
- (iv) poly9a wurde nie gebaut; die Varianten −0.22 und die Entfaltungsprüfung aus §9 fehlten.
- (v) Die neu erzeugten Kurven hatten sha256 62b414ef… statt 37ea571f…, bei gleichen gedruckten Werten. Im
  Container sind sie bytegleich: Abhängigkeit vom numpy/BLAS-Build.

**Behoben.**
- `w4prep_power.py` im Baum.
- Die R10C-Welten werden nach `worlds_r10c/` kopiert.
- Blindwelt vor der Analyse.
- poly9a für beide Fenster.
- Numerischer Kurvenvergleich (bytegleich ja/nein, maximale Differenz).
- Neuer Modus `--full-only`.
- Laufzeiten in der README.

**Rauchtest des neuen Blocks** mit einem Seed je Kontrollweltensatz: alle Aufrufe und Pfade laufen in Reihenfolge.
Der Bootstrap in `w4prep_analyze.py` braucht mehr als eine Welt (Artefakt des Rauchtests; mit 32 Welten in
Alis Lauf fehlerfrei). Teil S liefert 8.503 / +0.423 gegen 8.502 / +0.425. Der Kurvenvergleich ist bytegleich,
Differenz 0 über 180 Zahlen. Offen bleibt nur die Statistik über 32 Welten, zu prüfen mit
`./run_all.sh --full-only` (etwa 5 h).

## 6. Deliverables und Herkunft

krein_v1_0.tex / .pdf (24 S.; series_template_krein v2.4; DOI 10.5281/zenodo.23038257) · Repository krein/ (SHA256SUMS) · xi_prime_bias_R17.py, hadamard_slope_R8A.py (Main, casestudy/) · krein_sample3_run.py (Ausführungshilfe) · krein_prop_A_exact.py · krein_world_w4.py ·
krein_refs.py (+ .json) · krein_gue_spacing.py (+ .json) · krein_figures.py + figures/ ·
worlds/*.npz (6 Dateien, 1 MB) · drift_hesse_probe3_W2.npz · logs/ (alle Läufe) ·
dieses MANIFEST · krein_repo_layout.md · Sprint_Report_KreinPaper.md.

*Sprint Krein-Paper · Krein-Projekt · 27./28.09.2026 · Pauca sed matura*
