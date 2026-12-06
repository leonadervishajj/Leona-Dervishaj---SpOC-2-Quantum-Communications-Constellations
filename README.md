# ESA SpOC 2 – Quantum Communications Constellations

Historia e plotë teknike e optimizimit, nga NSGA-II deri te V15.

Rezultati final V15 është **HV 0.646746566405**, pra rezultat lokal **−6467.47**, i verifikuar në mënyrë të pavarur më 5 dhjetor 2026: 100 konfigurime, të gjitha të ndryshme dhe të realizueshme. Ky rezultat është 0.82 pikë mbi rezultatin e vendit të parë të raportuar në renditje (−6466.65).

- **Rruga:** nga NSGA-II me HV 0.5246 në tetor, përmes DE, MOEA/D, MAP-Elites, ALNS dhe PLS V1–V10 deri te V12–V15 (analiza e evaluatorit dhe optimizimet strukturore).
- **Faza finale:** nga HV 0.641156661942 (PLS V10, commit `8879b88`) në 0.646746566405, pra +0.005590 (+55.9 pikë).
- **Skedari final:** `results/v15_final/v13_submission_hv_0.646746566405.json`, SHA-256 `af1ebb4e43c9d145060bfea8d83a9576411bd28dedc3cb06aa6326fc8bad5d40`. Skedari V14 (−6465.59) ruhet si rezervë në `results/v13_final/`.
- **Renditja:** vendi i parë në renditje ka −6466.65 dhe rezultati ynë lokal e kalon me 0.82 pikë. Pozicioni zyrtar në leaderboard varet nga pranimi i dorëzimit në platformën e ESA-s dhe nuk është ende i dokumentuar me evidencë.
- **Figurat:** `docs/figures/` (HV kundrejt vlerësimeve, fronti Pareto, operatorët, grafi satelitor).
- **Kaggle:** `kaggle/spoc2_raporti_final.ipynb` verifikon V15 pa e ndryshuar.
- **README-ja e mëparshme** (faza NSGA-II) ruhet si `README_old.md`.

## Problemi

Sfida ESA SpOC 2 "Quantum Communications Constellations" kërkon një front Pareto prej 100 zgjidhjesh për një rrjet satelitor kuantik me dy konstelacione Walker dhe 4 roverë në sipërfaqe.

**Vektori i vendimit (20 vlera):**

| Indeksi | Përmbajtja |
| --- | --- |
| 0–4 | Walker 1: a, e, i, ω, η1 |
| 5–9 | Walker 2: a, e, i, ω, η2 |
| 10–12 | Struktura e Walker 1: S1, P1, F1 |
| 13–15 | Struktura e Walker 2: S2, P2, F2 |
| 16–19 | Indekset e 4 roverëve (nga 100 të mundshëm) |

**Objektivat (të dy minimizohen):**

- J1: kostoja mesatare e komunikimit (rruga më e shkurtër në grafin satelit–satelit–rover, mesatarisht për roverët).
- J2: kostoja e infrastrukturës (numri i satelitëve dhe cilësia η e tyre).

**Kufizimet:** roverët duhet të jenë të paktën 3000 km larg njëri-tjetrit dhe satelitët duhet të respektojnë distancën minimale; një zgjidhje është e realizueshme kur f[2] ≤ 0 dhe f[3] ≤ 0.

**Vlerësimi:** HV i 100 pikëve në hapësirën (J1, J2) me pikë reference [1.2, 1.4]. Rezultati zyrtar është −HV × 10000, prandaj më negativ do të thotë më mirë.

## Historia e projektit (tetor–dhjetor 2026)

Projekti kaloi nëpër 13 faza algoritmesh në rreth 10 javë, nga NSGA-II me HV 0.5246 deri në V15 me HV 0.6467. Çdo rezultat është ruajtur në GitHub me commit që mban HV-në e verifikuar me `udp.fitness` origjinal.

| Periudha | Algoritmi | Ideja kryesore | HV (i pari → më i miri) | Dega |
| --- | --- | --- | --- | --- |
| 29 sht – 18 tet | Konfigurimi bazë | Mjedisi Python, modeli i ESA-s, roverët, vlerësimi i shembullit (J1 8.3579, J2 0.0140), vizualizim 3D | – | `main` |
| 18–25 tet | NSGA-II | Renditje jo-dominuese, crowding distance, turne binar, kryqëzim e mutacion; 6 teste njësi, disa seed-e, eksport JSON | 0.5246 (15 zgjidhje, eksperiment paraprak) | `feature/optimization`, `feature/nsga2` |
| 6 nën | NSGA-II V2 | Mutacion adaptiv; dorëzimi i parë me 100 zgjidhje | – | `feature/nsga2-v2` |
| 10–15 nën | Pareto local search, hibrid, V3–V4 adaptiv | Kërkim lokal mbi frontin; fitness i shpejtë i validuar në 100 konfigurime | 0.611462 → 0.613119 | `feature/nsga2-v2` |
| 15 nën | Optimizim i drejtpërdrejtë HV V5–V10, BiteOpt (V11) | Optimizim i pikëve sipas kontributit në HV | 0.613351 → 0.618298 | `feature/nsga2-v2` |
| 16–17 nën | MOEA/D (7 raunde), SMS-CMA-ES, FCMAES MODE | Dekompozim dhe strategji evolucionare | 0.618477 → 0.620387 | `feature/nsga2-v2` |
| 17 nën | Kërkim strukturor global | Kërkim mbi strukturat Walker (S, P, F) | – | `feature/nsga2-v2` |
| 18 nën | MODE hibrid me Numba dhe igraph | Gjeometri me Numba, rrugë më të shkurtra me igraph, fitness shumë më i shpejtë | 0.621029 → 0.623438 | `feature/nsga2-v2` |
| 19 nën | MAP-Elites | Arkiv cilësi-diversitet sipas strukturave | 0.623754 → 0.624108 | `feature/map-elites-esa` |
| 19–24 nën | ALNS V1–V4, multistart, orbit-focused, Beam-ALNS, DE | Operatorë shkatërrimi/riparimi me pesha adaptive; hapi më i madh para V13 | 0.625529 → 0.639907 | `feature/alns-*`, `feature/multistart-alns`, `feature/beam-alns`, `feature/hv-differential-evolution` |
| 24–25 nën | Analizë Pareto, N fiks, simulated annealing | `analiza.py`, `bashko.py`, `opt_fiks_n.py` | 0.639504 → 0.639557 | `feature/hv-fixed-n` |
| 25 nën – 3 dhj | Pareto Local Search V1–V10 | Motor i shpejtë HV, checkpoint-e, operatorë adaptivë, strukturorë dhe të udhëhequr nga shpërblimi | 0.639569 → 0.641157 | `feature/pls-*` |
| 4–5 dhj | V12, V13, V14 | Zgjedhje e saktë roverësh, harta e fazave, modeli me ishuj, brezat | 0.641189 → 0.646559 | `feature/struct-cma-v12` |
| 5 dhj | V15 | Raundet 7–16 të brezave, provat me bishtin | 0.646747 | `feature/struct-cma-v12` |

Skriptet e versioneve V5–V10 të 15 nëntorit nuk janë në repo; ruhen vetëm rezultatet në `results/hv_optimization_v*`.

## Rrugëtimi para V12

Vlerat me shënimin "GitHub" janë në mesazhet e commit-eve; të tjerat janë vlera të raportuara nga ekzekutimet lokale, që nuk janë në repo.

### NSGA-II: implementimi fillestar

Puna nisi me kuptimin e problemit, mjedisin Python dhe ekzekutimin e evaluatorit të ESA-s. NSGA-II ndërtoi frontin e parë Pareto dhe tregoi si kontrollohen kufizimet dhe si krijohet dorëzimi. Rezultatet e hershme ishin HV ≈ 0.5246 (eksperiment paraprak me 15 zgjidhje), 0.589343 (dorëzimi i parë më 25 tetor, 54 pika, rillogaritur nga `submission/esa_submission.json`) dhe 0.607666 (NSGA-II V2 me 100 zgjidhje, `submission/esa_submission_100.json`). Nga kjo periudhë është raportuar edhe 0.6183 (jo në repo). U kontrollua edhe përputhja mes ekzekutimit lokal dhe Kaggle.

### DE, MOEA/D, MAP-Elites dhe arkivat Pareto

Pas NSGA-II u provuan Differential Evolution, MOEA/D, MAP-Elites, arkiva Pareto dhe përzgjedhje sipas kontributit në HV. Eksperimenti DE me 10 000 vlerësime dha HV 0.632678 (GitHub). Përfundimi kryesor: duhet përmirësuar i gjithë fronti me 100 zgjidhje, jo një konfigurim i vetëm.

### ALNS: Adaptive Large Neighborhood Search

ALNS kaloi në versionet fillestar, V2, V3, V4 dhe V5, plus variante të fokusuara te orbitat, ALNS me CMA-ES dhe Beam Search. Operatorët kryesorë: `orbit_local`, `orbit_large`, `walker_local`, `walker_reset`, `rover_relocate`, `constellation_rebuild`. ALNS V4 dha HV 0.639415104087, i verifikuar për 100 konfigurime (GitHub `e42c407`); më i miri i familjes ishte 0.639907302360 (GitHub `8f3bfc4`).

### Përshpejtimi i evaluatorit

Numba përshpejtoi ndërtimin e grafit (`experiments/esa_numba_geometry.py`), python-igraph llogariti rrugët më të shkurtra (`experiments/fcmaes_fast_fitness.py`), dhe çdo rezultat final u verifikua me evaluatorin origjinal të ESA-s.

### Pareto Local Search V1–V11

PLS krijonte kandidatë duke ndryshuar konfigurimet ekzistuese, llogariste fitimin në HV dhe mbante ato që e përmirësonin, me pesha adaptive dhe statistika për çdo operator.

| Versioni | HV | Burimi |
| --- | --- | --- |
| PLS V2 | 0.639972829765 | GitHub `0af082a` |
| PLS V3 | 0.640097021907 | GitHub `0327dfb` |
| PLS V4 | 0.640162756866 | GitHub `2e99e68` |
| PLS V5 | 0.640176011870 | GitHub `a29cdca` |
| PLS V7 | 0.640253237552 | GitHub `18ac15a` |
| PLS V7, eksperimente të mëvonshme | 0.640510394287 | GitHub `ee9e733` |
| PLS V9 | 0.640659708300 | GitHub `83e1f54` |
| PLS V9 | 0.640696174776 | e raportuar, jo në repo |
| PLS V10 | 0.640766260277 | GitHub `7c7eba1` |
| PLS V10 | 0.640788659344 | e raportuar, jo në repo |
| PLS V10, 100 000 hapa | 0.641156661942 | GitHub `8879b88` (rillogaritur) |

V10 kishte 12 operatorë: `orbit_local`, `orbit_medium`, `walker_orbit`, `rover_relocate`, `walker_local`, `gap_search`, `path_relink`, `structure_jump`, `gap_bridge`, `rover_orbit_joint`, `side_transplant`, `differential_orbit`. Më të dobishmit: `differential_orbit`, `side_transplant`, `structure_jump`, `path_relink`. Buxheti: 2 000, 5 000, 10 000, 20 000, 25 000 dhe 100 000 hapa.

### WinError 32 dhe rikthimi nga checkpoint-i

Gjatë ekzekutimit me 100 000 hapa, Windows nuk lejoi zëvendësimin e checkpoint-it sepse skedari ishte i bllokuar nga një proces tjetër (`PermissionError: [WinError 32]`, zakonisht nga OneDrive). Me `--resume` algoritmi u rikthye nga hapi 99 500 dhe e përfundoi ekzekutimin. V12 e zgjidhi këtë me shkrime atomike që riprovojnë kur skedari është i bllokuar.

### Mospërputhja e HV-së te V10

Terminali raportoi HV 0.641566619420 dhe ky numër shkoi në mesazhin e commit-it `8879b88`. Rillogaritja e pavarur e skedarit në GitHub dha 0.641156661942: të njëjtat shifra me një "1" më pak. Tre commit-et e mëparshme përputhen deri në 12 shifra. Që atëherë çdo rezultat verifikohet me `verify_submission_hv.py`.

## Analiza e evaluatorit

Analiza tregoi se më shumë kërkim lokal nuk mjaftonte për të kaluar HV 0.646; duhej shfrytëzuar struktura e evaluatorit.

| Drejtimi i propozuar | Çfarë ndodhi |
| --- | --- |
| Zgjedhja e roverëve sipas kostos | E saktë (V12): grupi më i mirë prej 4 nga 100, i përputhur me evaluatorin deri në 1e-16. Dha gjithë fitimin e V12. |
| Përshpejtimi i Dijkstra | `scipy.sparse.csgraph.dijkstra` me një ndërtim grafi për të gjithë roverët, rreth 7× më shpejt. |
| Arkiv Pareto me më shumë se 100 zgjidhje | Arkiv i pakufizuar dhe zgjedhje e saktë me DP 2D; baza e modelit me ishuj. |
| Optimizim strukturor me CMA-ES | Nuk dha fitim: strukturat fqinje mbetën 0.005–0.017 më keq në J1. |
| Optimizimi i parametrave η | V14 (kurba e plotë): e saktë dhe 24× më e shpejtë, por vetëm +2e-6. |
| (zbuluar gjatë punës) Harta e fazave | Zbulimi kryesor i V13: +0.0025 nga skanimi i fazave. |

## Faza finale: metoda V10–V15 në detaje

**Commit-et e fazës finale** (dega `feature/struct-cma-v12`, në UTC):

| Data | Commit | Versioni | Çfarë shtoi | HV i verifikuar |
| --- | --- | --- | --- | --- |
| 4 dhj 09:42 | `957e08c` | V12 | `struct_cma_v12.py`, `verify_submission_hv.py`, krahasimi V10/V12 me 3 seed-e, `kaggle/v12_structural_cma.ipynb`, `docs/V12_REPORT.md` | 0.641188637363 |
| 4 dhj 12:18 | `07648c0` | V13 | `phase_search_v13.py`, `geometry_scan_v13b.py`, `deep_tune_v13c.py` | 0.643665315422 |
| 4 dhj 22:27 | `42e1171` | V14 | `curve_search_v14.py`, `head_polish_v14.py` (eksperimente) | – |
| 5 dhj 03:56 | `1e5789f` | V13/V14 | Modeli me ishuj, brezat, `docs/V13_V14_REPORT.md`, `results/v13_final/` | 0.646559147817 |
| 5 dhj 10:42 | `5857144` | V15 | `tail_scan_v15.py`, `tail_cma_v15.py`, `island/headtune.py`, `results/v15_final/VERIFY.txt` | 0.646746566405 |

1. **V10, Pareto Local Search (`pls_hv_fast_v10.py`).** Kërkim lokal mbi frontin me motor të shpejtë vlerësimi. Rezultati i verifikuar: HV 0.641156661942 (commit `8879b88`).
2. **V12, CMA-ES strukturor me zgjedhje të saktë roverësh (`struct_cma_v12.py`).**
    - Roverët janë të ndashëm: J1 është mesatarja e kostove për rover, prandaj një ndërtim i vetëm i grafit me të 100 roverët jep koston e secilit. Pastaj zgjidhet saktësisht grupi më i mirë prej 4 që respekton rregullin e 3000 km. Përputhet me vlerësuesin origjinal deri në 1e-16 dhe është rreth 7× më i shpejtë.
    - CMA-ES optimizon 8 parametrat orbitalë (a, e, i, ω të dy Walker-ave) për strukturën e një pike ose fqinjët e saj (S/P ±1/±2).
    - Arkiv i pakufizuar jo-dominues dhe zgjedhje e saktë 2D me programim dinamik (DP) e 100 pikëve.
    - Gjetja: i gjithë fitimi erdhi nga zgjedhja e roverëve (15 pika me grup më të mirë roverësh, +2.79e-5 në 100 vlerësime). CMA-ES strukturor nuk dha fitim.
3. **V13, kërkimi sipas fazës (`phase_search_v13.py`).** Një ndryshim i vogël në boshtin gjysmë-madhor a vepron si zhvendosje faze përgjatë orbitës që rritet me kohën. Një rrjetë fazash G × G plus një skanim latice gjen fazat pothuajse optimale për çdo strukturë, dhe `da_for_phase` e kthen fazën në ndryshim të a. Kjo prodhoi familje të reja konstelacionesh që mundën frontin e vjetër në N të lartë.
4. **V13, modeli me ishuj (`island/cycle.sh`).** Në çdo raund, 3–4 ekzekutime V10 me nga 30k vlerësime nisin nga fronti më i mirë. Rezultatet bashkohen në një pool dhe DP i saktë 2D zgjedh 100 pikët HV-optimale (`phase_search_v13.py merge`). Çdo kandidat rivlerësohet me `udp.fitness` origjinal dhe raundet rifillojnë nga checkpoint-et.
5. **V14, diversiteti sipas brezave (`island/banddrop.py`, `island/bandcycle.sh`).** Kur ishujt arritën plato, secili ishull nis nga fronti më i mirë me një brez të f2 (kokë, mes i sipërm, mes i poshtëm, bisht) të zëvendësuar me alternativa nga struktura të tjera. Bashkimi përdor gjithmonë frontin më të mirë si bazë, prandaj rekordi nuk mund të përkeqësohet kurrë. Raundet 1–6 dhanë −6465.59; raundet 7–16 (V15) e çuan në −6467.47.

**Çfarë nuk funksionoi:**

- CMA-ES strukturor (V12): strukturat fqinje mbetën 0.005–0.017 më keq në J1 edhe pas 192 vlerësimesh.
- Skanimet me N të ulët (N 18–50): 0.005–0.02 më keq se fronti.
- Kërkimi i kurbës së plotë (`curve_search_v14.py`): i saktë dhe 24× më i shpejtë, por dha vetëm +2e-6.
- Lustrimi dhe ndërrimi i kokës (`head_polish_v14.py`): kokat me N 121–139 arritën 0.71902, jo 0.71870 të kokës 81/36.
- V15, skanimi i bishtit (`tail_scan_v15.py`): 660 familje të reja të vogla (16–26 satelitë) për gjeometrinë e përbashkët të bishtit; më e mira arriti J1 0.7535 në η 1000, kundrejt 0.7495 të bishtit aktual.
- V15, CMA-ES me hapa të vegjël mbi bishtin (`tail_cma_v15.py`), i vlerësuar me kurbën e plotë: pa fitim.

## Rezultatet

| Faza | HV | Rezultati zyrtar |
| --- | --- | --- |
| V10 i verifikuar (commit 8879b88) | 0.641156661942 | −6411.57 |
| V12 + V10 (5000 vlerësime) | 0.641188637363 | −6411.89 |
| V13 skanim fazash + V10 | 0.643665315422 | −6436.65 |
| Modeli me ishuj, raundi 8 | 0.645659624136 | −6456.60 |
| Modeli me ishuj, raundi 14 | 0.646123366893 | −6461.23 |
| Modeli me ishuj, raundi 20 (plato) | 0.646485229999 | −6464.85 |
| Diversiteti sipas brezave, raundet 1–6 | 0.646559147817 | −6465.59 |
| Diversiteti sipas brezave, raundet 7–16 (V15) | **0.646746566405** | **−6467.47** |

**Krahasimi i kontrolluar V10 kundrejt V12** (e njëjta bazë, 5000 vlerësime, seed 1–3):

| Versioni | seed 1 | seed 2 | seed 3 | Fitimi mesatar |
| --- | --- | --- | --- | --- |
| V10 | +5.71e-6 | +2.15e-6 | +2.33e-6 | +3.40e-6 |
| V12 pa kalimin e roverëve | +1.78e-5 | +9.25e-6 | 0 | +9.01e-6 |
| V12 | +2.79e-5 | +2.79e-5 | +2.79e-5 | **+2.79e-5** |
| V12, pastaj V10 (fitim shtesë) | +4.11e-6 | +1.74e-6 | +1.58e-6 | +2.48e-6 |

## Figurat

Të gjitha figurat janë ndërtuar vetëm nga të dhënat e eksperimenteve në repo: çdo skedar dorëzimi u rivlerësua me `udp.fitness` origjinal (86 skedarë). Të dhënat e figurës 1 janë në `docs/figures/fig1_te_dhenat.csv` dhe `docs/figures/fig1b_rekordet_v13_v15.csv`.

### Figura 1: HV kundrejt numrit të vlerësimeve, nga ALNS deri te V15

![HV kundrejt vlerësimeve](docs/figures/fig1_hv_kundrejt_vleresimeve.png)

Paneli A: rreth 1 003 000 vlerësime kandidatësh nga ALNS (HV 0.6241) deri te V12 (0.641189). Vlerësimet merren nga checkpoint-et e ALNS dhe nga buxhetet e ekzekutimeve PLS; dy ekzekutime pa buxhet të regjistruar nuk shtojnë vlerësime. Paneli B: 40 rekordet e verifikuara të V13–V15; numri i vlerësimeve për rekord nuk u regjistrua, prandaj boshti është numri i rekordit.

### Figura 2: Fronti Pareto, nga dorëzimi i parë te V15

![Fronti Pareto](docs/figures/fig2_fronti_pareto.png)

Pesë frontet: NSGA-II (dorëzimi i parë, 54 pika, HV 0.589343), NSGA-II V2 (100 pika, 0.607666), ALNS V4 (0.639557), PLS V10 me 100 000 hapa (0.641157) dhe V15 (0.646747). Zmadhimi tregon që V15 është nën PLS V10 pothuajse në gjithë frontin, më qartë për J2 0.2–1.0.

### Figura 3: Kontributi i operatorëve të PLS V10

![Kontributi i operatorëve](docs/figures/fig3_kontributi_operatoreve.png)

Nga `results/pls_v10_100000_seed_808080/operator_stats.json` (100 000 tentativa). `differential_orbit` (1.36e-4) dhe `side_transplant` (1.30e-4) dhanë pjesën më të madhe të fitimit; `path_relink` dhe `structure_jump` ndihmuan më pak; `gap_search`, `walker_local` dhe `rover_relocate` nuk dhanë asnjë përmirësim.

### Figura 4: Grafi i rrjetit satelitor

![Grafi i rrjetit satelitor](docs/figures/fig4_grafi_rrjetit_satelitor.png)

Zgjidhja nr. 31 e V15 në epokën 1, vizatuar me `udp.plot` të ESA-s: Walker 1 me 8×2/5 = 16 satelitë, Walker 2 me 5×2/4 = 10, 7 anijet-mëmë dhe 4 roverët. Vija jeshile është rruga më e shkurtër (Dijkstra) nga anija-mëmë 1 te roveri 1. Ky është grafi i rrjetit mbi të cilin llogaritet J1, ndryshe nga grafiku i frontit Pareto në figurën 2.

## Verifikimi i pavarur i V15

| Kontrolli | Rezultati |
| --- | --- |
| SHA-256 | `af1ebb4e43c9d145060bfea8d83a9576411bd28dedc3cb06aa6326fc8bad5d40` (i njëjtë me `VERIFY.txt`) |
| Konfigurime / të ndryshme / të realizueshme | 100 / 100 / 100 |
| Brenda kufijve, pjesët diskrete të plota | Po, për të 100 |
| HV me llogaritje të vetë 2D (pa pygmo) | 0.646746566404915 |
| HV me pygmo | 0.646746566404915 |
| `combine_scores` zyrtar | −6467.465664049147 |
| Diapazoni i frontit | J1 0.718607–1.147459, J2 0.000294–1.170000 |

Çdo vektor u vlerësua me `udp.fitness` origjinal nga `constellation.py`, në një mjedis të ri Linux me pygmo 2.20 dhe një zëvendësues minimal për pykep (vetëm `epoch`, `EARTH_RADIUS`, `MU_EARTH` të pykep 2.x). HV u llogarit edhe me një skript të shkurtër që rendit pikat sipas J1 dhe mbledh drejtkëndëshat deri te [1.2, 1.4].

## Renditja në konkurs

Rezultati lokal −6467.47 është 0.82 pikë më i mirë se −6466.65 i vendit të parë të raportuar. Ngarkimi në platformën e ESA-s duket i mbyllur, prandaj nuk ka ende evidencë që rezultati është pranuar në leaderboard-in zyrtar. Kur të ketë një pamje ose lidhje të leaderboard-it me −6467.47, ajo shtohet këtu.

## Tabela përfundimtare e algoritmeve

| Faza | Algoritmi | HV më i mirë | Burimi | Roli |
| --- | --- | --- | --- | --- |
| tetor–6 nën | NSGA-II, NSGA-II V2 | 0.589343 (dorëzimi i parë), 0.607666 (V2) | GitHub, rillogaritur | Fronti i parë, formati i dorëzimit |
| 10–15 nën | Pareto local search, hibrid V3–V4 | 0.613118711 | GitHub | Përmirësimi i frontit |
| 15 nën | Optimizim HV V5–V10, BiteOpt V11 | 0.618298108 | GitHub | Kontributi në HV |
| 16–17 nën | MOEA/D, SMS-CMA-ES, FCMAES MODE | 0.620387120332 | GitHub | Metoda shumëobjektive |
| 18 nën | MODE hibrid + Numba + igraph | 0.623438307132 | GitHub | Evaluator më i shpejtë |
| 19 nën | MAP-Elites | 0.624107938431 | GitHub | Diversitet strukturash |
| 19–24 nën | ALNS V1–V5, DE, Beam, multistart | 0.639907302360 | GitHub | Hapi i madh i parë |
| 24–25 nën | N fiks + simulated annealing | 0.639556996776 | GitHub | Pikënisja e PLS |
| 25 nën–3 dhj | PLS V1–V10 | 0.641156661942 | GitHub (rillogaritur) | 12 operatorë, deri 100 000 hapa |
| 4 dhj | V12 zgjedhje e saktë roverësh | 0.641188637363 | GitHub | Roverë optimalë, verifikuesi |
| 4–5 dhj | V13 faza + modeli me ishuj | 0.646485229999 | Raporti V13/V14 | Hapi i madh i dytë |
| 5 dhj | V14 brezat (raundet 1–6) | 0.646559147817 | GitHub | Kaloi platonë |
| 5 dhj | V15 brezat (raundet 7–16) | **0.646746566405** | Verifikuar | Rezultati final, −6467.47 |

## Çfarë mësuam

1. Në probleme shumëobjektive optimizohet i gjithë fronti Pareto, jo një konfigurim.
2. Kombinimi i algoritmeve është më efikas se një algoritëm i vetëm.
3. Shpejtësia e evaluatorit është vendimtare kur duhen qindra mijëra vlerësime.
4. Mutacionet lokale nuk mjaftojnë për ndryshime të mëdha strukturore.
5. Struktura e problemit (roverët e ndashëm, faza orbitale) vlen më shumë se buxheti më i madh.
6. Verifikimi me evaluatorin origjinal është i domosdoshëm.
7. Git, checkpoint-et dhe dokumentimi janë pjesë e metodës.
8. Krahasimet bëhen me të njëjtën bazë, buxhet dhe seed-e.

## Struktura e kodit (`experiments/hv_tools/`)

| Skedari | Roli |
| --- | --- |
| `pls_hv_fast_v10.py` | V10: Pareto Local Search, motori bazë i ishujve |
| `struct_cma_v12.py` | V12: zgjedhja e saktë e roverëve + CMA-ES strukturor |
| `phase_search_v13.py` | V13: harta e fazave (`worker`) dhe bashkimi DP i pool-it (`merge`) |
| `geometry_scan_v13b.py` | V13b: skanim i gjeometrisë dhe `tune` (hill-climb) |
| `deep_tune_v13c.py` | V13c: rregullim i thellë i kandidatëve më të mirë |
| `island/cycle.sh` | Modeli me ishuj (raunde V10 + merge) |
| `island/banddrop.py`, `island/bandcycle.sh` | V14: diversiteti sipas brezave |
| `curve_search_v14.py`, `head_polish_v14.py` | Eksperimente V14 pa fitim të rëndësishëm |
| `tail_scan_v15.py`, `tail_cma_v15.py` | Eksperimente V15 mbi bishtin, pa fitim |
| `verify_submission_hv.py` | Verifikimi i një skedari dorëzimi |

## Verifikimi dhe riprodhimi

**Verifikimi i zgjidhjes finale** (Windows, Miniforge Prompt, nga rrënja e repo-s):

```
conda activate esa-project
python experiments\hv_tools\verify_submission_hv.py results\v15_final\v13_submission_hv_0.646746566405.json
```

Rezultati i pritur: 100 vektorë, 100 të ndryshëm, 100 të realizueshëm; HV `0.646746566405` (projekti dhe pygmo); `combine_scores` ≈ `-6467.47`. Dalja e verifikimit ruhet edhe në `results/v15_final/VERIFY.txt`.

**Riprodhimi i V12:**

```
python experiments\hv_tools\struct_cma_v12.py --base results\pls_v10_100000_seed_808080\pls_improved_submission.json --out C:\esa_runs\v12_s1 --evaluations 5000 --seed 1
```

**Riprodhimi i V13/V14 (Linux ose Kaggle):**

```
bash experiments/hv_tools/island/cycle.sh <best.json> <raunde> <raundi_i_parë>
bash experiments/hv_tools/island/bandcycle.sh <best.json> <raunde> <raundi_i_parë>
```

Shënime:

- Dosjen e daljes vendose jashtë OneDrive (p.sh. `C:\esa_runs`) që të shmanget gabimi WinError 32.
- Skriptet e ishujve përdorin `/tmp/gs/pool`, `/tmp/runs` dhe `PYTHONPATH=/tmp/shim` (shim minimal për pykep 2.x). Ndryshoji në dosje lokale para se t'i ekzekutosh diku tjetër.
- Kërkimi është stokastik, prandaj një riekzekutim nuk jep saktësisht të njëjtët vektorë; verifikimi i skedarit final riprodhohet saktësisht.
- Asnjë skedar nuk mbishkruhet: daljet hapen me `open(..., "x")`.

## Shënime

- Commit-i `91c4bcc` shkruan 0.64040344090, ndërsa commit-et përreth janë rreth 0.64010–0.64016: ka gjasa të jetë gabim shtypi.
- Mesazhi i commit-it `8879b88` shkruan 0.641566619420, por HV i rillogaritur është 0.641156661942 (një "1" mungon). Vlera e saktë e nisjes është 0.641156661942.
- Çdo vektor vjen nga ekzekutimet e këtij projekti, duke nisur nga fronti V10 i verifikuar. Nuk është përdorur asnjë zgjidhje e jashtme.
