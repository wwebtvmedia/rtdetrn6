# Journal d'entraînement — Schrödinger Bridge (VAE label-conditionné + drift CFM)

> Tenue du 2026-09-21 au 2026-09-24. Ce fichier récapitule tous les événements,
> diagnostics, actions et décisions pris pendant l'entraînement headless sur
> vast.ai, avec les preuves associées. Il complète `stats/stats_history.jsonl`
> (données brutes par epoch/run) et `samples_recus/` (images préservées).

## 1. Contexte

- **Modèle** : VAE conditionné label (latents 8ch, images 96×96) + drift ODE
  CFM + Langevin. Phase 1 : VAE seul (recon+KL+…). Phase 2 : décodeur gelé,
  encodeur + drift entraînés. Phase 3 : joint.
- **Métrique fonctionnelle** : sonde `decode(mu)` toutes les 10 epochs
  (PSNR sur vraies images) — le décodeur étant gelé, toute chute = l'encodeur
  quitte son manifold.
- **Infra** : box vast.ai RTX 3060 (contrat 51904850, ssh -p 24850
  root@ssh8.vast.ai, 0,055 $/h). Ancienne box 3090 (51799607) détruite le
  22/09. Veille automatique toutes les 10 min (cron `automation-5891784d`).

## 2. Chronologie

### 2026-09-20/21 — Diagnostic du régime mort de phase 2
- **Symptôme** : mu_std 0,83 → 0,64, sonde 10,7 → 4,6 dB, encodeur dérivant
  ~2 %/epoch de son ancre.
- **Cause trouvée (sondes de gradient)** : l'InfoNCE contracte les latents par
  classe (1 pas = −0,026 mu_std, 4× plus que la consistency) ; en phase 2, pas
  de recon pour contrebalancer.
- **Fixs** (commit `cd3b538`, `984ae8d`, `d416775`) :
  - `PHASE2_CONTRASTIVE_FACTOR` créé (knob hot-tunable), réglé à **0** ;
  - les knobs PHASE2/PHASE3_VAE_LR_FACTOR jamais lus → LR dérivé de la phase
    courante chaque epoch (le bug « 10× après restart » corrigé) ;
  - dropout d'étiquette du drift aligné exactement avec la branche uncond de
    l'inférence (embedding zéro) ;
  - régime validé par A/B à ep240 : **consistency 1,0 + diversité 1,5 +
    InfoNCE 0** → sonde 10,73 dB contre 4,61 dB à l'ancien régime.
- **Rollback ep229** (ckpt purgé du schedule empoisonné, `7b0f6d6`).
- Escalade consistency 6,0 testée et **rejetée** : accélérait la chute.
- Crash `NameError: mu_std_min` (04:46) : les SONDES référençaient des locals
  de `train_epoch` — fix passage de paramètres explicites.

### 2026-09-22 — Migration box + outillage
- Box 3090 expirée → **migration RTX 3060**, reprise depuis ep229 (13:45 UTC).
- Outillage mis en place :
  - `/root/archive_best.sh` : archive `latest.pt` à chaque record de sonde
    (rétention 5, `best.txt` mémorise le record) ;
  - `scripts/collect_stats.py` → `stats/stats_history.jsonl` (parse les
    extracts de train.log par run/epoch) ;
  - veille cron 10 min : santé, stats, benchmarks aux jalons, relance si mort.
- Images de l'ancienne lignée préservées (`samples_recus/ancienne_lignee/`).

### 2026-09-23 matin — Run7 (cons 1,0), record puis dérive
- 04:34-05:15 : trois redémarrages rapides depuis ep330 (après crash), coût
  total ~1 epoch ; continuité de l'ancre vérifiée (anchor_dist 73,56 → 73,67).
- 07:13 — **RECORD : sonde ep340 = 11,19 dB** (ancien 10,73 ep240) ; archivé.
- 08:42 — benchmark ep350 : **10,08-9,64 dB vs 8,95 (ancienne lignée)** →
  nouvelle lignée gagnante ; images `samples_recus/ep350_v2/`.
- 10:10 ep360 = 10,43 ; 11:38 ep370 = 10,56 (2e meilleure mesure).
- 13:06 — **ep380 = 8,28 dB : WATCH** (mu_ref_mse ×5 : 0,083 → 0,414 ;
  mu_max_abs 8 → 13-15 ; percentiles centraux qui se resserrent).
- 14:34 — **ep390 = 6,49 dB : régression confirmée** (2 lectures). L'AUTO-GUARD
  double consistency 1,0 → 2,0 mais **découverte d'un conflit de design** :
  `load_overrides()` ré-applique l'ancienne valeur du fichier à chaque epoch et
  annule le doubling en <1 min.
- 14:43 — fix manuel : `CONSISTENCY_WEIGHT: 2.0` écrit dans
  `config_overrides.json` (le frein tient enfin).
- 16:02 — **ep400 = 6,39 dB** : le frein 2,0 stabilise mais n'inverse pas.
  Protocole : **rollback vers `best_probe_ep340.pt`** (16:10), redémarrage avec
  consistency 2,0 dès le départ. (État ep400 sauvegardé
  `~/latest_pre_rollback_ep400.pt`.)

### 2026-09-23 soir — Run9 (cons 2,0), 2e effondrement identique
- 18:16 — ep350 (v2) = **10,59 dB** (+0,95 vs même point sans frein) ; fix du
  guard déployé (commit `8e80bf1`) : le guard **persiste** ses changements dans
  `config_overrides.json` (source de vérité unique), le relâchement ne touche
  que ses propres valeurs, ligne TRACE dupliquée supprimée.
- 19:44 ep360 (v2) = 10,21 ; 21:12 ep370 = 10,36.
- 22:40 — **ep380 (v2) = 6,19 dB : 2e effondrement, même fenêtre ep375-380,
  même signature (mu_ref_mse 0,45, queues larges)** malgré consistency 2,0.
  Conclusion : la consistency n'est pas le levier — le déclencheur est
  elsewhere.

### 2026-09-24 — Cause racine mesurée + fix plancher (run10, v3)
- **Sonde d'attribution de gradients** (`scripts/grad_attribution.py`, commit
  `c67f51c`) — un pas SGD par perte, depuis le même état :
  - état sain (ep340) : consistency −0,03 et diversité −0,01 de mu_std par 5
    pas — **aucune perte ne pousse mu_std vers le haut** → hémorragie lente
    sans force de rappel ;
  - état dérivé (ep380, mu_ref_mse 0,56) : gradient consistency norme 37,7
    (×14) et 1 pas effondre mu_std 0,811 → 0,360 — le correcteur du guard
    détruit le latent qu'il veut restaurer ;
  - la fenêtre de déclenchement (~ep375-380) est identique à cons 1,0 et 2,0.
- **Fix** : terme `mu_floor = relu(MU_STD_FLOOR − mu.std())² × WEIGHT` dans la
  loss de phase 2 (hot-tunable, défauts 0,84 / 20,0) — la force de rappel
  positive manquante.
- 23:02 — 2e rollback ep340 + déploiement du fix → **run10 (v3)** :
  consistency 2,0 / diversité 1,5 / InfoNCE 0 / plancher 0,84×20.
- 23:14 — ep341 : knobs appliqués, mu_std remonte à 0,835 (au-dessus de la
  bande historique).

### 2026-09-24 nuit/mat — Run10 : 3e effondrement (surcorrection) + run11
- 01:00 ep350 = 10,08 ; 02:28 ep360 = 10,17 ; mu_ref_mse plat (0,075-0,084).
- 03:57 ep370 = 9,13 : la dérive reprend dans la même fenêtre (mu_ref_mse
  0,265) mais **amortie** — mu_std tenu 0,82-0,83 par le plancher (contre
  0,76-0,80 dans les runs morts).
- 04:47-05:52 : zone de bascule, pression maximale (mu_max_abs 14-16,
  mu_std qui glisse 0,83 → 0,78).
- 05:26 — **ep380 = 6,49 dB : 3e effondrement au même endroit, signature
  INVERSÉE** : ch_std 1,044 (cible 0,80), percentiles ÉLARGIS (±1,75). Le
  plancher 0,84×20 sur-correctionnait — appliqué au std de chaque batch
  (fluctuant 0,65-1,0), il gonflait la variance au-delà du manifold du
  décodeur.
- 05:35 — ajustement à chaud : `MU_STD_FLOOR 0,80 × 4` + consistency 4,0
  (posée par le guard persistant).
- 05:44-05:53 — **mu_std enfreint le seuil 2 fois** (0,691 puis 0,654) :
  consistency 4,0 contracte, le plancher doux ne compense pas.
- 05:58 — **3e rollback ep340** → **run11** avec la dernière combinaison
  restante depuis un état sain : consistency 2,0 + diversité 1,5 + InfoNCE 0 +
  **plancher doux 0,80×4**. État dérivé ep383 sauvegardé
  (`~/latest_derive_ep383_v3.pt`).
- 06:10 — ep341 (run11) : régime appliqué, mu_std 0,842, ancre restaurée.

**Critère d'arrêt du run11** : sonde ep350 ≥ 10 dB ; si la zone ep370-380
redescend < 9,5 ou tout probe < 7 → arrêt du training sur le meilleur modèle
(ep340, 11,19 dB) et recommandation de passer en phase 3 (recon légère pour
faire co-évoluer encodeur et décodeur — le mur ep375-380 est structurel pour
un décodeur gelé : 3 régimes différents y sont morts de la même façon).

## 3. Leçons de design (audit complet du 23/09 + correctifs)

1. **Toute perte à poids non nul doit être contrebalancée en phase 2** :
   InfoNCE (contraction par classe) a détruit le premier régime ; depuis,
   InfoNCE = 0 en phase 2 (`PHASE2_CONTRASTIVE_FACTOR`).
2. **Il faut une force de rappel explicite sur mu_std** : consistency tire vers
   l'ancre (et contracte), la diversité est faible ; sans plancher, la variance
   saigne jusqu'à l'avalanche.
3. **Le hot-reload est la source de vérité** : tout changement automatique de
   knob DOIT être persisté dans `config_overrides.json` (fix 8e80bf1), sinon
   il est annulé à l'epoch suivante.
4. **Un correcteur fort sur un état dérivé aggrave le mal** (gradient ×14) :
   escalader consistency n'a jamais déplacé le point de bascule.
5. **Cohérence vérifiée saine** (audit 23/09) : signes des pertes, CFM
   (interpolation/cible z1−z0), Euler/Heun/RK4, CFG + dropout d'étiquette,
   EMA (poids + buffers), LR cosinus × facteur de phase (preuve live exacte),
   gel du décodeur phase 2, sauvegarde/restauration de l'ancre, prior 0,8
   identique train/génération.

## 4. Trajectoire des sondes decode(mu) par régime

| ep | cons 1,0 (run7) | cons 2,0 (run9) | cons 2,0 + plancher fort (run10) | cons 2,0 + plancher doux (run11) |
|----|-----------------|-----------------|----------------------------------|----------------------------------|
| 340 | **11,19** (record) | = reprise | = reprise | = reprise |
| 350 | 9,64 | 10,59 | 10,08 | en cours (~08:15) |
| 360 | 10,43 | 10,21 | 10,17 | — |
| 370 | 10,56 | 10,36 | 9,13 | — |
| 380 | 8,28 | **6,19** (mort) | **6,49** (mort, surcorrection : ch_std 1,04) | — |
| 390 | **6,49** (mort) | — | 0,65 mu_std → rollback (cons 4,0) | — |
| 400 | 6,39 (rollback) | — | — | — |

Signature de chaque mort : run7/run9 = **contraction** (percentiles
resserrés, ch_std 0,75) ; run10 = **expansion** (percentiles ±1,75, ch_std
1,04) — surcorrection du plancher fort. Le mur ep375-380 est le même dans
les trois cas.

## 5. Artefacts et fichiers clés

- `samples_recus/ancienne_lignee/` : ep301/ep351 de l'ancien régime (référence).
- `samples_recus/ep350_v2/` : probes/grilles des régimes 1,0 / 2,0 (+ep360/370).
- `samples_recus/ep370_v3/` : sonde 9,13 dB + générations du régime à plancher.
- `stats/stats_history.jsonl` : 10 runs consolidés (pertes, anchor_dist, mu_std).
- Box : `/root/sbridge/ckpt_archive/best_probe_ep340.pt` (record 11,19) + ep240
  (10,73) ; `best.txt` ; `config_overrides.json` (source de vérité des knobs) ;
  backups `~/latest_pre_rollback_ep400.pt`.
- Commits clés : `cd3b538` (knobs+uncond), `7b0f6d6` (schedule), `d416775`/
  `984ae8d` (SONDES), `8e80bf1` (persistance guard + TRACE dup), `bec2b94`
  (images+stats), `c67f51c` (plancher + grad_attribution).

## 6. e2e VHDL (local, parallèle)

- Driver cosim `/home/pc/e2e_run` (20 pas, ~24 h/pas mesuré) :
  - pas 0 : z[1] PASS (corr 0,98) / v[0] FAIL (dump fautif, bug
    d'instrumentation connu) ;
  - pas 1 : z[2] limite (corr 0,934, seuil 0,95 — dérive qui s'accumule) /
    v[1] FAIL (même cause) ;
  - pas 2/20 en cours au 24/09 04:47.
- Rythme ~24 h/pas → 20 pas ≈ 20 jours : hors budget box actuel, point
  d'arrêt à décider vers le 25-26/09.

### 2026-09-24 10:53 — ep370 = 7,13 dB : critère d'arrêt atteint → STOP
- Le run11 (4e régime : cons 2,0 + plancher doux 0,80×4) s'effondre LUI AUSSI
  dans la fenêtre, et plus tôt que les autres (7,13 à ep370 vs 10,36-10,56).
  mu_ref_mse 0,45 = avalanche. Bilan : 4 régimes, 4 morts au même mur
  ep370-380 — le mur est structurel pour un décodeur gelé en phase 2 pure.
- Décision (protocole d'arrêt posé au run11) : **arrêt du training**.
  Training + boucle d'archivage arrêtés sur la box (10:56 UTC).
- **Livrable final : `best_probe_ep340.pt` (sonde 11,19 dB)**, rapatrié en
  local : `checkpoints_final/best_probe_ep340.pt`.
- Recommandation pour reprendre plus tard : **phase 3** (recon légère via
  `PHASE3_RECON_SCALE`, décodeur dégelé) pour faire co-évoluer encodeur et
  décodeur au lieu d'épingler l'encodeur sur une ancre figée ; ou re-ancrage
  périodique de l'ancre (toutes les ~30 epochs) pour empêcher l'éloignement
  cumulatif. À arbitrer avant toute relance.

## 7. Reprise en PHASE 3 (24/09, décision utilisateur) — RUN12

À la demande de l'utilisateur (« reprendre en phase 3 »), le training est
relancé depuis ep340 avec le décodeur dégelé :
- `SCHEDULE_MANUALLY_SET=True` + `mode=manual, force_phase=3` (le checkpoint
  ne peut plus restaurer three_phase) ;
- overrides : consistency 2,0 / diversité 1,5 / InfoNCE 0 / **recon légère
  PHASE3_RECON_SCALE=0,05** / plancher 0,80×4 (inerte) ;
- LR vae = 0,05× (le décodeur apprend aussi).

Déroulé phase 3 (ep341+), avec trois redémarrages volontaires de déploiement
de code (aucun crash) :
- ep341 : recon_p3 0,262 → le décodeur réapprend (÷10 à ep342 : 0,024) ;
- **ep350 : probe 18,07 dB** (record absolu, +6,9 vs plafond phase 2) ;
  archivé manuellement (la boucle d'archivage avait été tuée avec le training)
  puis boucle relancée ;
- **ep360 : probe 18,17 dB** + 1re cohérence VAE↔drift : cohere[gap_rms 1,237
  → 1,157, zgen_std 0,918 → 0,870] — le drift s'aligne progressivement sur le
  VAE, la direction attendue ;
- 14:41 et 14:55 : déploiements SONDES étendues (recon_p3 min/max par batch)
  et AUTO-PHASE3 (bascule auto phase 2→3 après 2 sondes < 7 dB — la leçon du
  mur encodée dans le script, commit 644e7d3/01590d4).

## 8. VERDICT : LE MUR EST FRANCHI (25/09 03:40 UTC)

- Training : **run12 phase 3**, ep395/600 complète, mu_std ~0,81, 0 Traceback,
  GPU 100 %.
- **La zone de vérité ep370-380 est TRAVERSÉE** :
  - ep370 = 18,13 dB (l'ancien régime: 7,13 et chute);
  - **ep380 = 17,95 dB** (le point exact de mort des 4 régimes phase 2: 6,2-8,3);
  - **ep390 = 17,83 dB** (après le mur — aucun régime phase 2 n'avait de
    données ici, tous morts avant).
- Précurseurs d'avalanche éteints: mu_ref_mse 0,08-0,10 plat (vs ×5),
  percentiles symétriques, gap_rms ~1,21 stable (VAE et drift racontent la
  même histoire), ch_std 0,81, anchor_dist 77 % (fuite lente normale).
- Conclusion: le mur n'était pas une fatalité mais un problème de DESIGN
  (décodeur gelé). La phase 3 avec recon légère le résout. Records: ep360
  18,17 dB, archivé (la sonde décroît très lentement 18,07→18,17→17,95→17,83
  — bande haute de ~18 dB tenue à travers le mur).
- Livrables locaux : `checkpoints_final/best_probe_ep340.pt` (11,19) ;
  record 18,07 archivé sur la box (`best_probe_ep350.pt`, `best.txt`).
- e2e VHDL : relancé de zéro en Q11.21 (pas 0/20, 2 GHDL CFG, ~23 h/pas) ;
  ancien run archivé `/home/pc/e2e_run_q16_archive`. Attendu corr z ≥ 0,98
  soutenu (vs dérive 0,98→0,86 en 3 pas de l'ancien).
- Budget : ~9,6 $ → ep600 ~3,85 $ requis (marge ×2,5).

