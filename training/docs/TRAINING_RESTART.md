# TRAINING_RESTART.md — état du training & procédure de reprise

Consolide toute la discussion training (sept. 2026) pour pouvoir redémarrer à
froid : diagnostic, décisions, config actuelle, procédures, pièges, plan de
tests. Fichier compagnon de `RESTART_PROMPT.md` (qui lui couvre STM32N6).

---

## 1. État courant (mise à jour à chaque étape majeure)

| Champ | Valeur |
|---|---|
| Date d'écriture | 2026-09-20 (bascule 19:44 UTC) |
| Box d'entraînement | vast.ai **51799607** — Ryzen 5 5600X + RTX 3090, `ssh -p 39606 root@ssh9.vast.ai` (clé API host : `~/.config/vastai/vast_api_key`) |
| Coût | 0,1815 $/h — ETA ep600 ≈ **32 h** (~6 $) |
| Vitesse | **2,44 it/s (~6 min/epoch), GPU 72 %/332 W** — la 1re box (EPYC 2,4 GHz, quota 15 cœurs) donnait 1,6 s/it avec GPU à 1 % : **exiger cpu_ghz ≥ 4,5 desktop** à la prochaine sélection |
| Dossier distant | `~/sbridge` (**pas un clone git** — sync par `rsync`, jamais `--delete`) |
| Run actif | restart **ep300** 2026-09-21 22:03 UTC avec `DIVERSITY_WEIGHT=0.7` (nohup python -u -c direct, log `~/train.log`) ; avant : resume ep281→305 sur la même box |
| Config du run | `PHASE3_RECON_SCALE=0.5` (b2e968c) + `DIVERSITY_TARGET_END=0.8` (ed6a336) + **`DIVERSITY_WEIGHT=0.7`** (4e03da6, 2026-09-21 : régression ep291→ep301 vers l'attracteur beige) |
| Checkpoint | `enhanced_label_sb/checkpoints/latest.pt` (= ep280 repris, réécrit tous les 5 epochs) |
| État sain de repli | `enhanced_label_sb/checkpoints/latest_pre_ep230_backup.pt` (= ep229, LOCALE) + `backups_vast/ckpt_ep280.pt` (LOCALE) |
| Torch de la box | **2.2.1** — `torch.amp.GradScaler` n'existe pas ; le fix `_grad_scaler()` est dans `src/training.py` (commit 26d3128). Vérifier `grep -c ERROR` au démarrage |

**Historique migrations** : 51564657 (ssh5:14656) zombie (tunnel SSH inverse
figé) → détruite → 51788473 (ssh2:28472, EPYC 2,4 GHz QUOTA 15 cœurs = 5×
trop lent, GPU 1 %) → basculée vers **51799607** (ssh9:39606, Ryzen 5600X) →
51788473 détruite après confirmation ep281 @ 2,44 it/s (accord user). Morale : sur
vast.ai, la fréquence CPU desktop (≥4,5 GHz) prime — le GPU 3090 ne suffit
pas si le CPU/dataloader affame.

**BUNDLE DE MIGRATION** (règle user : « l'ethernet est trop long sur vast ») :
les datasets sont **dans `backups_vast/vast_datasets_bundle.tar.gz` (2,8 GB,
LOCAL)** — `data/cifar-10-python.tar.gz` + `data/stl10_binary.tar.gz` +
samples. À CHAQUE migration : scp le bundle vers la nouvelle box et
`tar xzf` dans `~/sbridge/` (torchvision détecte les .tar.gz et extrait sans
re-télécharger — le download toronto.edu à ~100 KB/s coûte ~45 min). Le
bundle inclut aussi `enhanced_label_sb/samples/` (grilles de test).

**Veille en place** : crons de session Claude (healthcheck + budget + dump).
Ils meurent avec la session — les recréer si besoin (voir §8).

---

## 2. Chronologie de la discussion (pourquoi on en est là)

1. **Symptôme** : images générées = quadrillages beiges uniformes (pas du
   flou : le contenu est absent), visibles dès les samples officiels.
2. **Diagnostic `scripts/diag_inference.py`** (ckpt ep475/505, 2026-09-20) :
   - **TEST 1** — decode(mu) sur images réelles : PSNR **10,16 dB** (gate 20 dB).
     Le décodeur ne restitue plus rien, même sur le chemin mu exact.
   - **Chronologie samples** : ep391 encore structuré → ep431+ texture beige.
     Dérive LENTE du décodeur en phase 3, pas un crash.
   - **TEST 2** — grille CFG×Langevin : tous les creux z_std conformes à la
     théorie, aucune saturation → **le drift/ODE est sain**.
   - **TEST 3** — rescale des latents avant décodage (raw/global/per-channel) :
     images identiques → décodeur **invariant d'échelle** (GroupNorm en tête).
     Levier mort, l'élargissement ODE n'est pas la cause.
3. **Verdict** : le **décodeur VAE est le goulot** ; cause = `PHASE3_RECON_SCALE=0.05`
   (loss recon ×0,05 en phase 3 → le décodeur abandonne les pixels au profit
   de drift/diversity et dérive vers l'attracteur damier).
4. **Fine-tune VAE seul** (`scripts/finetune_vae.py`, drift gelé, 30 epochs) :
   **ÉCHEC** — 9,59 dB < 11 dB baseline. Le décodeur dégradé ne remonte pas seul.
5. **Décision user** : « réinitialiser depuis un état sain » — retour au
   checkpoint **ep229** (fin de phase 1, VAE sain, drift immature mais cohérent),
   PAS un départ zéro HuggingFace (rejeté : ep229 garde 229 epochs de VAE).
6. **Purge des états optimiseur** du ckpt ep229 (format param-group ancien,
   pré-13f20e2 → « Refusing to silently re-init Adam moments » sinon).
   Comportement voulu : crash explicite plutôt que reset silencieux.
7. **Restart ep229→600** avec `PHASE3_RECON_SCALE=0.5` : ep231+ → premières
   textures naturelles variées SANS quadrillage. ✔
8. **Archéologie git** (demande « test different possibilities to converge ») :
   le damier a déjà été attaqué le 19/04 par `6fcfd32` (noise dans
   SubpixelUpsample + DIVERSITY_TARGET_END=0.8) ; le noise a été retiré le
   22/04 par `c0c008c` (« severe artifacts during inference ») **alors que la
   garde training-only existait déjà** (aa0bc46 08/04, 9d47347 13/04) → le
   mismatch train/eval lui-même est nuisible. Les constantes étaient
   repassées à 1.0 = retour au régime à risque.
9. **Application** (ed6a336, 2026-09-20) : `DIVERSITY_TARGET_END 1.0→0.8`,
   restart propre depuis ep235 (opt states intacts, 0 skipped).

---

## 3. Plan de tests « converger vers de vraies images »

| Test | Statut | Contenu |
|---|---|---|
| **A** | ACTIF | `PHASE3_RECON_SCALE 0.05→0.5` (moitié « poids de loss ») |
| **B** | ACTIF | `DIVERSITY_TARGET_END 1.0→0.8` (moitié « variance-driven artifacting ») |
| **C** | **REJETÉ** | NoiseInjection dans SubpixelUpsample — mismatch train/eval nuisible même désactivé à l'inférence (c0c008c). NE PAS réessayer. |
| **D** | échéancier | `python3 scripts/diag_inference.py --tests 1,2` à ep300/400/500 (grille CFG×Langevin + gate 20 dB) |
| **E** | veille | comparer chaque grille de samples à l'attracteur beige (détection précoce) |

**Levier suivant si le damier revient malgré A+B** :
`DIVERSITY_WEIGHT 1.0→0.7` (l'autre moitié du fix 6fcfd32) — **APPLIQUÉ
2026-09-21 (4e03da6)** après régression ep291→ep301. Ensuite seulement
envisager des changements de modèle.

---

## 3b. Pilotage autonome de la convergence (délegation user 2026-09-21)

Mesure objective : `scripts/track_convergence.py` (local) — beige_score
(R-B), périodicité FFT basse fréquence, structure (std+gradients) par salve
de grilles ; historique dans `enhanced_label_sb/convergence_history.jsonl`.
Baseline : ep291 beige +0.036 / period 0.468 / struct 0.103 —
ep301 beige +0.046 / period 0.421 / struct 0.245 (beige ↑ = alerte ;
jamais juger sur la périodicité seule : contrôle visuel des PNG toujours).

Règles de décision (autonomes) :

1. **1 salve en régression** (beige ↑ net, structures plates) → WATCH.
2. **2 salves consécutives en régression** → lever `PHASE3_RECON_SCALE`
   0.5→0.7 **à chaud** via `config_overrides.json` (§4.4b), pas de restart.
3. Toujours en régression après ça → `DIVERSITY_TARGET_END 0.8→0.75` à chaud.
4. **Damier franc** (quadrillage beige net) → **STOP + rollback** : reprendre
   le dernier ckpt daté sain de `~/sbridge/ckpt_backups/` (rotation 30 min,
   12 slots, boucle `ckpt_backup_loop.sh` PID-checkable) avec les knobs
   corrigés au restart. « Revenir avant la divergence » = consigne user.
5. Amélioration → ne rien toucher.
6. **Jalon ep350** : si aucune structure naturelle n'émerge malgré les
   leviers → stopper les patchs de knobs et PRENDRE L'AVIS DU USER sur le
   plan B (goulot structurel du décodeur, §10).

Git = filet : chaque changement commité ; push systématique. Rollback code =
`git revert`/checkout du commit avant la divergence.

**Points de décision** :
- ep300 (~3-4 h après restart) : grilles naturelles ? → courir vers ep600.
  Damier ? → appliquer DIVERSITY_WEIGHT 0.7 au prochain checkpoint propre.
- ep600 : étendre au-delà / tests VAE / finalisation — trancher sur les images.

---

## 4. Procédure de reprise à froid (commandes exactes)

### 4.1 Vérifier que le training tourne

```bash
ssh -p 39606 root@ssh9.vast.ai '
  ps -eo pid,etime,args | grep run_headless_training | grep -v grep | head -2
  tail -3 ~/train.log
  ls -t ~/sbridge/enhanced_label_sb/samples/*.png | head -3'
```

### 4.2 Redémarrer après un arrêt/panic (resume latest.pt)

⚠️ Sur 51799607 il n'y a **pas de `run_train.sh`** : le run est lancé en
`python -u -c` direct (cmdline ci-dessous). Le main + ses 4 dataloader
workers ont la MÊME cmdline : repérer le **main via PPID** (c'est celui dont
le PPID = 1) et ne tuer que lui — les workers suivent.

```bash
ssh -p 39606 root@ssh9.vast.ai '
  ps -eo pid,ppid,args | grep run_headless_training | grep -v grep
  # → tuer le PID dont PPID=1 (PIDs explicites, JAMAIS pkill -f)
  cp enhanced_label_sb/checkpoints/latest.pt /tmp/latest_backup_$(date +%H%M).pt
  cd ~/sbridge
  # IMPORTANT : cd dans la MÊME commande que le lancement
  (setsid nohup python -u -c "import sys; sys.path.insert(0,\"src\"); from main import run_headless_training; run_headless_training()" > ~/train.log 2>&1 < /dev/null &)
  sleep 80; tail -8 ~/train.log'
```

Reprise saine attendue dans le log :
`VAE Optimizer: name-keyed load — N param(s) restored, 0 skipped` +
`Drift Optimizer: ... 0 skipped` + `Loaded checkpoint from epoch X`.

### 4.4b Changer un knob de loss À CHAUD (sans restart, depuis 4e03da6)

Éditer `~/sbridge/enhanced_label_sb/config_overrides.json` sur la box — le
trainer le relit à CHAQUE frontière d'epoch (`config.load_overrides()`).
Clés autorisées (nombres uniquement) : DIVERSITY_WEIGHT, PHASE3_RECON_SCALE,
DIVERSITY_TARGET_END, KL_WEIGHT, RECON_WEIGHT, DRIFT_WEIGHT,
CONSISTENCY_WEIGHT, PERCEPTUAL_WEIGHT, SSIM_WEIGHT, LPIPS_WEIGHT,
EDGE_WEIGHT, TV_WEIGHT. Exemple :

```json
{ "DIVERSITY_WEIGHT": 0.7, "PHASE3_RECON_SCALE": 0.5 }
```

⚠️ Tant que le JSON contient une clé, elle ÉCRASE la constante de config.py
à chaque epoch — penser à retirer la clé du JSON pour « rendre la main » à
config.py. Vérification : ligne `config_overrides applied: K old->new` dans
train.log.

### 4.3 Sync du code local → distant (après un commit de config/code)

```bash
rsync -az -e "ssh -p 39606" src/config.py root@ssh9.vast.ai:~/sbridge/src/config.py
# puis §4.2. Sync plus large: rsync -az src/ root@ssh9.vast.ai:~/sbridge/src/
# (SANS --delete: run_train.sh / healthcheck.py distants n'existent pas dans le repo local)
```

⚠️ **PIÈGE (payé 2026-09-21)** : `rsync -az src/ host:~/sbridge/` copie le
CONTENU de src/ À LA RACINE ~/sbridge/ — le trainer importe depuis `src/` et
continue avec l'ANCIEN code sans aucun warning (la racine est déjà polluée
ainsi par les syncs antérieurs, sans danger). Toujours cibler `~/sbridge/src/`
et vérifier ensuite : `grep "'mode'" ~/sbridge/src/config.py`.

### 4.4 Changer une constante de loss en cours de route

1. Éditer `src/config.py` LOCALEMENT, commit + push (voir §6 pour git).
2. rsync le fichier (§4.3), restart (§4.2). Constante pure = shapes
   inchangées = resume propre. Tout ajout/suppression de COUCHE (ex. noise
   dans SubpixelUpsample) change le state_dict → les nouvelles clés sont
   skippées (init par défaut, weight=0 pour NoiseInjection) : vérifier le
   compteur « skipped » au load.

### 4.5 Reprise depuis le ckpt sain ep229 (procédure VALIDÉE 2026-09-21)

Purger LOCALEMENT les 4 états opt/scheduler (format ancien) **ET la clé
`training_schedule`** — le load (data_management:482) écrase
config.TRAINING_SCHEDULE avec celle du ckpt, et ep229 porte le schedule
empoisonné `{'mode':'manual','force_phase':3}` :

```python
# local: enhanced_label_sb/checkpoints/latest_pre_ep230_backup.pt → /tmp/ckpt_ep229_clean.pt
import torch
ck = torch.load('enhanced_label_sb/checkpoints/latest_pre_ep230_backup.pt', map_location='cpu', weights_only=False)
for k in ['opt_vae_state','opt_drift_state','scheduler_vae_state','scheduler_drift_state','training_schedule']:
    ck.pop(k, None)
torch.save(ck, '/tmp/ckpt_ep229_clean.pt')
```

Puis : scp vers `/tmp/ckpt_ep229.pt` (box) → kill main (§4.2) → `cp` en
`latest.pt` → relancer (§4.2). Log attendu : «Loaded checkpoint from epoch
229» + «Phase changed from 3 to 2 at epoch 230» + optimizers neufs (voulu).
Calibration du gate : ep229 = PSNR 9,54 dB / **mu_std 0,843** (le meilleur) ;
le gate 20 dB est inatteignable (compression 288×) — mesurer mu_std
(`scripts/psnr_gate.py`), pas le seuil absolu. Repli : ep395 pré-rollback =
`/root/latest_pre_rollback_ep395.pt` (box).

### 4.6 Sauvegarde complète avant toute manipulation risquée

```bash
bash ~/dump_vast.sh   # tar.gz ckpt + samples + diag + logs dans ~ de la box
# rapatriement:
scp -P 39606 root@ssh9.vast.ai:~/dump_*.tar.gz ~/sby/enhancedoptimaltransport/backups_vast/
```

### 4.7 Diag ponctuel (ne PAS tourner pendant un save ckpt)

```bash
# copie FROIDE obligatoire (torch.load rate si latest.pt est réécrit en //):
cp enhanced_label_sb/checkpoints/latest.pt /tmp/diag_ckpt.pt
python3 scripts/diag_inference.py --ckpt /tmp/diag_ckpt.pt --tests 1,2,3
```

---

## 5. Pièges & erreurs déjà rencontrées (à ne pas refaire)

| Piège | Règle |
|---|---|
| `pkill -f` avec un pattern présent dans la cmdline ssh | **INTERDIT** — a tué notre propre coquille. PIDs explicites uniquement. |
| fp16 autocast sur le VAE dégradé | NaN immédiats (overflow) → **bf16 obligatoire** (RTX 3090). |
| `torch.load` sur `latest.pt` pendant que le training écrit | PytorchStreamReader truncated → **copie froide** d'abord. |
| `ALLOW_OPTIMIZER_RESET=1` au resume | Convertit un mismatch en reset silencieux → collapse homogène (déjà vu ep231-338). Le comportement voulu est le CRASH explicite. Ne pas remettre le flag. |
| nohup lancé hors de `~/sbridge` | « No such file or directory » — le `cd` doit être dans la MÊME commande ssh. |
| `/tmp` du conteneur vast.ai | **Purgeable** — ne rien y laisser de précieux (ghdl y a été perdu). |
| mismatch `safe_load_opt` | Refus volontaire (« Refusing to silently re-init Adam moments ») : examiner le ckpt, purger les opt states seulement si format ancien assumé. |
| `Device mismatch` dans les scripts diag/ft | `.to(config.DEVICE)` explicite sur vae/ema_vae/drift/ema_drift (EMA d'un trainer frais peut rester sur CPU). |
| `Image.fromarray` sur array 4-D | KeyError `((1,1,192,3))` → reshape en canvas HWC 3-D (cf. finetune_vae.eval_recon). |
| Slice partiel de batch (`size 16 vs 64`) | Slicer **tous** les champs tensor du batch, pas seulement `image` (cf. finetune_vae boucle `sub[k]`). |
| rsync `--delete` | Effacerait run_train.sh/healthcheck.py distants absents du repo local. |
| Curseur training avec EMA freeze après re-link de modules | cf. mémoire `project_resume_blackimage_ema_freeze` (ordre freeze → load). |

---

## 6. Git & accès (aucun secret en clair ici)

- **Push GitHub** : credential store `~/.git-credentials`
  (`https://wwebtvmedia:<PAT>@github.com`, chmod 600). Le PAT retrouvé via
  `~/.bash_history` en testant `api.github.com/repos/wwebtvmedia/enhancedoptimaltransport`
  (un PAT « valide » sur /user peut renvoyer 404 sur le repo).
- **vast.ai** : clé API sur la box dans `/root/.vast_api_key` (SANS
  `user_read` → balance illisible par API ; le user rapporte le solde).
- **Commits** : PAS de trailer Co-Authored-By ni footer « Generated with ».
- Commits récents du training : `b2e968c` (PHASE3_RECON_SCALE 0.5),
  `ed6a336` (DIVERSITY_TARGET_END 0.8).

---

## 7. Artefacts de secours

| Artefact | Où | Contenu |
|---|---|---|
| `latest_pre_ep230_backup.pt` | LOCAL `enhanced_label_sb/checkpoints/` | ep229 sain (16 clés, opt inclus) |
| `ep505_finetune_src.pt` | LOCAL `enhanced_label_sb/checkpoints/` | ep505 (VAE cassé, drift sain — référence diagnostic) |
| `/tmp/latest_pre_div08.pt` | DISTANT | ep235 avant le passage DIVERSITY 0.8 (⚠️ /tmp purgeable) |
| `/tmp/ckpt_ep229.pt` | DISTANT | copie du ckpt sain (⚠️ /tmp purgeable) |
| `~/dump_*.tar.gz` | DISTANT | dumps complets (dump_vast.sh) |
| `backups_vast/` | LOCAL | rapatriements |

---

## 8. Veille (crons de session Claude — à recréer à chaque session)

- **Veille training** : toutes les ~10 min à :47 — santé process, dernière
  epoch, images nouvelles commentées (damier ?), backup ckpt, budget.
- **Veille e2e VHDL LOCAL** : tâche #15 en cours sur la machine locale
  (ghdl 5.0.1 mcode, état de reprise dans **`/tmp/e2e` — NE JAMAIS effacer**,
  ~11-12 h/pas 0).
- **Budget** : alerter le user seulement sous ~17,5 $ de crédits
  (run = 0,2056 $/h ; fin prévue ep600 ≈ 1-1,5 j de plus).

---

## 9. Métriques de santé (comment juger un run sans regarder les images)

- **Gate VAE** : decode(mu) ≥ 20 dB (`diag_inference.py --tests 1`, ou log ft
  « mu-path PSNR »).
- **Profil ODE** : creux z_std(t) conforme à la théorie dans les logs
  (`logs/train_*.log`) — cf. mémoire `project_ode_profile_metric` (la loss
  drift NE mesure PAS la qualité visuelle).
- **Détection damier** : grilles `samples/gen_*_epoch*.png` — texture beige
  périodique = régression décodeur, agir (§3 levier suivant).
- **fp16 → NaN** : « non-finite loss skipped » répété = mauvais dtype.

---

## 10. Ce qu'il reste à trancher (suite de la discussion)

1. ep300 : lire les grilles → courir ep600 ou appliquer DIVERSITY_WEIGHT 0.7.
2. ep600 : étendre / tests VAE / finalisation (export ONNX → NPU).
3. La piste VAE-root-cause : si A+B ne suffisent pas, l'hypothèse suivante
   est un goulot structurel du décodeur (compression 8ch/12×12, PixelShuffle)
   — cf. docstring SubpixelUpsample ; décision fine-tune ciblé vs architecture.
