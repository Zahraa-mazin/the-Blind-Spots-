# %% [markdown]
# # Probing the blind spots of adapted foundation models in diabetic retinopathy grading
# **Final protocol notebook.** Run all cells top to bottom on a Colab T4 (Runtime > Change runtime type > T4 GPU).
# Every training run is saved to Drive as soon as it finishes, so if the session drops, just run all cells again:
# finished runs are skipped. All statistics are computed in the last cells from the saved predictions.
#
# ## Before you run
# 1. **APTOS:** on kaggle.com open `aptos2019-blindness-detection`, press *Late Submission* and accept the rules.
#    Cell 3 asks for a Kaggle API token (paste it into the hidden box) and downloads ~10 GB inside Colab.
#    If `aptos_224.npz` already exists on Drive (from the earlier notebook) nothing is downloaded.
# 2. **IDRiD:** put `B. Disease Grading.zip` from IEEE DataPort in Drive as `MyDrive/dr_imbalance/idrid_grading.zip`
#    (not needed if `idrid_224.npz` already exists there).
#
# ## Research questions and pre-specified hypotheses
# Setting: a self-supervised vision foundation model (DINOv2 ViT-S/14) is adapted to 5-grade DR grading on a
# class-imbalanced training set (APTOS 2019) and evaluated in-domain (held-out APTOS) and on an external dataset
# (IDRiD, never used for training, model selection or tuning).
#
# - **H1 (blind spot).** With standard cross-entropy, adapted models detect severe DR (grades 3-4) much less
#   often than overall accuracy suggests, and this persists on the external dataset.
# - **H2 (remedies and adaptation mode).** Imbalance remedies raise severe-case sensitivity, and the size of the
#   gain depends on the adaptation mode (linear probe, LoRA, full fine-tuning); tested as a difference in gains.
# - **H3 (free remedy).** Post-hoc logit adjustment (tau = 1, no retraining) reaches severe-case sensitivity
#   comparable to training-time remedies.
# - **H4 (ranking vs threshold).** Gains in sensitivity come with a loss of specificity; if AUC is unchanged the
#   remedy moves the operating point instead of improving the model.
# - **H5 (transfer of tuning).** A tau tuned on in-domain validation data does not transfer to a dataset with a
#   different class prevalence (IDRiD has about 30% severe cases against about 13% in APTOS training data).
#
# ## Design
# - **Adaptation (3):** linear probe on frozen features, LoRA (rank 8 on the attention qkv projections), full fine-tuning.
# - **Remedies (4 training-time + 2 post-hoc):** cross-entropy (`ce`), class-weighted CE (`weighted`), focal loss
#   (`focal`), balanced softmax (`balanced_softmax`); post-hoc logit adjustment on the `ce` models with tau = 1
#   (`ce+posthoc(tau=1)`) and with tau tuned on APTOS validation macro-F1 (`ce+posthoc(val-tuned)`).
# - **All 12 training combinations are fully crossed**, 3 seeds each; hyper-parameters are identical across remedies
#   (no per-remedy tuning); the checkpoint with the best validation macro-F1 is kept in every run.
# - **Split:** near-duplicate APTOS images (cosine similarity of frozen features > 0.99) are grouped and never
#   separated across train/validation/test (stratified group split, about 70/10/20).
# - **Primary endpoints:** severe-case sensitivity and specificity (grades 3-4 versus 0-2, default argmax rule) and
#   AUC for severe versus not severe; **secondary:** macro-F1, quadratic weighted kappa, referable-DR (grades >= 2)
#   sensitivity/specificity/AUC, lowest per-grade recall, ECE. PPV is deliberately not a headline metric because it
#   depends on class prevalence, which differs between the two datasets.
# - **Statistics:** 95% confidence intervals by bootstrap over test images (2,000 resamples, the same resamples for
#   every method so comparisons are paired); differences to `ce` and differences of differences between adaptation
#   modes use the same resamples. Seed standard deviations are reported separately. Comparisons are exploratory and
#   unadjusted for multiplicity.
#
# ## Limitations to state in the paper
# One backbone (ViT-S/14 DINOv2), 224-pixel inputs (fine lesions are partly lost), one external dataset
# (IDRiD; both datasets come from India), three seeds, no hyper-parameter tuning, prevalence shift between datasets,
# and the protocol was refined after a pilot run on a different split (the pilot results are not reused).

# %% 0. Install
# !pip -q install timm tabulate

# %% 1. Configuration
import os, glob, math, json, time, random, zipfile, hashlib, subprocess, shutil, re, warnings, logging
import numpy as np, pandas as pd

warnings.filterwarnings('ignore', message='.*lr_scheduler.step.*')
logging.getLogger('huggingface_hub').setLevel(logging.ERROR)

SMOKE = os.environ.get('DR_SMOKE') == '1'          # developer smoke test only; leave unset on Colab
try:
    from google.colab import drive
    drive.mount('/content/drive')
    WORK = '/content/drive/MyDrive/dr_imbalance'
except Exception:
    WORK = os.environ.get('DR_WORK', './dr_imbalance_work')
RAW = '/content' if os.path.isdir('/content') else f'{WORK}/raw'
OUT = f'{WORK}/final_smoke' if SMOKE else f'{WORK}/final'
LOGIT_DIR, FIG_DIR, TAB_DIR = f'{OUT}/logits', f'{OUT}/figures', f'{OUT}/tables'
for d in (WORK, RAW, OUT, LOGIT_DIR, FIG_DIR, TAB_DIR):
    os.makedirs(d, exist_ok=True)
APTOS_DIR, IDRID_DIR = f'{RAW}/aptos', f'{RAW}/idrid'
IDRID_ZIP = f'{WORK}/idrid_grading.zip'

IMG = 56 if SMOKE else 224                          # DINOv2 patch size 14
C = 5
CFG = dict(model='vit_small_patch14_dinov2.lvd142m', img=IMG, seeds=[0, 1] if SMOKE else [0, 1, 2],
           lora_r=8, lora_alpha=16, lora_epochs=1 if SMOKE else 10, full_epochs=1 if SMOKE else 8, bs=64,
           lr_head=1e-3, lr_lora=3e-4, lr_full=2e-5, wd=0.01,
           lp_steps=100 if SMOKE else 1500, lp_lr=1e-3, lp_eval_every=50 if SMOKE else 100,
           focal_gamma=2.0, split_seed=42, dup_cos_thr=0.99)
N_BOOT = 200 if SMOKE else 2000
ADAPTS = ['linear', 'lora', 'full']
REMEDIES = ['ce', 'weighted', 'focal', 'balanced_softmax']
POSTHOC = ['ce+posthoc(tau=1)', 'ce+posthoc(val-tuned)']
METHODS = REMEDIES + POSTHOC
CFG_HASH = hashlib.md5(json.dumps({k: v for k, v in CFG.items() if k != 'seeds'}, sort_keys=True).encode()).hexdigest()[:8]
print('work dir:', WORK, '| outputs:', OUT, '| config hash:', CFG_HASH, '| smoke:', SMOKE)

# %% 2. Metrics and statistics engine (pure numpy)  <<ENGINE-START>>
GRID_TAU = np.arange(0.0, 2.01, 0.25)

def lse(z, axis=1):
    m = z.max(axis, keepdims=True)
    return (m + np.log(np.exp(z - m).sum(axis, keepdims=True))).squeeze(axis)

def softmax_np(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)

def score_ge(z, k):
    """Log-odds that the grade is >= k (k=3 severe, k=2 referable)."""
    return lse(z[:, k:]) - lse(z[:, :k])

def adjust(z, log_prior, tau):
    """Post-hoc logit adjustment: f_c(x) - tau * log pi_c."""
    return z - tau * log_prior[None, :]

def conf_metrics(conf):
    """conf (..., C, C), rows = true grade, columns = predicted grade -> dict of arrays with shape (...)."""
    C_ = conf.shape[-1]
    tp = np.diagonal(conf, axis1=-2, axis2=-1)
    rs, cs, N = conf.sum(-1), conf.sum(-2), conf.sum((-2, -1))
    den = rs + cs
    f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0)
    rec = np.where(rs > 0, tp / np.maximum(rs, 1e-12), 0.0)
    ii = np.arange(C_)
    Wq = ((ii[:, None] - ii[None, :]) ** 2) / (C_ - 1) ** 2
    E = rs[..., :, None] * cs[..., None, :] / np.maximum(N[..., None, None], 1e-12)
    qwk = 1 - (Wq * conf).sum((-2, -1)) / np.maximum((Wq * E).sum((-2, -1)), 1e-12)
    out = {'acc': tp.sum(-1) / np.maximum(N, 1e-12), 'macro_f1': f1.mean(-1), 'qwk': qwk,
           'min_recall': np.where(rs > 0, rec, np.inf).min(-1)}
    for g in range(C_):
        out[f'recall_g{g}'] = rec[..., g]
    for name, k in (('severe', 3), ('ref', 2)):
        out[f'sens_{name}'] = conf[..., k:, k:].sum((-2, -1)) / np.maximum(conf[..., k:, :].sum((-2, -1)), 1e-12)
        out[f'spec_{name}'] = conf[..., :k, :k].sum((-2, -1)) / np.maximum(conf[..., :k, :].sum((-2, -1)), 1e-12)
    return out

def onehot_pairs(y, preds, C_=5):
    n = len(y)
    Z = np.zeros((len(preds), n, C_ * C_), np.float32)
    for s, p in enumerate(preds):
        Z[s, np.arange(n), y * C_ + p] = 1.0
    return Z

def auc_pair_matrix(score, ypos):
    sp, sn = score[ypos], score[~ypos]
    return ((sp[:, None] > sn[None, :]) + 0.5 * (sp[:, None] == sn[None, :])).astype(np.float32)

def auc_boot(M, ypos, W):
    """AUC for each bootstrap replicate; W (B, n) holds how often each image was drawn."""
    Wp, Wn = W[:, ypos], W[:, ~ypos]
    return ((Wp @ M) * Wn).sum(1) / np.maximum(Wp.sum(1) * Wn.sum(1), 1e-12)

def metrics_for(Ls, y, W, C_=5):
    """Ls: list over seeds of (n, C) logits. Returns dict metric -> array (n_seeds, B)."""
    W = np.asarray(W, np.float32)
    Z = onehot_pairs(y, [L.argmax(1) for L in Ls], C_)
    conf = np.einsum('bn,snk->sbk', W, Z, optimize=True).reshape(len(Ls), len(W), C_, C_)
    out = conf_metrics(conf)
    for name, k in (('severe', 3), ('ref', 2)):
        yp = y >= k
        out[f'auc_{name}'] = np.stack([auc_boot(auc_pair_matrix(score_ge(L, k), yp), yp, W) for L in Ls])
    return out

def make_boot_weights(n, B, seed):
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(B)]).astype(np.float32)

def summarize(Ls, y, W):
    """Point estimates (mean/sd over seeds) and bootstrap CI of the seed-mean; also returns bootstrap vectors."""
    pt = metrics_for(Ls, y, np.ones((1, len(y)), np.float32))
    bs = metrics_for(Ls, y, W)
    S = len(Ls)
    rows, boot = {}, {}
    for k in pt:
        v, b = pt[k][:, 0], bs[k].mean(0)
        rows[k] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)) if S > 1 else float('nan'),
                       lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)))
        boot[k] = b
    return rows, boot

def diff_ci(m1, b1, m0, b0):
    d = b1 - b0
    return float(m1 - m0), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))

def ece_np(z, y, bins=15):
    p = softmax_np(z)
    conf, pred = p.max(1), p.argmax(1)
    acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)

def macro_f1_np(y, pred, C_=5):
    conf = np.zeros((C_, C_))
    np.add.at(conf, (y, pred), 1)
    return float(conf_metrics(conf[None, None])['macro_f1'][0, 0])

def tune_tau(val_logits, yv, log_prior):
    best_t, best = 0.0, -1.0
    for t in GRID_TAU:
        f = macro_f1_np(yv, adjust(val_logits, log_prior, t).argmax(1))
        if f > best + 1e-12:
            best, best_t = f, float(t)
    return best_t
# <<ENGINE-END>>

# %% 3. Data: download APTOS (skipped if cached) and build the 224-pixel caches
import cv2
from concurrent.futures import ThreadPoolExecutor

if not os.path.exists(f'{WORK}/aptos_{IMG}.npz') and not os.path.exists(f'{APTOS_DIR}/train.csv'):
    subprocess.run(['pip', '-q', 'install', '-U', 'kaggle'], check=True)     # new-style tokens need a recent CLI
    kdir = os.path.expanduser('~/.kaggle')
    if not os.environ.get('KAGGLE_API_TOKEN') and not os.path.exists(f'{kdir}/kaggle.json'):
        import getpass
        tok = getpass.getpass('Paste your Kaggle API token (hidden). Leave empty to upload kaggle.json: ').strip()
        if tok:
            os.environ['KAGGLE_API_TOKEN'] = tok                              # lives only in this session
        else:
            from google.colab import files
            files.upload()
            os.makedirs(kdir, exist_ok=True)
            shutil.move('kaggle.json', f'{kdir}/kaggle.json')
            os.chmod(f'{kdir}/kaggle.json', 0o600)
    os.makedirs(f'{RAW}/aptos_raw', exist_ok=True)
    subprocess.run(['kaggle', 'competitions', 'download', '-c', 'aptos2019-blindness-detection',
                    '-p', f'{RAW}/aptos_raw'], check=True)
    zf = glob.glob(f'{RAW}/aptos_raw/*.zip')[0]
    subprocess.run(['unzip', '-q', '-o', zf, 'train.csv', 'train_images/*', '-d', APTOS_DIR], check=True)
    os.remove(zf)

def unzip_once(zpath, dst):
    if not os.path.isdir(dst) or not os.listdir(dst):
        os.makedirs(dst, exist_ok=True)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(dst)

def index_files(root, exts):
    d = {}
    for dp, _, fs in os.walk(root):
        for f in fs:
            if f.lower().endswith(exts):
                d[os.path.splitext(f)[0]] = os.path.join(dp, f)
    return d

def load_img(path, size=IMG):
    im = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    ys, xs = np.where(im.max(2) > 15)                 # crop the black border around the retina
    if len(ys) > 100:
        im = im[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = im.shape[:2]
    s = max(h, w)
    canvas = np.zeros((s, s, 3), np.uint8)
    canvas[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = im
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)

def build_cache(name, paths, labels):
    f = f'{WORK}/{name}_{IMG}.npz'
    if os.path.exists(f):
        z = np.load(f)
        return z['x'], z['y']
    with ThreadPoolExecutor(4) as ex:
        x = np.stack(list(ex.map(load_img, paths)))
    y = np.asarray(labels, dtype=np.int64)
    np.savez(f, x=x, y=y)
    return x, y

def load_aptos():
    if os.path.exists(f'{WORK}/aptos_{IMG}.npz'):
        return build_cache('aptos', None, None)
    df_a = pd.read_csv(glob.glob(f'{APTOS_DIR}/**/train.csv', recursive=True)[0])
    pngs = index_files(APTOS_DIR, ('.png', '.jpg', '.jpeg'))
    df_a = df_a[df_a['id_code'].isin(pngs)]
    return build_cache('aptos', [pngs[i] for i in df_a['id_code']], df_a['diagnosis'])

def load_idrid():
    """All 516 graded IDRiD images are used as an external test set only."""
    if os.path.exists(f'{WORK}/idrid_{IMG}.npz'):
        return build_cache('idrid', None, None)
    unzip_once(IDRID_ZIP, IDRID_DIR)
    jpgs = index_files(IDRID_DIR, ('.jpg', '.jpeg', '.png'))
    lab = []
    for f in glob.glob(f'{IDRID_DIR}/**/*.csv', recursive=True):
        if 'label' in os.path.basename(f).lower():
            d = pd.read_csv(f)
            d = d.loc[:, ~d.columns.str.contains('Unnamed')]
            gcol = [c for c in d.columns if 'grade' in c.lower() and 'retino' in c.lower()][0]
            lab.append(pd.DataFrame({'name': d.iloc[:, 0].astype(str).str.strip(), 'grade': d[gcol]}))
    df_i = pd.concat(lab).dropna()
    df_i = df_i[df_i['name'].isin(jpgs)]
    return build_cache('idrid', [jpgs[n] for n in df_i['name']], df_i['grade'])

XA, yA = load_aptos()
XI, yI = load_idrid()
assert sorted(set(yA.tolist())) == list(range(C)) and sorted(set(yI.tolist())) == list(range(C)), 'all five grades must be present'
print('APTOS', XA.shape, np.bincount(yA, minlength=C), '| IDRiD', XI.shape, np.bincount(yI, minlength=C))

# %% 4. Model, frozen features, duplicate groups and leakage-free split
import matplotlib
if SMOKE:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch, torch.nn as nn, torch.nn.functional as F, timm
from torch.optim import AdamW
from sklearn.model_selection import StratifiedGroupKFold

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
if not SMOKE:
    assert dev == 'cuda', 'Enable the T4 GPU: Runtime > Change runtime type'
AMP = dev == 'cuda'
print('torch', torch.__version__, '| timm', timm.__version__, '| device', dev,
      '|', torch.cuda.get_device_name(0) if AMP else 'cpu')
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
XA_g, XI_g = torch.from_numpy(XA).to(dev), torch.from_numpy(XI).to(dev)
yA_g = torch.from_numpy(yA).to(dev)

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if AMP:
        torch.cuda.manual_seed_all(s)

def to_input(xb, train=False):
    x = xb.permute(0, 3, 1, 2).float() / 255.0
    if train:
        B = x.shape[0]
        for dim in (3, 2):
            f = torch.rand(B, device=dev) < 0.5
            x = torch.where(f.view(-1, 1, 1, 1), x.flip(dim), x)
        x = torch.rot90(x, int(torch.randint(0, 4, (1,))), (2, 3))
        x = (x * (1 + 0.4 * (torch.rand(B, 1, 1, 1, device=dev) - 0.5))).clamp(0, 1)
    return (x - MEAN) / STD

@torch.no_grad()
def get_logits(fn, X, bs=128):
    out = []
    for i in range(0, len(X), bs):
        with torch.autocast(device_type=dev, dtype=torch.float16, enabled=AMP):
            out.append(fn(to_input(X[i:i + bs])).float().cpu())
    return torch.cat(out).numpy()

bb0 = timm.create_model(CFG['model'], pretrained=not SMOKE, num_classes=0, img_size=IMG).to(dev).eval()
FA = torch.from_numpy(get_logits(bb0, XA_g)).to(dev)         # frozen features of all APTOS images
FI = torch.from_numpy(get_logits(bb0, XI_g)).to(dev)
del bb0
if AMP:
    torch.cuda.empty_cache()

# --- near-duplicate groups (label-free, computed before the split)
Zc = (FA - FA.mean(0, keepdim=True)) / (FA.std(0, keepdim=True) + 1e-6)
Zn = F.normalize(Zc, dim=1)
Sim = Zn @ Zn.T
Sim.fill_diagonal_(-1.0)
pi, pj = torch.where(Sim > CFG['dup_cos_thr'])
pi, pj = pi.cpu().numpy(), pj.cpu().numpy()
keep = pi < pj
pi, pj = pi[keep], pj[keep]
pair_sim = Sim[torch.from_numpy(pi).to(dev), torch.from_numpy(pj).to(dev)].cpu().numpy() if len(pi) else np.array([])
parent = np.arange(len(yA))
def find(a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a
for a, b in zip(pi, pj):
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[rb] = ra
_, groups = np.unique(np.array([find(i) for i in range(len(yA))]), return_inverse=True)
gsize = np.bincount(groups)
in_dup = gsize[groups] > 1
n_label_conflict = int(sum(len(set(yA[groups == g].tolist())) > 1 for g in np.where(gsize > 1)[0]))
dup_stats = dict(pairs=int(len(pi)), groups_with_duplicates=int((gsize > 1).sum()), images_in_duplicate_groups=int(in_dup.sum()),
                 largest_group=int(gsize.max()), groups_with_conflicting_labels=n_label_conflict, threshold=CFG['dup_cos_thr'])
print('near-duplicate groups:', dup_stats)
if gsize.max() > 50:
    print('WARNING: a very large duplicate group suggests chaining; check the similarity threshold.')
json.dump(dup_stats, open(f'{TAB_DIR}/near_duplicates.json', 'w'), indent=1)
if len(pi):
    top = np.argsort(-pair_sim)[:6]
    fig, axes = plt.subplots(2, len(top), figsize=(2.2 * len(top), 4.6))
    axes = np.array(axes).reshape(2, len(top))
    for c, t in enumerate(top):
        for r, idx_ in enumerate((pi[t], pj[t])):
            axes[r, c].imshow(XA[idx_]); axes[r, c].axis('off')
            axes[r, c].set_title(f'grade {yA[idx_]}' + (f'  cos {pair_sim[t]:.3f}' if r == 0 else ''), fontsize=8)
    plt.tight_layout(); plt.savefig(f'{FIG_DIR}/figS1_near_duplicate_pairs.png', dpi=200); plt.show()

# --- stratified group split, about 70/10/20; groups never straddle splits
K, TE_F, VA_F = (5, (0,), (1,)) if SMOKE else (10, (0, 1), (2,))
fold = np.empty(len(yA), int)
for k, (_, idx_) in enumerate(StratifiedGroupKFold(n_splits=K, shuffle=True, random_state=CFG['split_seed'])
                              .split(np.zeros(len(yA)), yA, groups)):
    fold[idx_] = k
te = np.where(np.isin(fold, TE_F))[0]; va = np.where(np.isin(fold, VA_F))[0]
tr = np.where(~np.isin(fold, TE_F + VA_F))[0]
assert not (set(groups[tr]) & set(groups[va])) and not (set(groups[tr]) & set(groups[te])) and not (set(groups[va]) & set(groups[te]))
SPLIT_HASH = hashlib.md5(np.concatenate([tr, va, te]).tobytes()).hexdigest()[:8]
RUN_TAG = f'{CFG_HASH}-{SPLIT_HASH}'
np.savez(f'{OUT}/split_idx.npz', tr=tr, va=va, te=te)
cnt = np.bincount(yA[tr], minlength=C).astype(np.float64)
prior = cnt / cnt.sum(); log_prior = np.log(prior)
split_table = pd.DataFrame({'train': cnt.astype(int), 'val': np.bincount(yA[va], minlength=C),
                            'test': np.bincount(yA[te], minlength=C), 'idrid_external': np.bincount(yI, minlength=C)},
                           index=[f'grade {c}' for c in range(C)])
split_table.loc['severe share (3-4)'] = [f'{split_table[c].iloc[3:5].sum() / split_table[c].iloc[:5].sum():.1%}' for c in split_table.columns]
print(split_table); print('run tag:', RUN_TAG)
split_table.to_csv(f'{TAB_DIR}/table1_class_distribution.csv')

tr_t, va_t, te_t = (torch.from_numpy(a).to(dev) for a in (tr, va, te))
cls_w = torch.tensor(cnt.sum() / (C * cnt), dtype=torch.float32, device=dev)
logp_g = torch.tensor(log_prior, dtype=torch.float32, device=dev)
mu_f, sd_f = FA[tr_t].mean(0, keepdim=True), FA[tr_t].std(0, keepdim=True) + 1e-6
FA_s, FI_s = (FA - mu_f) / sd_f, (FI - mu_f) / sd_f           # linear-probe features, train statistics only

# %% 5. Training: linear probe, LoRA, full fine-tuning (every run is saved; finished runs are skipped)
class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha, p=0.1):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.drop = nn.Dropout(p)
    def forward(self, x):
        return self.base(x) + (self.drop(x) @ self.A.T @ self.B.T) * self.scale

class Net(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.backbone = timm.create_model(CFG['model'], pretrained=not SMOKE, num_classes=0, img_size=IMG)
        if mode == 'lora':
            for p in self.backbone.parameters():
                p.requires_grad = False
            for blk in self.backbone.blocks:
                blk.attn.qkv = LoRALinear(blk.attn.qkv, CFG['lora_r'], CFG['lora_alpha'])
        self.head = nn.Linear(self.backbone.num_features, C)
    def forward(self, x):
        return self.head(self.backbone(x))

def make_loss(remedy):
    def f(logits, y):
        if remedy == 'ce':
            return F.cross_entropy(logits, y)
        if remedy == 'weighted':
            return F.cross_entropy(logits, y, weight=cls_w)
        if remedy == 'focal':
            ce = F.cross_entropy(logits, y, reduction='none')
            return (((1 - torch.exp(-ce)) ** CFG['focal_gamma']) * ce).mean()
        if remedy == 'balanced_softmax':           # training-time logit adjustment; inference uses the raw logits
            return F.cross_entropy(logits + logp_g, y)
        raise ValueError(remedy)
    return f

def run_path(adapt, remedy, seed):
    return f'{LOGIT_DIR}/{adapt}_{remedy}_s{seed}.npz'

def is_done(path):
    try:
        return os.path.exists(path) and str(np.load(path)['tag']) == RUN_TAG
    except Exception:
        return False

def run_linear(remedy, seed):
    seed_all(seed)
    head = nn.Linear(FA_s.shape[1], C).to(dev)
    opt = AdamW(head.parameters(), lr=CFG['lp_lr'], weight_decay=1e-4)
    steps = CFG['lp_steps']
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    loss_fn = make_loss(remedy)
    best_f1, best_sd = -1.0, None
    for t in range(steps):
        j = tr_t[torch.randint(0, len(tr_t), (256,), device=dev)]
        loss = loss_fn(head(FA_s[j]), yA_g[j])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if (t + 1) % CFG['lp_eval_every'] == 0:
            with torch.no_grad():
                f1 = macro_f1_np(yA[va], head(FA_s[va_t]).argmax(1).cpu().numpy())
            if f1 > best_f1:
                best_f1, best_sd = f1, {k: v.clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_sd)
    with torch.no_grad():
        return tuple(head(X).cpu().numpy() for X in (FA_s[va_t], FA_s[te_t], FI_s))

def run_finetune(mode, remedy, seed):
    seed_all(seed)
    net = Net(mode).to(dev)
    epochs = CFG['lora_epochs'] if mode == 'lora' else CFG['full_epochs']
    bb_params = [p for p in net.backbone.parameters() if p.requires_grad]
    opt = AdamW([{'params': net.head.parameters(), 'lr': CFG['lr_head']},
                 {'params': bb_params, 'lr': CFG['lr_lora'] if mode == 'lora' else CFG['lr_full']}],
                weight_decay=CFG['wd'])
    n_tr, bs = len(tr), CFG['bs']
    steps_ep = math.ceil(n_tr / bs); total = epochs * steps_ep
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: min(1.0, (t + 1) / steps_ep) * 0.5 * (1 + math.cos(math.pi * min(t, total) / total)))
    scaler = torch.amp.GradScaler(dev, enabled=AMP)
    loss_fn = make_loss(remedy)
    best_f1, best_state = -1.0, None
    for ep in range(epochs):
        net.train()
        perm = tr_t[torch.randperm(n_tr, device=dev)]
        for i in range(0, n_tr, bs):
            j = perm[i:i + bs]
            with torch.autocast(device_type=dev, dtype=torch.float16, enabled=AMP):
                loss = loss_fn(net(to_input(XA_g[j], train=True)).float(), yA_g[j])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        net.eval()
        f1 = macro_f1_np(yA[va], get_logits(net, XA_g[va_t]).argmax(1))
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()
                          if mode == 'full' or k.split('.')[-1] in ('A', 'B') or k.startswith('head')}
    net.load_state_dict(best_state, strict=False)
    net.eval()
    out = (get_logits(net, XA_g[va_t]), get_logits(net, XA_g[te_t]), get_logits(net, XI_g))
    del net, opt
    if AMP:
        torch.cuda.empty_cache()
    return out

PLAN = [('linear', r, s) for s in CFG['seeds'] for r in REMEDIES] + \
       [(a, r, s) for s in CFG['seeds'] for a in ('lora', 'full') for r in REMEDIES]
t_start = time.time()
for adapt, remedy, seed in PLAN:
    p = run_path(adapt, remedy, seed)
    if is_done(p):
        continue
    t0 = time.time()
    lv, lt, li = run_linear(remedy, seed) if adapt == 'linear' else run_finetune(adapt, remedy, seed)
    np.savez_compressed(p, val=lv, test=lt, idrid=li, tag=np.array(RUN_TAG))
    n_done = sum(is_done(run_path(*x)) for x in PLAN)
    print(f'{adapt:6s} {remedy:17s} seed {seed}  {time.time() - t0:5.0f}s   [{n_done}/{len(PLAN)} runs done]')
print(f'training finished: {sum(is_done(run_path(*x)) for x in PLAN)}/{len(PLAN)} runs, {(time.time() - t_start) / 60:.1f} min this session')

# %% 6. Load predictions, compute estimates (point, seed SD, bootstrap CI, paired differences)
yv, yt = yA[va], yA[te]
LOG, TAUS, missing = {}, {}, []
for adapt in ADAPTS:
    for r in REMEDIES:
        D = {'val': [], 'test': [], 'idrid': []}
        for s in CFG['seeds']:
            p = run_path(adapt, r, s)
            if is_done(p):
                z = np.load(p)
                for k in D:
                    D[k].append(z[k])
            else:
                missing.append(f'{adapt}/{r}/seed{s}')
        if D['val']:
            LOG[(adapt, r)] = D
    if (adapt, 'ce') in LOG:
        ce = LOG[(adapt, 'ce')]
        LOG[(adapt, 'ce+posthoc(tau=1)')] = {k: [adjust(z, log_prior, 1.0) for z in ce[k]] for k in ce}
        TAUS[adapt] = [tune_tau(zv, yv, log_prior) for zv in ce['val']]
        LOG[(adapt, 'ce+posthoc(val-tuned)')] = {k: [adjust(z, log_prior, t) for z, t in zip(ce[k], TAUS[adapt])] for k in ce}
if missing:
    print('WARNING: missing runs (analysis uses the seeds that exist):', missing)

DS = {'aptos_test': (yt, 'test', 11), 'idrid': (yI, 'idrid', 12)}
BW = {ds: make_boot_weights(len(y), N_BOOT, sd) for ds, (y, _, sd) in DS.items()}
RES, ECE = {}, {}
for ds, (y, key, _) in DS.items():
    for (adapt, method), D in LOG.items():
        rows, boot = summarize(D[key], y, BW[ds])
        RES[(ds, adapt, method)] = (rows, boot, len(D[key]))
        ECE[(ds, adapt, method)] = float(np.mean([ece_np(z, y) for z in D[key]]))
print('estimates computed for', len(RES), 'dataset/adaptation/method cells; bootstrap resamples:', N_BOOT)

PRIMARY = ['sens_severe', 'spec_severe', 'auc_severe']
SECONDARY = ['acc', 'macro_f1', 'qwk', 'sens_ref', 'spec_ref', 'auc_ref', 'min_recall']
ORDER = [(a, m) for a in ADAPTS for m in METHODS if (a, m) in LOG]
f3 = lambda r: f"{r['mean']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]"

# %% 7. Tables
long_rows = []
for (ds, adapt, method), (rows, _, S) in RES.items():
    for k, r in rows.items():
        long_rows.append(dict(dataset=ds, adapt=adapt, method=method, metric=k, n_seeds=S, **r))
    long_rows.append(dict(dataset=ds, adapt=adapt, method=method, metric='ece', n_seeds=S,
                          mean=ECE[(ds, adapt, method)], sd=np.nan, lo=np.nan, hi=np.nan))
pd.DataFrame(long_rows).to_csv(f'{TAB_DIR}/all_estimates_long.csv', index=False)

def main_table(ds):
    recs = []
    for adapt, m in ORDER:
        rows = RES[(ds, adapt, m)][0]
        d = {'adaptation': adapt, 'method': m}
        d.update({k: f3(rows[k]) for k in PRIMARY + ['macro_f1', 'qwk', 'sens_ref', 'spec_ref', 'auc_ref', 'min_recall']})
        d['acc'] = f"{rows['acc']['mean']:.3f}"
        d['ece'] = f"{ECE[(ds, adapt, m)]:.3f}"
        recs.append(d)
    return pd.DataFrame(recs).set_index(['adaptation', 'method'])

DIFF_METRICS = ['sens_severe', 'spec_severe', 'auc_severe', 'macro_f1', 'qwk']
def diff_table(ds):
    recs = []
    for adapt, m in ORDER:
        if m == 'ce':
            continue
        r1, b1, _ = RES[(ds, adapt, m)]; r0, b0, _ = RES[(ds, adapt, 'ce')]
        d = {'adaptation': adapt, 'method': m}
        for k in DIFF_METRICS:
            dm, lo, hi = diff_ci(r1[k]['mean'], b1[k], r0[k]['mean'], b0[k])
            d[k] = f"{dm:+.3f} [{lo:+.3f}, {hi:+.3f}]" + (' *' if lo > 0 or hi < 0 else '')
        recs.append(d)
    return pd.DataFrame(recs).set_index(['adaptation', 'method'])

def interaction_table(ds):
    recs = []
    for m in METHODS:
        if m == 'ce':
            continue
        for a, b in (('lora', 'full'), ('linear', 'full'), ('linear', 'lora')):
            if not all((x, m) in LOG and (x, 'ce') in LOG for x in (a, b)):
                continue
            d = {'method': m, 'contrast': f'gain({a}) - gain({b})'}
            for k in PRIMARY:
                ga = RES[(ds, a, m)][1][k] - RES[(ds, a, 'ce')][1][k]
                gb = RES[(ds, b, m)][1][k] - RES[(ds, b, 'ce')][1][k]
                pa = RES[(ds, a, m)][0][k]['mean'] - RES[(ds, a, 'ce')][0][k]['mean']
                pb = RES[(ds, b, m)][0][k]['mean'] - RES[(ds, b, 'ce')][0][k]['mean']
                dm, lo, hi = diff_ci(pa, ga, pb, gb)
                d[k] = f"{dm:+.3f} [{lo:+.3f}, {hi:+.3f}]" + (' *' if lo > 0 or hi < 0 else '')
            recs.append(d)
    return pd.DataFrame(recs).set_index(['method', 'contrast'])

def grade_table(ds):
    recs = []
    for adapt, m in ORDER:
        rows = RES[(ds, adapt, m)][0]
        recs.append({'adaptation': adapt, 'method': m, **{f'grade {g}': f"{rows[f'recall_g{g}']['mean']:.2f}" for g in range(C)}})
    return pd.DataFrame(recs).set_index(['adaptation', 'method'])

TBL = {}
for ds in DS:
    TBL[f'main_{ds}'] = main_table(ds)
    TBL[f'diff_vs_ce_{ds}'] = diff_table(ds)
    TBL[f'interaction_{ds}'] = interaction_table(ds)
    TBL[f'recall_by_grade_{ds}'] = grade_table(ds)
for k, t in TBL.items():
    t.to_csv(f'{TAB_DIR}/{k}.csv')
tau_tbl = pd.DataFrame({a: [', '.join(f'{t:.2f}' for t in v), f'{np.mean(v):.2f}'] for a, v in TAUS.items()}, index=['tau per seed', 'mean']).T
print('IDRiD (external) main results; cells are mean [95% CI over test images]:')
print(TBL['main_idrid'][PRIMARY + ['macro_f1', 'qwk']].to_string())

# %% 8. Figures (fixed colour per method; validated categorical palette)
INK, INK2, SURF, GRID = '#0b0b0b', '#52514e', '#fcfcfb', '#e6e5e1'
MCOL = {'ce': '#2a78d6', 'weighted': '#eb6834', 'focal': '#1baf7a', 'balanced_softmax': '#eda100',
        'ce+posthoc(tau=1)': '#e87ba4', 'ce+posthoc(val-tuned)': '#008300'}
ACOL = {'linear': '#2a78d6', 'lora': '#eb6834', 'full': '#1baf7a'}
plt.rcParams.update({'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF, 'axes.edgecolor': GRID,
                     'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
                     'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 9})
DSN = {'aptos_test': 'APTOS held-out test (in-domain)', 'idrid': 'IDRiD (external)'}
present = [m for m in METHODS if any((a, m) in LOG for a in ADAPTS)]
ads = [a for a in ADAPTS if (a, 'ce') in LOG]

# Figure 1: severe sensitivity and specificity with 95% CI
fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), sharey=True)
w = 0.8 / len(present)
for c, ds in enumerate(DS):
    for r, (k, lab) in enumerate((('sens_severe', 'Sensitivity, grades 3-4'), ('spec_severe', 'Specificity, grades 0-2'))):
        ax = axes[r, c]
        for i, m in enumerate(present):
            xs, ys, lo, hi = [], [], [], []
            for g, a in enumerate(ads):
                if (ds, a, m) in RES:
                    q = RES[(ds, a, m)][0][k]
                    xs.append(g + (i - (len(present) - 1) / 2) * w); ys.append(q['mean'])
                    lo.append(max(q['mean'] - q['lo'], 0)); hi.append(max(q['hi'] - q['mean'], 0))
            ax.bar(xs, ys, w * 0.92, color=MCOL[m], edgecolor=SURF, linewidth=1.2, label=m, yerr=[lo, hi],
                   error_kw=dict(ecolor=INK2, elinewidth=0.8, capsize=1.5))
        ax.set_xticks(range(len(ads))); ax.set_xticklabels(ads); ax.set_ylim(0, 1.02)
        ax.set_ylabel(lab if c == 0 else '')
        if r == 0:
            ax.set_title(DSN[ds], fontsize=10, color=INK)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=len(present), frameon=False, fontsize=8)
plt.tight_layout(rect=(0, 0.06, 1, 1)); plt.savefig(f'{FIG_DIR}/fig1_severe_sens_spec.png', dpi=200); plt.show()

# Figure 2: do the remedies beat simply moving the threshold of the cross-entropy model?
from sklearn.metrics import roc_curve
fig, axes = plt.subplots(2, len(ads), figsize=(4.0 * len(ads), 7.4), squeeze=False)
for r, ds in enumerate(DS):
    y, key, _ = DS[ds]
    for c, a in enumerate(ads):
        ax = axes[r, c]
        for z in LOG[(a, 'ce')][key]:
            fpr, tpr, _ = roc_curve(y >= 3, score_ge(z, 3))
            ax.plot(fpr, tpr, color=MCOL['ce'], lw=0.9, alpha=0.55)
        for m in present:
            if (ds, a, m) in RES:
                q = RES[(ds, a, m)][0]
                ax.plot(1 - q['spec_severe']['mean'], q['sens_severe']['mean'], 'o', ms=7.5, color=MCOL[m],
                        markeredgecolor=SURF, markeredgewidth=1.5, label=m)
        ax.plot([0, 1], [0, 1], color=GRID, lw=0.8, ls='--')
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
        ax.set_xlabel('1 - specificity (grades 0-2)'); ax.set_ylabel('sensitivity (grades 3-4)' if c == 0 else '')
        ax.set_title(f'{a} | {DSN[ds]}', fontsize=9, color=INK)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', bbox_to_anchor=(0.5, 0.045), ncol=len(present), frameon=False, fontsize=8)
fig.text(0.5, 0.012, 'Thin blue lines: ROC of the cross-entropy severity score, one per seed. Points above the line beat a pure threshold shift.',
         ha='center', fontsize=8, color=INK2)
plt.tight_layout(rect=(0, 0.10, 1, 1)); plt.savefig(f'{FIG_DIR}/fig2_operating_points_vs_roc.png', dpi=200); plt.show()

# Figure 3: post-hoc tau sweep on the cross-entropy models
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, ds in zip(axes, DS):
    y, key, _ = DS[ds]
    for a in ads:
        se, sp = [], []
        for t in GRID_TAU:
            pr = [adjust(z, log_prior, t).argmax(1) for z in LOG[(a, 'ce')][key]]
            se.append(np.mean([(p[y >= 3] >= 3).mean() for p in pr])); sp.append(np.mean([(p[y < 3] < 3).mean() for p in pr]))
        ax.plot(GRID_TAU, se, color=ACOL[a], lw=2, label=f'{a}: sensitivity')
        ax.plot(GRID_TAU, sp, color=ACOL[a], lw=2, ls='--', label=f'{a}: specificity')
        ax.plot(np.mean(TAUS[a]), 0.02, marker='^', ms=8, color=ACOL[a], markeredgecolor=SURF, ls='none')
    ax.set_xlabel(r'post-hoc strength $\tau$ (0 = none, 1 = balanced)')
    ax.set_title(DSN[ds], fontsize=10, color=INK); ax.set_ylim(0, 1.02)
axes[0].set_ylabel('grades 3-4 detection')
axes[1].legend(frameon=False, fontsize=8, ncol=1, loc='center right')
fig.text(0.5, 0.005, 'Triangles on the x-axis: tau selected on APTOS validation macro-F1 (mean over seeds). Solid: sensitivity, dashed: specificity.',
         ha='center', fontsize=8, color=INK2)
plt.tight_layout(rect=(0, 0.04, 1, 1)); plt.savefig(f'{FIG_DIR}/fig3_tau_sweep.png', dpi=200); plt.show()

# Figure 4: where do external severe cases go? Row-normalised confusion matrices on IDRiD, summed over seeds
show = [m for m in ('ce', 'balanced_softmax', 'ce+posthoc(tau=1)') if any((a, m) in LOG for a in ads)]
fig, axes = plt.subplots(len(ads), len(show), figsize=(3.5 * len(show), 3.4 * len(ads)), squeeze=False)
for r, a in enumerate(ads):
    for c, m in enumerate(show):
        ax = axes[r, c]
        if (a, m) not in LOG:
            ax.axis('off'); continue
        cm = np.zeros((C, C))
        for z in LOG[(a, m)]['idrid']:
            np.add.at(cm, (yI, z.argmax(1)), 1)
        cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(cm, vmin=0, vmax=1, cmap='Blues'); ax.grid(False)
        for i in range(C):
            for j in range(C):
                ax.text(j, i, f'{cm[i, j]:.2f}', ha='center', va='center', fontsize=7, color='white' if cm[i, j] > 0.55 else INK)
        ax.set_title(f'{a} | {m}', fontsize=8, color=INK); ax.set_xlabel('predicted grade'); ax.set_ylabel('true grade')
plt.tight_layout(); plt.savefig(f'{FIG_DIR}/fig4_confusion_idrid.png', dpi=200); plt.show()

# %% 9. Export everything for the paper
lines = ['# Results (auto-generated)', '', f'run tag `{RUN_TAG}`; seeds {CFG["seeds"]}; bootstrap resamples {N_BOOT}.',
         'Cells show mean over seeds with the 95% bootstrap CI over test images in brackets; `*` marks a paired difference '
         'whose CI excludes 0 (exploratory, unadjusted).', '', '## Configuration', '```', json.dumps(CFG, indent=1), '```', '']
if missing:
    lines += [f'**Missing runs:** {missing}', '']
md = lambda t: t.reset_index().to_markdown(index=False)
lines += ['## Table 1. Class distribution', split_table.reset_index().to_markdown(index=False), '',
          '## Near-duplicate handling', '```', json.dumps(dup_stats), '```', '']
for ds in DS:
    lines += [f'## Main results: {DSN[ds]}', md(TBL[f'main_{ds}']), '',
              f'## Difference to plain cross-entropy: {DSN[ds]}', md(TBL[f'diff_vs_ce_{ds}']), '',
              f'## Difference of gains between adaptation modes: {DSN[ds]}', md(TBL[f'interaction_{ds}']), '',
              f'## Recall by grade: {DSN[ds]}', md(TBL[f'recall_by_grade_{ds}']), '']
lines += ['## Validation-tuned tau (APTOS validation macro-F1)', tau_tbl.reset_index().to_markdown(index=False), '']
open(f'{OUT}/RESULTS.md', 'w').write('\n'.join(lines))
shutil.make_archive(f'{WORK}/final_results', 'zip', OUT)
print('Saved:', f'{OUT}/RESULTS.md', '|', f'{WORK}/final_results.zip')
print('Send RESULTS.md (or paste its content) to continue with the paper text.')
try:
    from google.colab import files
    files.download(f'{OUT}/RESULTS.md')
except Exception:
    pass
