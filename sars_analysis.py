# ============================================================
#  SARS-CoV-2 Genomic Evolution Analysis — Local Pipeline
#  Adapted from Colab notebook for offline use
#  Uses: numpy, pandas, matplotlib, seaborn, sklearn, scipy
# ============================================================
import os, re, warnings, random, time
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import pdist, squareform
from scipy.stats import entropy, kruskal, mannwhitneyu

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (classification_report, confusion_matrix,
                              accuracy_score, roc_curve, auc, f1_score)
from sklearn.cluster import KMeans

warnings.filterwarnings('ignore')
np.random.seed(42)
random.seed(42)

OUT = '/home/claude/outputs'
os.makedirs(OUT, exist_ok=True)

# ── Global plot theme ──────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor': '#0d1117', 'axes.facecolor':   '#161b22',
    'axes.edgecolor':   '#30363d', 'axes.labelcolor':  '#e6edf3',
    'xtick.color':      '#e6edf3', 'ytick.color':      '#e6edf3',
    'text.color':       '#e6edf3', 'grid.color':       '#21262d',
    'legend.facecolor': '#161b22', 'legend.edgecolor': '#30363d',
    'font.family':      'DejaVu Sans', 'axes.titlesize': 13, 'axes.labelsize': 11,
})
VARIANT_COLORS = {
    'Alpha': '#58a6ff', 'Beta': '#f78166', 'Delta': '#56d364',
    'Gamma': '#e3b341', 'Omicron': '#bc8cff', 'Unclassifiable': '#79c0ff',
}
VARIANT_META = {
    'Alpha':          {'lineage': 'B.1.1.7',   'origin': 'United Kingdom', 'year': 2020},
    'Beta':           {'lineage': 'B.1.351',   'origin': 'South Africa',   'year': 2020},
    'Delta':          {'lineage': 'B.1.617.2', 'origin': 'India',          'year': 2021},
    'Gamma':          {'lineage': 'P.1',       'origin': 'Brazil',         'year': 2020},
    'Omicron':        {'lineage': 'B.1.1.529', 'origin': 'South Africa',   'year': 2021},
    'Unclassifiable': {'lineage': 'Unknown',   'origin': 'Various',        'year': 2023},
}
FASTA_FILES = {
    'Alpha':          '/mnt/user-data/uploads/alpha_b_1_1_7.fasta',
    'Beta':           '/mnt/user-data/uploads/beta_b_1_351.fasta',
    'Delta':          '/mnt/user-data/uploads/delta_b_1_617_2.fasta',
    'Gamma':          '/mnt/user-data/uploads/gamma_p_1.fasta',
    'Omicron':        '/mnt/user-data/uploads/omicron_B_1_1_529.fasta',
    'Unclassifiable': '/mnt/user-data/uploads/unclassifiable.fasta',
}
MIN_LEN = 1260
MAX_PER_VARIANT = 500
REF_LEN = 1273

# Known Alpha (B.1.1.7) reference spike mutations vs Wuhan
ALPHA_REF = (
    "MFVFLVLLPLVSSQCVNLTTRTQLPPAYTNSFTRGVYYPDKVFRSSVLHSTQDLFLPFFSNVTWFHAISG"
    "TNGTKRFDNPVLPFNDGVYFASTEKSNIIRGWIFGTTLDSKTQSLLIVNNATNVVIKVCEFQFCNDPFLGV"
    "YHKNNKSWMESEFRVYSSANNCTFEYVSQPFLMDLEGKQGNFKNLREFVFKNIDGYFKIYSKHTPINLVRDL"
    "PQGFSALEPLVDLPIGINITRFQTLLALHRSYLTPGDSSSGWTAGAAAYYVGYLQPRTFLLKYNENGTITDA"
    "VDCALDPLSETKCTLKSFTVEKGIYQTSNFRVQPTESIVRFPNITNLCPFGEVFNATRFASVYAWNRKRISN"
    "CVADYSVLYNSASFSTFKCYGVSPTKLNDLCFTNVYADSFVIRGDEVRQIAPGQTGKIADYNYKLPDDFTGC"
    "VIAWNSNNLDSKVGGNYNYLYRLFRKSNLKPFERDISTEIYQAGSTPCNGVEGFNCYFPLQSYGFQPTNGVG"
    "YQPYRVVVLSFELLHAPATVCGPKKSTNLVKNKCVNFNFNGLTGTGVLTESNKKFLPFQQFGRDIADTTDAV"
    "RDPQTLEILDITPCSFGGVSVITPGTNTSNQVAVLYQDVNCTEVPVAIHADQLTPTWRVYSTGSNVFQTRAGC"
    "LIGAEHVNNSYECDIPIGAGICASYQTQTNSPRRARSVASQSIIAYTMSLGAENSVAYSNNSIAIPTNFTISVT"
    "TEILPVSMTKTSVDCTMYICGDSTECSNLLLQYGSFCTQLNRALTGIAVEQDKNTQEVFAQVKQIYKTPPIKDF"
    "GGFNFSQILPDPSKPSKRSFIEDLLFNKVTLADAGFIKQYGDCLGDIAARDLICAQKFNGLTVLPPLLTDEMIA"
    "QYTSALLAGTITSGWTFGAGAALQIPFAMQMAYRFNGIGVTQNVLYENQKLIANQFNSAIGKIQDSLSSTASAL"
    "GKLQDVVNQNAQALNTLVKQLSSNFGAISSVLNDILSRLDKVEAEVQIDRLITGRLQSLQTYVTQQLIRAAEI"
    "RASANLAATKMSECVLGQSKRVDFCGKGYHLMSFPQSAPHGVVFLHVTYVPAQEKNFTTAPAICHDGKAHFPRE"
    "GVFVSNGTHWFVTQRNFYEPQIITTDNTFVSGNCDVVIGIVNNTVYDPLQPELDSFKEELDKYFKNHTSPDVDL"
    "GDISGINASVVNIQKEIDRLNEVAKNLNESLIDLQELGKYEQYIKWPWYIWLGFIAGLIAIVMVTIMLCCMTSCCSCLKG"
)

# Spike protein functional domain boundaries (approximate)
DOMAINS = {
    'NTD': (13, 305),  'RBD': (319, 541), 'RBM': (437, 508),
    'FCS': (675, 685), 'FP':  (816, 855), 'HR1': (912, 984),
    'TM':  (1213, 1237)
}

AA_LIST = list('ACDEFGHIKLMNPQRSTVWY')

def get_domain(pos):
    for dom, (s, e) in DOMAINS.items():
        if s <= pos <= e:
            return dom
    return 'Other'

# ── CELL 4: Parse FASTA ────────────────────────────────────
print("="*60)
print("  CELL 4 — Parsing FASTA files")
print("="*60)

def parse_fasta(filepath, variant, max_seqs=MAX_PER_VARIANT):
    records = []
    with open(filepath) as f:
        header, seq_lines = None, []
        for line in f:
            line = line.strip()
            if line.startswith('>'):
                if header and seq_lines:
                    seq = ''.join(seq_lines)
                    if len(seq) >= MIN_LEN:
                        records.append((header, seq))
                    if len(records) >= max_seqs:
                        break
                header = line[1:].split('|')[0].strip()
                seq_lines = []
            else:
                seq_lines.append(line.upper())
        if header and seq_lines and len(records) < max_seqs:
            seq = ''.join(seq_lines)
            if len(seq) >= MIN_LEN:
                records.append((header, seq))
    return records

rows = []
for variant, fpath in FASTA_FILES.items():
    recs = parse_fasta(fpath, variant)
    meta = VARIANT_META[variant]
    for (hdr, seq) in recs:
        # Pad/trim to REF_LEN
        seq = seq[:REF_LEN].ljust(REF_LEN, 'X')
        rows.append({
            'seq_id': hdr, 'variant': variant,
            'lineage': meta['lineage'], 'origin': meta['origin'],
            'year': meta['year'], 'length': len(seq), 'seq': seq
        })
    print(f"  ✅ {variant:<15}: {len(recs):>4} sequences loaded")

df = pd.DataFrame(rows)
print(f"\n  📊 Master DataFrame: {len(df):,} sequences × {len(df.columns)} columns")

# ── CELL 5: Preprocessing analysis ────────────────────────
print("\n" + "="*60)
print("  CELL 5 — Preprocessing stats + Figure 00")
print("="*60)

raw_counts = {'Alpha':3641,'Beta':1653,'Delta':3519,'Gamma':3529,'Omicron':2464,'Unclassifiable':1784}
final_counts = dict(df['variant'].value_counts())

fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor='#0d1117')

# Raw vs filtered counts
variants_list = list(VARIANT_COLORS.keys())
x = np.arange(len(variants_list))
w = 0.38
ax = axes[0]
bars1 = ax.bar(x - w/2, [raw_counts[v] for v in variants_list], w,
               color=[VARIANT_COLORS[v] for v in variants_list], alpha=0.9, label='Raw', edgecolor='#0d1117')
bars2 = ax.bar(x + w/2, [final_counts.get(v, 0) for v in variants_list], w,
               color=[VARIANT_COLORS[v] for v in variants_list], alpha=0.5, label='After filter', edgecolor='#0d1117', hatch='//')
ax.set_xticks(x); ax.set_xticklabels(variants_list, rotation=35, ha='right')
ax.set_ylabel('Sequence count'); ax.set_title('Raw vs Filtered Sequences', fontweight='bold')
ax.legend(); ax.grid(axis='y', alpha=0.2); ax.set_facecolor('#161b22')

# Length distribution
ax2 = axes[1]
for v in variants_list:
    subset = df[df['variant'] == v]
    lengths = [len(s.rstrip('X')) for s in subset['seq']]
    ax2.hist(lengths, bins=30, color=VARIANT_COLORS[v], alpha=0.5, label=v, edgecolor='none')
ax2.axvline(MIN_LEN, color='#f78166', linestyle='--', linewidth=1.5, label=f'Min filter ({MIN_LEN} aa)')
ax2.set_xlabel('Sequence length (aa)'); ax2.set_ylabel('Count')
ax2.set_title('Length Distribution (post-filter)', fontweight='bold')
ax2.legend(fontsize=7); ax2.grid(alpha=0.2); ax2.set_facecolor('#161b22')

# X-residue fraction
ax3 = axes[2]
x_fracs = []
for v in variants_list:
    subset = df[df['variant'] == v]
    fracs = [seq.count('X') / len(seq) for seq in subset['seq']]
    x_fracs.append(fracs)
bp = ax3.boxplot(x_fracs, patch_artist=True,
                  boxprops=dict(linewidth=1.2),
                  medianprops=dict(color='white', linewidth=2))
for patch, v in zip(bp['boxes'], variants_list):
    patch.set_facecolor(VARIANT_COLORS[v]); patch.set_alpha(0.7)
ax3.set_xticklabels(variants_list, rotation=35, ha='right')
ax3.set_ylabel('X-residue fraction'); ax3.set_title('Sequence Quality (X residues)', fontweight='bold')
ax3.grid(axis='y', alpha=0.2); ax3.set_facecolor('#161b22')

fig.suptitle('Preprocessing Analysis', fontsize=16, fontweight='bold', color='#e6edf3')
plt.tight_layout()
plt.savefig(f'{OUT}/00_preprocessing_analysis.png', dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close()
print("  ✅ Saved: 00_preprocessing_analysis.png")

# ── CELL 6: Dataset overview ───────────────────────────────
print("\n" + "="*60)
print("  CELL 6 — Dataset overview + Figure 01")
print("="*60)

fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor='#0d1117')

ax = axes[0]
counts = df['variant'].value_counts()
wedges, texts, autotexts = ax.pie(
    counts.values, labels=counts.index, autopct='%1.1f%%',
    colors=[VARIANT_COLORS[v] for v in counts.index],
    startangle=140, wedgeprops={'edgecolor': '#0d1117', 'linewidth': 1.5})
for t in autotexts: t.set_fontsize(9); t.set_color('white')
ax.set_title('Sequence Distribution', fontweight='bold'); ax.set_facecolor('#161b22')

ax2 = axes[1]
origin_counts = df['origin'].value_counts()
bars = ax2.barh(origin_counts.index, origin_counts.values,
                color=['#58a6ff','#56d364','#e3b341','#f78166'], edgecolor='#0d1117')
for bar, val in zip(bars, origin_counts.values):
    ax2.text(bar.get_width()+2, bar.get_y()+bar.get_height()/2, str(val),
             va='center', fontsize=9, color='#e6edf3')
ax2.set_title('Sequences by Origin', fontweight='bold')
ax2.grid(axis='x', alpha=0.2); ax2.set_facecolor('#161b22')

ax3 = axes[2]
year_counts = df.groupby(['year','variant']).size().unstack(fill_value=0)
bottom = np.zeros(len(year_counts))
for v in variants_list:
    if v in year_counts.columns:
        ax3.bar(year_counts.index.astype(str), year_counts[v], bottom=bottom,
                color=VARIANT_COLORS[v], label=v, edgecolor='#0d1117', linewidth=0.5)
        bottom += year_counts[v].values
ax3.set_xlabel('Year'); ax3.set_ylabel('Sequences')
ax3.set_title('Sequences by Year & Variant', fontweight='bold')
ax3.legend(fontsize=8); ax3.grid(axis='y', alpha=0.2); ax3.set_facecolor('#161b22')

fig.suptitle('Dataset Overview', fontsize=16, fontweight='bold', color='#e6edf3')
plt.tight_layout()
plt.savefig(f'{OUT}/01_dataset_overview.png', dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close()
print("  ✅ Saved: 01_dataset_overview.png")

# ── CELL 7: AA Composition ─────────────────────────────────
print("\n" + "="*60)
print("  CELL 7 — Amino acid composition + Figure 02")
print("="*60)

comp_data = {}
for v in variants_list:
    seqs = df[df['variant'] == v]['seq'].tolist()
    all_aas = ''.join(seqs)
    total = len(all_aas)
    comp_data[v] = {aa: all_aas.count(aa)/total*100 for aa in AA_LIST}

df_comp = pd.DataFrame(comp_data).T

fig, axes = plt.subplots(1, 2, figsize=(18, 7), facecolor='#0d1117')

ax = axes[0]
x_pos = np.arange(len(AA_LIST))
for i, v in enumerate(variants_list):
    ax.plot(x_pos, [comp_data[v][aa] for aa in AA_LIST],
            color=VARIANT_COLORS[v], label=v, linewidth=1.5, marker='o', markersize=3, alpha=0.8)
ax.set_xticks(x_pos); ax.set_xticklabels(AA_LIST)
ax.set_xlabel('Amino Acid'); ax.set_ylabel('Frequency (%)')
ax.set_title('Amino Acid Composition per Variant', fontweight='bold')
ax.legend(fontsize=8); ax.grid(alpha=0.2); ax.set_facecolor('#161b22')

ax2 = axes[1]
diff_data = {}
for v in variants_list:
    if v != 'Alpha':
        diff_data[v] = {aa: comp_data[v][aa] - comp_data['Alpha'][aa] for aa in AA_LIST}
diff_df = pd.DataFrame(diff_data).T
cmap_diff = LinearSegmentedColormap.from_list('diff', ['#f78166','#161b22','#56d364'])
sns.heatmap(diff_df, ax=ax2, cmap=cmap_diff, center=0,
            annot=True, fmt='.2f', annot_kws={'size': 7},
            linewidths=0.3, linecolor='#0d1117',
            cbar_kws={'label': 'Δ% vs Alpha'})
ax2.set_title('AA Composition Difference vs Alpha', fontweight='bold')
ax2.tick_params(colors='#e6edf3', labelsize=8)

fig.suptitle('Amino Acid Composition Analysis', fontsize=16, fontweight='bold', color='#e6edf3')
plt.tight_layout()
plt.savefig(f'{OUT}/02_aa_composition.png', dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close()
print("  ✅ Saved: 02_aa_composition.png")

# ── CELL 8: Mutation Profiling ─────────────────────────────
print("\n" + "="*60)
print("  CELL 8 — Mutation profiling")
print("="*60)

ref_trimmed = ALPHA_REF[:REF_LEN].ljust(REF_LEN, 'X')

def count_mutations(seq, ref=ref_trimmed):
    return sum(1 for a, b in zip(seq, ref) if a != b and a != 'X' and b != 'X')

def get_mutation_positions(seq, ref=ref_trimmed):
    return [i+1 for i, (a, b) in enumerate(zip(seq, ref)) if a != b and a != 'X' and b != 'X']

mutation_results = {}
for v in variants_list:
    seqs = df[df['variant'] == v]['seq'].tolist()
    mut_per_seq = [count_mutations(s) for s in seqs]
    positions = []
    for s in seqs:
        positions.extend(get_mutation_positions(s))
    pos_counter = Counter(positions)
    mutation_results[v] = {
        'mut_per_seq': mut_per_seq,
        'mean_mut': np.mean(mut_per_seq),
        'std_mut':  np.std(mut_per_seq),
        'median_mut': np.median(mut_per_seq),
        'position_counter': pos_counter,
    }
    print(f"  {v:<15}: mean={np.mean(mut_per_seq):.1f} ± {np.std(mut_per_seq):.1f}  "
          f"mutations/seq  (n={len(seqs)})")

# ── CELL 9: Mutation distribution figures ─────────────────
print("\n  Generating mutation distribution plots + Figure 03...")

fig, axes = plt.subplots(2, 3, figsize=(18, 11), facecolor='#0d1117')
for ax, v in zip(axes.flat, variants_list):
    data = mutation_results[v]['mut_per_seq']
    ax.hist(data, bins=40, color=VARIANT_COLORS[v], edgecolor='#0d1117', alpha=0.85)
    ax.axvline(np.mean(data), color='white', linestyle='--', linewidth=1.5, label=f'Mean: {np.mean(data):.1f}')
    ax.axvline(np.median(data), color='#e3b341', linestyle=':', linewidth=1.5, label=f'Median: {np.median(data):.1f}')
    ax.set_title(f'{v} ({VARIANT_META[v]["lineage"]})', fontweight='bold', color=VARIANT_COLORS[v])
    ax.set_xlabel('Mutations vs Alpha reference')
    ax.set_ylabel('Count'); ax.legend(fontsize=8); ax.grid(alpha=0.2); ax.set_facecolor('#161b22')
fig.suptitle('Mutation Count Distributions (vs Alpha Reference)',
             fontsize=16, fontweight='bold', color='#e6edf3')
plt.tight_layout()
plt.savefig(f'{OUT}/03_mutation_distributions.png', dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close()
print("  ✅ Saved: 03_mutation_distributions.png")

# ── CELL 10: Mutation hotspot map ─────────────────────────
print("\n" + "="*60)
print("  CELL 10 — Mutation hotspot map + Figure 04")
print("="*60)

fig, axes = plt.subplots(len(variants_list), 1, figsize=(20, 14), facecolor='#0d1117')
for ax, v in zip(axes, variants_list):
    pc = mutation_results[v]['position_counter']
    positions = sorted(pc.keys())
    freqs = [pc[p] / len(mutation_results[v]['mut_per_seq']) for p in positions]
    ax.bar(positions, freqs, width=2, color=VARIANT_COLORS[v], edgecolor='none', alpha=0.8)
    # Domain shading
    dom_colors = {'NTD':'#1f6feb','RBD':'#388bfd','RBM':'#bc8cff','FCS':'#f78166','FP':'#e3b341','HR1':'#56d364'}
    for dom, (s, e) in DOMAINS.items():
        if dom in dom_colors:
            ax.axvspan(s, e, alpha=0.08, color=dom_colors[dom])
            ax.text((s+e)/2, max(freqs)*0.85 if freqs else 0.5, dom,
                    ha='center', fontsize=7, color=dom_colors[dom], fontweight='bold')
    ax.set_xlim(1, REF_LEN); ax.set_ylabel('Mut. freq.', fontsize=8)
    ax.set_title(f'{v}  (mean {mutation_results[v]["mean_mut"]:.1f} mutations)',
                 fontweight='bold', color=VARIANT_COLORS[v], fontsize=10)
    ax.set_facecolor('#161b22'); ax.grid(axis='y', alpha=0.15)
    ax.tick_params(labelsize=7)
axes[-1].set_xlabel('Spike protein position (aa)')
fig.suptitle('Mutation Hotspot Map — All Variants', fontsize=14, fontweight='bold', color='#e6edf3', y=1.01)
plt.tight_layout()
plt.savefig(f'{OUT}/04_mutation_hotspot_map.png', dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close()
print("  ✅ Saved: 04_mutation_hotspot_map.png")

# ── CELL 11: Cross-variant heatmap ────────────────────────
print("\n" + "="*60)
print("  CELL 11 — Cross-variant heatmap + Figure 05")
print("="*60)

# Build per-variant positional mutation frequency vector
top_positions = set()
for v in variants_list:
    pc = mutation_results[v]['position_counter']
    top_positions.update([p for p, c in pc.most_common(30)])
top_positions = sorted(top_positions)

heatmap_data = {}
for v in variants_list:
    n = len(mutation_results[v]['mut_per_seq'])
    pc = mutation_results[v]['position_counter']
    heatmap_data[v] = [pc.get(p, 0) / n for p in top_positions]
df_hm = pd.DataFrame(heatmap_data, index=[f'Pos {p}\n({get_domain(p)})' for p in top_positions])

fig, ax = plt.subplots(figsize=(14, 16), facecolor='#0d1117')
cmap_hm = LinearSegmentedColormap.from_list('mut', ['#161b22', '#1f6feb', '#bc8cff', '#f78166'])
sns.heatmap(df_hm, ax=ax, cmap=cmap_hm, annot=True, fmt='.2f', annot_kws={'size': 7},
            linewidths=0.3, linecolor='#0d1117', cbar_kws={'label': 'Mutation frequency'})
ax.set_title('Cross-Variant Mutation Heatmap\n(Top shared positions)', fontweight='bold',
             color='#e6edf3', fontsize=13)
ax.tick_params(colors='#e6edf3', labelsize=8)
for tick, v in zip(ax.get_xticklabels(), variants_list):
    tick.set_color(VARIANT_COLORS[v])
fig.suptitle('', fontsize=1)
plt.tight_layout()
plt.savefig(f'{OUT}/05_cross_variant_heatmap.png', dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close()
print("  ✅ Saved: 05_cross_variant_heatmap.png")

# ── CELL 12: Feature extraction ───────────────────────────
print("\n" + "="*60)
print("  CELL 12 — Feature extraction (47 features per sequence)")
print("="*60)

# Key spike positions (known VOC mutation sites)
KEY_POSITIONS = [
    69, 70, 144, 417, 439, 452, 477, 478, 484, 490, 501, 614, 655,
    677, 681, 701, 716, 796, 856, 950, 969, 981, 982, 1118
]

def physicochemical(seq):
    hydrophobic = set('VILMFYWCA')
    charged_pos = set('KRH')
    charged_neg = set('DE')
    polar = set('STNQ')
    total = len(seq) - seq.count('X')
    if total == 0:
        return [0]*4
    return [
        sum(1 for a in seq if a in hydrophobic) / total,
        sum(1 for a in seq if a in charged_pos) / total,
        sum(1 for a in seq if a in charged_neg) / total,
        sum(1 for a in seq if a in polar) / total,
    ]

def domain_mutation_counts(seq, ref=ref_trimmed):
    muts = get_mutation_positions(seq, ref)
    muts_set = set(muts)
    return [sum(1 for p in muts_set if DOMAINS[d][0] <= p <= DOMAINS[d][1])
            for d in ['NTD','RBD','RBM','FCS','FP','HR1','TM']]

def extract_features(seq, ref=ref_trimmed):
    # 20 AA composition features
    total = len(seq) - seq.count('X')
    aa_comp = [seq.count(aa) / max(total, 1) for aa in AA_LIST]
    # 4 physicochemical features
    phys = physicochemical(seq)
    # 7 domain mutation count features
    dom_muts = domain_mutation_counts(seq, ref)
    # Total mutation count (1)
    total_mut = [count_mutations(seq, ref)]
    # Key position features (24)
    ref_list = list(ref)
    seq_list = list(seq)
    key_pos_feats = [0 if (i-1 < len(seq_list) and seq_list[i-1] == ref_list[i-1]) else 1
                     for i in KEY_POSITIONS]
    # Local entropy feature (1 — std of AA composition)
    ent_feat = [np.std(aa_comp)]
    return aa_comp + phys + dom_muts + total_mut + key_pos_feats + ent_feat

print("  Extracting features...")
feature_matrix = []
feat_labels = []
for _, row in df.iterrows():
    feature_matrix.append(extract_features(row['seq']))
    feat_labels.append(row['variant'])

X = np.array(feature_matrix)
y = np.array(feat_labels)
le = LabelEncoder()
y_enc = le.fit_transform(y)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"  Feature matrix: {X.shape[0]} sequences × {X.shape[1]} features")
print(f"  Classes: {list(le.classes_)}")

feat_names = (
    [f'AA_{aa}' for aa in AA_LIST] +
    ['Hydrophobic', 'Pos_charged', 'Neg_charged', 'Polar'] +
    [f'Dom_{d}' for d in ['NTD','RBD','RBM','FCS','FP','HR1','TM']] +
    ['Total_mutations'] +
    [f'Pos_{p}' for p in KEY_POSITIONS] +
    ['AA_entropy']
)

# Save features CSV
df_feat = pd.DataFrame(X, columns=feat_names)
df_feat['variant'] = y
df_feat.to_csv(f'{OUT}/spike_features.csv', index=False)
print("  ✅ Saved: spike_features.csv")

# ── CELL 13: Dimensionality reduction ─────────────────────
print("\n" + "="*60)
print("  CELL 13 — PCA + t-SNE + Figure 06")
print("="*60)

pca = PCA(n_components=min(30, X_scaled.shape[1]), random_state=42)
X_pca = pca.fit_transform(X_scaled)
print(f"  PCA: variance explained by PC1-3: {pca.explained_variance_ratio_[:3]*100}")

print("  Running t-SNE (this may take ~60s)...")
tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
X_tsne = tsne.fit_transform(X_scaled[:, :20])  # use top 20 features for speed

fig, axes = plt.subplots(1, 3, figsize=(21, 7), facecolor='#0d1117')

# PCA scatter
ax = axes[0]
for v in variants_list:
    mask = np.array(feat_labels) == v
    ax.scatter(X_pca[mask, 0], X_pca[mask, 1], s=12, alpha=0.5,
               c=VARIANT_COLORS[v], label=v, edgecolors='none')
ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
ax.set_title('PCA — PC1 vs PC2', fontweight='bold')
ax.legend(fontsize=8, markerscale=2); ax.grid(alpha=0.15); ax.set_facecolor('#161b22')

# PCA variance plot
ax2 = axes[1]
cum_var = np.cumsum(pca.explained_variance_ratio_)*100
ax2.bar(range(1, len(cum_var)+1), pca.explained_variance_ratio_*100,
        color='#58a6ff', alpha=0.7, edgecolor='#0d1117')
ax2.plot(range(1, len(cum_var)+1), cum_var, color='#e3b341', linewidth=2, marker='o', markersize=3)
ax2.axhline(85, color='#f78166', linestyle='--', linewidth=1, label='85% threshold')
ax2.set_xlabel('Principal Component'); ax2.set_ylabel('Variance Explained (%)')
ax2.set_title('PCA Scree Plot', fontweight='bold'); ax2.legend(fontsize=8)
ax2.grid(alpha=0.2); ax2.set_facecolor('#161b22'); ax2.set_xlim(0, 20)

# t-SNE scatter
ax3 = axes[2]
for v in variants_list:
    mask = np.array(feat_labels) == v
    ax3.scatter(X_tsne[mask, 0], X_tsne[mask, 1], s=12, alpha=0.55,
                c=VARIANT_COLORS[v], label=v, edgecolors='none')
ax3.set_xlabel('t-SNE 1'); ax3.set_ylabel('t-SNE 2')
ax3.set_title('t-SNE Embedding', fontweight='bold')
ax3.legend(fontsize=8, markerscale=2); ax3.grid(alpha=0.15); ax3.set_facecolor('#161b22')

fig.suptitle('Dimensionality Reduction — Variant Separation',
             fontsize=16, fontweight='bold', color='#e6edf3')
plt.tight_layout()
plt.savefig(f'{OUT}/06_dimensionality_reduction.png', dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close()
print("  ✅ Saved: 06_dimensionality_reduction.png")

# ── CELL 14: Phylogenetic clustering ──────────────────────
print("\n" + "="*60)
print("  CELL 14 — Phylogenetic clustering + Figure 07")
print("="*60)

# Use mean feature vector per variant for phylogeny
variant_means = {}
for v in variants_list:
    mask = np.array(feat_labels) == v
    variant_means[v] = X_scaled[mask].mean(axis=0)

mean_matrix = np.array([variant_means[v] for v in variants_list])
dist_matrix = squareform(pdist(mean_matrix, metric='euclidean'))
linked = linkage(squareform(dist_matrix), method='ward')

fig, axes = plt.subplots(1, 2, figsize=(18, 8), facecolor='#0d1117')

ax = axes[0]
dend = dendrogram(linked, labels=variants_list, ax=ax,
                  leaf_font_size=11, color_threshold=0.6*max(linked[:,2]))
ax.set_title('Phylogenetic Dendrogram (Ward linkage, Euclidean dist)',
             fontweight='bold'); ax.set_ylabel('Distance')
for lbl in ax.get_xticklabels():
    lbl.set_color(VARIANT_COLORS.get(lbl.get_text(), '#e6edf3'))
ax.set_facecolor('#161b22'); ax.grid(axis='y', alpha=0.2)

ax2 = axes[1]
cmap_dist = LinearSegmentedColormap.from_list('dist', ['#56d364','#e3b341','#f78166'])
im = ax2.imshow(dist_matrix, cmap=cmap_dist, aspect='auto')
ax2.set_xticks(range(len(variants_list))); ax2.set_yticks(range(len(variants_list)))
ax2.set_xticklabels(variants_list, rotation=35, ha='right')
ax2.set_yticklabels(variants_list)
for i in range(len(variants_list)):
    for j in range(len(variants_list)):
        ax2.text(j, i, f'{dist_matrix[i,j]:.1f}', ha='center', va='center',
                 fontsize=9, color='white' if dist_matrix[i,j] > dist_matrix.max()*0.4 else '#0d1117',
                 fontweight='bold')
ax2.set_title('Pairwise Feature Distance Matrix', fontweight='bold')
plt.colorbar(im, ax=ax2, label='Euclidean distance')
for lbl in ax2.get_xticklabels(): lbl.set_color(VARIANT_COLORS.get(lbl.get_text(), '#e6edf3'))
for lbl in ax2.get_yticklabels(): lbl.set_color(VARIANT_COLORS.get(lbl.get_text(), '#e6edf3'))

fig.suptitle('Phylogenetic Relationships from Sequence Features',
             fontsize=16, fontweight='bold', color='#e6edf3')
plt.tight_layout()
plt.savefig(f'{OUT}/07_phylogenetic_clustering.png', dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close()
print("  ✅ Saved: 07_phylogenetic_clustering.png")

# ── CELL 15-17: ML Classifiers ────────────────────────────
print("\n" + "="*60)
print("  CELL 15-17 — ML Classifiers (5 models)")
print("="*60)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_enc, test_size=0.2, random_state=42, stratify=y_enc)

models = {
    'Random Forest':       RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
    'SVM (RBF)':           SVC(kernel='rbf', C=10, gamma='scale', probability=True, random_state=42),
    'Gradient Boosting':   GradientBoostingClassifier(n_estimators=150, random_state=42),
    'KNN':                 KNeighborsClassifier(n_neighbors=7, n_jobs=-1),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}
for name, model in models.items():
    t0 = time.time()
    print(f"  Training {name}...", end=' ', flush=True)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cv_scores = cross_val_score(model, X_scaled, y_enc, cv=cv, scoring='accuracy', n_jobs=-1)
    elapsed = time.time() - t0
    results[name] = {
        'model': model, 'y_pred': y_pred, 'acc': acc,
        'cv_acc': cv_scores.mean(), 'cv_std': cv_scores.std(), 'time': elapsed
    }
    print(f"Test={acc*100:.2f}%  CV={cv_scores.mean()*100:.2f}±{cv_scores.std()*100:.2f}%  [{elapsed:.1f}s]")

best_name = max(results, key=lambda k: results[k]['acc'])
y_pred_best = results[best_name]['y_pred']
best_model = results[best_name]['model']
print(f"\n  🏆 Best model: {best_name} ({results[best_name]['acc']*100:.2f}%)")
print(f"\n{classification_report(y_test, y_pred_best, target_names=le.classes_)}")

# Model comparison figure
fig, axes = plt.subplots(1, 2, figsize=(18, 8), facecolor='#0d1117')
model_names = list(results.keys())
accs  = [results[m]['acc']*100    for m in model_names]
cvs   = [results[m]['cv_acc']*100 for m in model_names]
stds  = [results[m]['cv_std']*100 for m in model_names]
pal   = ['#58a6ff','#f78166','#56d364','#e3b341','#bc8cff']

x_pos = np.arange(len(model_names))
ax = axes[0]
b1 = ax.bar(x_pos - 0.2, accs, 0.38, color=pal[:len(model_names)], edgecolor='#0d1117', label='Test')
b2 = ax.bar(x_pos + 0.2, cvs,  0.38, color=pal[:len(model_names)], edgecolor='#0d1117',
            alpha=0.5, hatch='//', label='CV', yerr=stds, capsize=4,
            error_kw={'ecolor':'#adbac7'})
for bar, v in zip(b1, accs):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
            f'{v:.1f}%', ha='center', fontsize=8.5, color='#e6edf3', fontweight='bold')
ax.set_xticks(x_pos); ax.set_xticklabels(model_names, rotation=25, ha='right')
ax.set_ylabel('Accuracy (%)'); ax.set_ylim(max(0, min(accs+cvs)-8), 104)
ax.set_title('Model Accuracy Comparison\n(Test vs 5-fold CV)', fontweight='bold')
ax.legend(fontsize=9); ax.grid(axis='y', alpha=0.2); ax.set_facecolor('#161b22')
ax.tick_params(colors='#e6edf3')

# Confusion matrix
ax2 = axes[1]
cm = confusion_matrix(y_test, y_pred_best, normalize='true')
cmap_cm = LinearSegmentedColormap.from_list('cm', ['#161b22','#1f6feb','#bc8cff'])
sns.heatmap(cm, ax=ax2, annot=True, fmt='.2f', cmap=cmap_cm,
            xticklabels=le.classes_, yticklabels=le.classes_,
            linewidths=0.3, linecolor='#0d1117', cbar=False, annot_kws={'size': 9})
ax2.set_title(f'Confusion Matrix — {best_name}', fontweight='bold')
ax2.tick_params(colors='#e6edf3', labelsize=9, rotation=30)
for lbl in ax2.get_xticklabels(): lbl.set_color(VARIANT_COLORS.get(lbl.get_text(), '#e6edf3'))
for lbl in ax2.get_yticklabels(): lbl.set_color(VARIANT_COLORS.get(lbl.get_text(), '#e6edf3'))

fig.suptitle('ML Model Comparison', fontsize=16, fontweight='bold', color='#e6edf3')
plt.tight_layout()
plt.savefig(f'{OUT}/08_model_comparison.png', dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close()
print("  ✅ Saved: 08_model_comparison.png")

# ── CELL 18: ROC Curves ───────────────────────────────────
print("\n" + "="*60)
print("  CELL 18 — ROC curves + Figure 10")
print("="*60)

fig, axes = plt.subplots(2, 3, figsize=(18, 12), facecolor='#0d1117')
aucs = []
for ax, (cls_idx, cls_name) in zip(axes.flat, enumerate(le.classes_)):
    y_bin = (y_test == cls_idx).astype(int)
    if hasattr(best_model, 'predict_proba'):
        y_score = best_model.predict_proba(X_test)[:, cls_idx]
    else:
        y_score = (results[best_name]['y_pred'] == cls_idx).astype(float)
    fpr, tpr, _ = roc_curve(y_bin, y_score)
    roc_auc = auc(fpr, tpr)
    aucs.append(roc_auc)
    ax.plot(fpr, tpr, color=VARIANT_COLORS[cls_name], linewidth=2,
            label=f'AUC = {roc_auc:.3f}')
    ax.plot([0,1],[0,1],'--', color='#30363d', linewidth=1)
    ax.fill_between(fpr, tpr, alpha=0.15, color=VARIANT_COLORS[cls_name])
    ax.set_xlabel('FPR'); ax.set_ylabel('TPR')
    ax.set_title(f'ROC — {cls_name}', fontweight='bold', color=VARIANT_COLORS[cls_name])
    ax.legend(fontsize=10); ax.grid(alpha=0.2); ax.set_facecolor('#161b22')

mean_auc = np.mean(aucs)
fig.suptitle(f'ROC Curves — {best_name}  (Mean AUC = {mean_auc:.4f})',
             fontsize=15, fontweight='bold', color='#e6edf3')
plt.tight_layout()
plt.savefig(f'{OUT}/10_roc_curves.png', dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close()
print(f"  ✅ Saved: 10_roc_curves.png  |  Mean AUC = {mean_auc:.4f}")

# ── CELL 19: Feature Importance ───────────────────────────
print("\n" + "="*60)
print("  CELL 19 — Feature importance + Figure 11")
print("="*60)

if hasattr(best_model, 'feature_importances_'):
    importances = best_model.feature_importances_
else:
    # Use RF as fallback for importances
    rf_tmp = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_tmp.fit(X_train, y_train)
    importances = rf_tmp.feature_importances_

top_idx = np.argsort(importances)[::-1][:25]
top_names = [feat_names[i] for i in top_idx]
top_imps  = importances[top_idx]

dom_col_map = {
    'AA': '#79c0ff', 'Pos': '#bc8cff', 'Dom': '#56d364',
    'Total': '#f78166', 'Hydro': '#e3b341', 'AA_ent': '#58a6ff'
}
def get_feat_color(n):
    if n.startswith('Pos_'): return '#bc8cff'
    if n.startswith('Dom_'): return '#56d364'
    if n.startswith('AA_') and n != 'AA_entropy': return '#79c0ff'
    if n == 'Total_mutations': return '#f78166'
    if n == 'AA_entropy': return '#58a6ff'
    return '#e3b341'

feat_colors = [get_feat_color(n) for n in top_names]

fig, ax = plt.subplots(figsize=(12, 10), facecolor='#0d1117')
bars = ax.barh(range(25), top_imps[::-1], color=feat_colors[::-1], edgecolor='#0d1117', height=0.7)
ax.set_yticks(range(25)); ax.set_yticklabels(top_names[::-1], fontsize=9)
ax.set_xlabel('Feature Importance')
ax.set_title(f'Top 25 Feature Importances\n({best_name})', fontweight='bold')
ax.grid(axis='x', alpha=0.2); ax.set_facecolor('#161b22')
legend_patches = [
    mpatches.Patch(color='#bc8cff', label='Key position mutation'),
    mpatches.Patch(color='#56d364', label='Domain mutation count'),
    mpatches.Patch(color='#79c0ff', label='AA composition'),
    mpatches.Patch(color='#f78166', label='Total mutations'),
    mpatches.Patch(color='#58a6ff', label='Entropy'),
    mpatches.Patch(color='#e3b341', label='Physicochemical'),
]
ax.legend(handles=legend_patches, fontsize=8, loc='lower right')
plt.tight_layout()
plt.savefig(f'{OUT}/11_feature_importance.png', dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close()
print("  ✅ Saved: 11_feature_importance.png")

# ── CELL 20: K-means clustering ───────────────────────────
print("\n" + "="*60)
print("  CELL 20 — K-means clustering + Figure 12")
print("="*60)

from sklearn.metrics import silhouette_score

inertias, sil_scores = [], []
k_range = range(2, 10)
for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels_k = km.fit_predict(X_pca[:, :5])
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_pca[:, :5], labels_k))

best_k = k_range.start + np.argmax(sil_scores)
km_best = KMeans(n_clusters=best_k, random_state=42, n_init=10)
cluster_labels = km_best.fit_predict(X_pca[:, :5])
sil_best = max(sil_scores)
print(f"  Best K = {best_k}  |  Silhouette = {sil_best:.4f}")

fig, axes = plt.subplots(1, 3, figsize=(21, 7), facecolor='#0d1117')

ax = axes[0]
ax.plot(k_range, inertias, 'o-', color='#58a6ff', linewidth=2)
ax.set_xlabel('K'); ax.set_ylabel('Inertia')
ax.set_title('Elbow Curve', fontweight='bold')
ax.axvline(best_k, color='#e3b341', linestyle='--', label=f'Best K={best_k}')
ax.legend(); ax.grid(alpha=0.2); ax.set_facecolor('#161b22')

ax2 = axes[1]
ax2.plot(k_range, sil_scores, 'o-', color='#56d364', linewidth=2)
ax2.axvline(best_k, color='#e3b341', linestyle='--', label=f'Best K={best_k}')
ax2.set_xlabel('K'); ax2.set_ylabel('Silhouette Score')
ax2.set_title('Silhouette Analysis', fontweight='bold')
ax2.legend(); ax2.grid(alpha=0.2); ax2.set_facecolor('#161b22')

ax3 = axes[2]
cluster_colors = plt.cm.Set1(np.linspace(0, 1, best_k))
for ci in range(best_k):
    mask = cluster_labels == ci
    ax3.scatter(X_pca[mask, 0], X_pca[mask, 1], s=12, alpha=0.6,
                color=cluster_colors[ci], label=f'Cluster {ci+1}', edgecolors='none')
ax3.set_xlabel(f'PC1'); ax3.set_ylabel('PC2')
ax3.set_title(f'K-means Clusters (K={best_k})', fontweight='bold')
ax3.legend(fontsize=8, markerscale=2); ax3.grid(alpha=0.15); ax3.set_facecolor('#161b22')

fig.suptitle('K-means Clustering Validation',
             fontsize=16, fontweight='bold', color='#e6edf3')
plt.tight_layout()
plt.savefig(f'{OUT}/12_kmeans_clustering.png', dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close()
print("  ✅ Saved: 12_kmeans_clustering.png")

# ── CELL 21: Shannon Entropy ──────────────────────────────
print("\n" + "="*60)
print("  CELL 21 — Shannon entropy + Figure 13")
print("="*60)

entropy_data = {}
entropy_stats = {}
for v in variants_list:
    seqs = df[df['variant'] == v]['seq'].tolist()
    pos_entropy = []
    for pos in range(REF_LEN):
        col = [s[pos] for s in seqs if pos < len(s) and s[pos] != 'X']
        if len(col) < 5:
            pos_entropy.append(0.0)
            continue
        counts = Counter(col)
        total = sum(counts.values())
        probs = [c/total for c in counts.values()]
        ent = -sum(p * np.log(p+1e-10) for p in probs)
        pos_entropy.append(ent)
    entropy_data[v] = pos_entropy
    arr = np.array(pos_entropy)
    q90 = np.percentile(arr, 90)
    entropy_stats[v] = {
        'mean': np.mean(arr), 'std': np.std(arr),
        'max': np.max(arr), 'variable_frac': np.mean(arr > 0.01),
        'high_ent_positions': int(np.sum(arr > q90))
    }
    print(f"  {v:<15}: mean entropy = {entropy_stats[v]['mean']:.4f}  "
          f"max = {entropy_stats[v]['max']:.4f}")

# Kruskal-Wallis test on entropy values
kw_stat, kw_p = kruskal(*[entropy_data[v] for v in variants_list])
print(f"\n  Kruskal-Wallis: H={kw_stat:.4f}  p={kw_p:.4e}  "
      f"{'SIGNIFICANT ✅' if kw_p < 0.05 else 'Not significant'}")

fig, axes = plt.subplots(2, 2, figsize=(18, 12), facecolor='#0d1117')

# Entropy profile
ax = axes[0, 0]
for v in variants_list:
    ax.plot(range(1, REF_LEN+1), entropy_data[v],
            color=VARIANT_COLORS[v], alpha=0.6, linewidth=0.8, label=v)
for dom, (s, e) in DOMAINS.items():
    ax.axvspan(s, e, alpha=0.05, color='white')
    ax.text((s+e)/2, ax.get_ylim()[1]*0.9 if ax.get_ylim()[1] > 0 else 0.5,
            dom, ha='center', fontsize=7, color='#adbac7')
ax.set_xlabel('Spike position'); ax.set_ylabel('Shannon entropy (nats)')
ax.set_title('Positional Entropy Profile', fontweight='bold')
ax.legend(fontsize=7); ax.grid(alpha=0.2); ax.set_facecolor('#161b22')

# Mean entropy per variant
ax2 = axes[0, 1]
means = [entropy_stats[v]['mean'] for v in variants_list]
stds  = [entropy_stats[v]['std']  for v in variants_list]
bars = ax2.bar(variants_list, means, yerr=stds,
               color=[VARIANT_COLORS[v] for v in variants_list],
               edgecolor='#0d1117', capsize=4,
               error_kw={'ecolor':'#adbac7', 'linewidth':1.5})
for bar, val in zip(bars, means):
    ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.0005,
             f'{val:.4f}', ha='center', fontsize=8, color='#e6edf3', fontweight='bold')
ax2.set_ylabel('Mean Shannon entropy'); ax2.set_title('Mean Entropy per Variant', fontweight='bold')
ax2.tick_params(axis='x', rotation=35); ax2.grid(axis='y', alpha=0.2); ax2.set_facecolor('#161b22')

# Domain entropy heatmap
ax3 = axes[1, 0]
dom_ent = {}
for v in variants_list:
    dom_ent[v] = {}
    for dom, (s, e) in DOMAINS.items():
        dom_ent[v][dom] = np.mean(entropy_data[v][s-1:e])
df_dom_ent = pd.DataFrame(dom_ent).T
cmap_ent = LinearSegmentedColormap.from_list('ent', ['#161b22','#1f6feb','#bc8cff','#f78166'])
sns.heatmap(df_dom_ent, ax=ax3, cmap=cmap_ent, annot=True, fmt='.3f',
            annot_kws={'size': 8, 'weight': 'bold'},
            linewidths=0.4, linecolor='#0d1117',
            cbar_kws={'label': 'Mean entropy (nats)'})
ax3.set_title('Domain-Level Entropy Heatmap', fontweight='bold')
ax3.tick_params(colors='#e6edf3', labelsize=8, rotation=30)

# Top variable positions
ax4 = axes[1, 1]
mean_ent = np.mean([entropy_data[v] for v in variants_list], axis=0)
top20_idx = np.argsort(mean_ent)[::-1][:20]
top20_pos  = [i+1 for i in top20_idx]
top20_ents = [mean_ent[i] for i in top20_idx]
dom_col_map2 = {'NTD':'#1f6feb','RBD':'#388bfd','RBM':'#bc8cff','FCS':'#f78166',
                'FP':'#e3b341','HR1':'#56d364','TM':'#58a6ff','Other':'#adbac7'}
bar_colors = [dom_col_map2.get(get_domain(p), '#adbac7') for p in top20_pos]
ax4.barh([f'Pos {p} ({get_domain(p)})' for p in top20_pos][::-1],
         top20_ents[::-1], color=bar_colors[::-1], edgecolor='#0d1117', height=0.7)
ax4.set_xlabel('Mean Shannon entropy')
ax4.set_title('Top 20 Most Variable Positions', fontweight='bold')
ax4.grid(axis='x', alpha=0.2); ax4.set_facecolor('#161b22')
ax4.tick_params(labelsize=7.5)

fig.suptitle('Shannon Entropy — Sequence Diversity Analysis',
             fontsize=15, fontweight='bold', color='#e6edf3')
plt.tight_layout()
plt.savefig(f'{OUT}/13_shannon_entropy_full.png', dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close()
print("  ✅ Saved: 13_shannon_entropy_full.png")

# ── CELL 22: Final summary dashboard ──────────────────────
print("\n" + "="*60)
print("  CELL 22 — Summary dashboard + Figure 14")
print("="*60)

fig = plt.figure(figsize=(22, 14), facecolor='#0d1117')
gs  = gridspec.GridSpec(3, 4, figure=fig, hspace=0.55, wspace=0.4)

# 1. Sequence counts
ax1 = fig.add_subplot(gs[0, 0])
counts_plot = df['variant'].value_counts()
ax1.barh(counts_plot.index, counts_plot.values,
         color=[VARIANT_COLORS[v] for v in counts_plot.index], edgecolor='#0d1117')
ax1.set_title('Dataset Size', fontweight='bold', fontsize=10)
ax1.set_xlabel('Sequences'); ax1.grid(axis='x', alpha=0.2); ax1.set_facecolor('#161b22')
ax1.tick_params(labelsize=8)

# 2. Mean mutation counts
ax2 = fig.add_subplot(gs[0, 1])
means_m = [mutation_results[v]['mean_mut'] for v in variants_list]
stds_m  = [mutation_results[v]['std_mut']  for v in variants_list]
bars_m  = ax2.bar(variants_list, means_m, yerr=stds_m,
                  color=[VARIANT_COLORS[v] for v in variants_list],
                  error_kw={'ecolor':'#aaa','capsize':3}, edgecolor='#0d1117')
ax2.set_title('Mean Mutations\nvs Alpha Reference', fontweight='bold', fontsize=10)
ax2.set_ylabel('Mutations'); ax2.tick_params(axis='x', rotation=40, labelsize=8)
ax2.grid(axis='y', alpha=0.2); ax2.set_facecolor('#161b22')

# 3. Model accuracy summary
ax3 = fig.add_subplot(gs[0, 2])
accs_s = [results[m]['acc']*100 for m in results]
cols3  = ['#1f6feb','#f78166','#56d364','#e3b341']
b3 = ax3.barh(list(results.keys()), accs_s, color=cols3, edgecolor='#0d1117')
for bar, v in zip(b3, accs_s):
    ax3.text(bar.get_width()+0.2, bar.get_y()+bar.get_height()/2,
             f'{v:.1f}%', va='center', fontsize=8, color='#e6edf3')
ax3.set_xlabel('Test Accuracy (%)'); ax3.set_xlim(0, 105)
ax3.set_title('ML Model Accuracy', fontweight='bold', fontsize=10)
ax3.grid(axis='x', alpha=0.2); ax3.set_facecolor('#161b22'); ax3.tick_params(labelsize=8)

# 4. Per-class F1
ax4 = fig.add_subplot(gs[0, 3])
f1_per_class = f1_score(y_test, y_pred_best, average=None)
ax4.bar(le.classes_, f1_per_class, color=[VARIANT_COLORS[v] for v in le.classes_], edgecolor='#0d1117')
ax4.set_title(f'Per-class F1\n({best_name})', fontweight='bold', fontsize=10)
ax4.set_ylabel('F1 Score'); ax4.set_ylim(0, 1.1)
ax4.tick_params(axis='x', rotation=40, labelsize=8)
ax4.grid(axis='y', alpha=0.2); ax4.set_facecolor('#161b22')

# 5. PCA scatter
ax5 = fig.add_subplot(gs[1, :2])
for v in variants_list:
    mask = np.array(feat_labels) == v
    ax5.scatter(X_pca[mask, 0], X_pca[mask, 1], s=10, alpha=0.5,
                c=VARIANT_COLORS[v], label=v, edgecolors='none')
ax5.set_title('PCA — Variant Separation', fontweight='bold', fontsize=10)
ax5.set_xlabel('PC1'); ax5.set_ylabel('PC2')
ax5.legend(fontsize=7, markerscale=2); ax5.grid(alpha=0.15); ax5.set_facecolor('#161b22')

# 6. Confusion matrix
ax6 = fig.add_subplot(gs[1, 2:])
cm_norm = confusion_matrix(y_test, y_pred_best, normalize='true')
cmap_cm2 = LinearSegmentedColormap.from_list('cm2', ['#161b22','#1f6feb','#bc8cff'])
sns.heatmap(cm_norm, ax=ax6, annot=True, fmt='.2f', cmap=cmap_cm2,
            xticklabels=le.classes_, yticklabels=le.classes_,
            linewidths=0.3, linecolor='#0d1117', cbar=False, annot_kws={'size': 8})
ax6.set_title('Normalised Confusion Matrix', fontweight='bold', fontsize=10)
ax6.tick_params(colors='#e6edf3', labelsize=8, rotation=30)

# 7. Summary text
ax7 = fig.add_subplot(gs[2, :])
ax7.axis('off')
most_mutated = max(mutation_results, key=lambda v: mutation_results[v]['mean_mut'])
wf1 = f1_score(y_test, y_pred_best, average='weighted') * 100
n_pcs_85 = np.argmax(np.cumsum(pca.explained_variance_ratio_) >= 0.85) + 1
summary_text = (
    f"  📊 Total Sequences     : {len(df):,}     "
    f"🧬 Variants: {', '.join(le.classes_)}\n"
    f"  🔬 Features            : {X_scaled.shape[1]}     "
    f"🏆 Best Model: {best_name}\n"
    f"  ✅ Test Accuracy       : {results[best_name]['acc']*100:.2f}%     "
    f"✅ CV Accuracy: {results[best_name]['cv_acc']*100:.2f}%\n"
    f"  ✅ Weighted F1         : {wf1:.2f}%     "
    f"📈 Mean AUC: {mean_auc:.4f}\n"
    f"  🧩 Optimal K (clusters): {best_k}     "
    f"🔵 Silhouette: {sil_best:.4f}\n"
    f"  🌍 Most Mutated Variant: {most_mutated}  "
    f"({mutation_results[most_mutated]['mean_mut']:.1f} mutations/seq)\n"
    f"  📉 KW Entropy Test     : H={kw_stat:.2f}, p={kw_p:.2e}  "
    f"{'✅ SIGNIFICANT' if kw_p < 0.05 else '— not significant'}"
)
ax7.text(0.02, 0.95, summary_text, transform=ax7.transAxes, va='top', fontsize=11,
         color='#e6edf3', fontfamily='monospace',
         bbox=dict(facecolor='#161b22', edgecolor='#1f6feb',
                   boxstyle='round,pad=0.6', linewidth=1.5))

fig.suptitle('SARS-CoV-2 Genomic Evolution — Project Summary Dashboard',
             fontsize=16, fontweight='bold', color='#e6edf3', y=1.01)
plt.savefig(f'{OUT}/14_summary_dashboard.png', dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close()
print("  ✅ Saved: 14_summary_dashboard.png")

# ── CELL 23: CSV Exports ───────────────────────────────────
print("\n" + "="*60)
print("  CELL 23 — Exporting CSVs")
print("="*60)

# Mutation summary
mut_summary = pd.DataFrame([{
    'Variant': v, 'Mean_Mutations': mutation_results[v]['mean_mut'],
    'Std_Mutations': mutation_results[v]['std_mut'],
    'Median_Mutations': mutation_results[v]['median_mut'],
    'Max_Mutations': max(mutation_results[v]['mut_per_seq']),
    'Lineage': VARIANT_META[v]['lineage'], 'Origin': VARIANT_META[v]['origin']
} for v in variants_list])
mut_summary.to_csv(f'{OUT}/mutation_summary.csv', index=False)

# Model results
model_df = pd.DataFrame([{
    'Model': m, 'Test_Accuracy': results[m]['acc'],
    'CV_Accuracy': results[m]['cv_acc'], 'CV_Std': results[m]['cv_std'],
    'Training_Time_s': results[m]['time']
} for m in results])
model_df.to_csv(f'{OUT}/model_results.csv', index=False)

# Entropy summary
ent_stats_df = pd.DataFrame(entropy_stats).T
ent_stats_df.to_csv(f'{OUT}/shannon_entropy_summary.csv')

# Top variable positions
top20_df = pd.DataFrame({'Position': top20_pos, 'Mean_Entropy': top20_ents,
                         'Domain': [get_domain(p) for p in top20_pos]})
top20_df.to_csv(f'{OUT}/top20_variable_positions.csv', index=False)

# AA composition
df_comp.to_csv(f'{OUT}/aa_composition.csv')

print("  ✅ mutation_summary.csv")
print("  ✅ model_results.csv")
print("  ✅ shannon_entropy_summary.csv")
print("  ✅ top20_variable_positions.csv")
print("  ✅ aa_composition.csv")
print("  ✅ spike_features.csv")

# ── FINAL SUMMARY ─────────────────────────────────────────
print("\n" + "="*60)
print("  ANALYSIS COMPLETE")
print("="*60)
print(f"\n  Dataset    : {len(df):,} sequences across 6 variants")
print(f"  Features   : {X_scaled.shape[1]} per sequence")
print(f"  Best Model : {best_name}  ({results[best_name]['acc']*100:.2f}% test accuracy)")
print(f"  CV Score   : {results[best_name]['cv_acc']*100:.2f}% ± {results[best_name]['cv_std']*100:.2f}%")
print(f"  Mean AUC   : {mean_auc:.4f}")
print(f"  Most mutated variant: {most_mutated} ({mutation_results[most_mutated]['mean_mut']:.1f} mutations/seq)")
print(f"\n  Figures saved to: {OUT}/")
print(f"  CSVs saved to:    {OUT}/")
print("\n  🎉 Done!\n")
