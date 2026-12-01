import sys, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
sys.path.insert(0, '/home/claude/Drowsiness_Detection')
import demo_states as d, config as C
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif', 'DejaVu Serif'], 'font.size': 8, 'axes.linewidth': 0.6,
                     'pdf.fonttype': 42})
COL = {'ALERT': '#2E9E6B', 'TIRED': '#E0A21A', 'DROWSY': '#E4572E', 'SLEEPY': '#B3202A', 'RECOVERY': '#3B82C4'}

# ---------------- Fig 1: architecture (two-column width) ----------------
fig, ax = plt.subplots(figsize=(7.1, 1.75)); ax.set_xlim(0, 103); ax.set_ylim(0, 25); ax.axis('off')
blocks = [('Webcam', '640x480,\nsampled to 10 fps'), ('Face Mesh', 'pretrained\nlandmarks'), ('Features', 'EAR, MAR,\nhead pose'),
          ('Calibration', '8 s baseline\nper driver'), ('Decision', 'rules + 3 s window\n(+ RF / LSTM)'), ('Warning', 'banner, sound,\nsession log')]
w, gap = 14.2, 2.96
for i, (t, s) in enumerate(blocks):
    x = 1 + i * (w + gap)
    ax.add_patch(FancyBboxPatch((x, 5), w, 15, boxstyle='round,pad=0.3,rounding_size=1.2', fc='#EAF2FB' if i != 4 else '#FFF3D6', ec='#1F3A5F', lw=0.8))
    ax.text(x + w / 2, 16.3, t, ha='center', va='center', fontweight='bold', fontsize=8.5)
    ax.text(x + w / 2, 9.8, s, ha='center', va='center', fontsize=7)
    if i < 5: ax.add_patch(FancyArrowPatch((x + w + 0.4, 12.5), (x + w + gap - 0.4, 12.5), arrowstyle='-|>', mutation_scale=8, lw=0.9, color='#1F3A5F'))
ax.text(51.5, 1.2, 'Everything after the pretrained landmark model is our own work; only extracted numbers are stored, never video.', ha='center', fontsize=7, style='italic')
fig.savefig('figs/fig_arch.pdf', bbox_inches='tight'); plt.close(fig)

# ---------------- Fig 2: recovery timeline (single column) ----------------
fig, ax = plt.subplots(figsize=(3.45, 1.8)); ax.set_xlim(-0.35, 4.0); ax.set_ylim(-1.45, 2.75); ax.axis('off')
ax.plot([0, 3.7], [0.6, 0.6], color='#777', lw=1.5)
ev = [(0.0, 'eyes close', '#777', 1.0), (1.0, 'DROWSY: warning on', COL['DROWSY'], 1.9), (1.6, 'eyes reopen', '#777', 1.0), (2.0, 'RECOVERY: sound off', COL['RECOVERY'], 1.9), (3.1, 'ALERT', COL['ALERT'], 1.0)]
for x, t_, c, y in ev:
    ax.plot([x], [0.6], 'o', ms=6, color=c); ax.plot([x, x], [0.72, y - 0.05], color=c, lw=0.6)
    ax.text(x + (-0.05 if t_.startswith('DROWSY') else (0.05 if t_.startswith('RECOVERY') else 0)), y, t_, ha=('right' if t_.startswith('DROWSY') else ('left' if t_.startswith('RECOVERY') else 'center')), va='bottom', fontsize=6.4)
ax.annotate('', xy=(1.0, 0.0), xytext=(0.0, 0.0), arrowprops=dict(arrowstyle='<->', lw=0.7)); ax.text(0.5, -0.38, '1.0 s closed', ha='center', fontsize=6.2)
ax.annotate('', xy=(2.0, -0.7), xytext=(1.6, -0.7), arrowprops=dict(arrowstyle='<->', lw=0.7)); ax.text(1.8, -1.08, '0.4 s', ha='center', fontsize=6.2)
ax.annotate('', xy=(3.1, 0.0), xytext=(1.6, 0.0), arrowprops=dict(arrowstyle='<->', lw=0.7)); ax.text(2.35, -0.38, '1.5 s to ALERT', ha='center', fontsize=6.2)
fig.savefig('figs/fig_recovery_timeline.pdf', bbox_inches='tight'); plt.close(fig)

# ---------------- Fig 3: before / after (single column) ----------------
fig, ax = plt.subplots(figsize=(3.45, 2.1))
cats = ['sound off\n(1.6 s closure)', 'ALERT\n(1.6 s closure)', 'sound off\n(3 s closure)', 'ALERT\n(3 s closure)']
before, after = [10.0, 20.1, 16.0, 26.1], [0.4, 1.5, 0.4, 1.5]; x = np.arange(4); bw = 0.38
b1 = ax.bar(x - bw / 2, before, bw, color='#C0504D', label='before'); b2 = ax.bar(x + bw / 2, after, bw, color='#2E9E6B', label='after')
for b in list(b1) + list(b2): ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, '%.1f' % b.get_height(), ha='center', fontsize=6.5)
ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=6.5); ax.set_ylabel('seconds after the eyes reopen'); ax.set_ylim(0, 31); ax.legend(frameon=False, fontsize=7, loc='upper left')
for s in ('top', 'right'): ax.spines[s].set_visible(False)
fig.savefig('figs/fig_recovery_bars.pdf', bbox_inches='tight'); plt.close(fig)

# ---------------- Fig 4: replay of the team's own recording (two-column width) ----------------
z = np.load('/tmp/user_zip/safedrive_ai/safedrive_ai/features_test/v0000.npz'); F = z['feats']
e = d.Engine(); e.calibrate([F[i] for i in range(50)]); base = e.base['ear']
t = np.arange(len(F)) / C.SAMPLE_FPS; ratio = F[:, 2] / base; states, trans, prev = [], [], 'ALERT'
for i, f in enumerate(F):
    if i < 50: states.append(None); continue
    m = e.update(f, i / C.SAMPLE_FPS); states.append(m['state'])
    if m['state'] != prev: trans.append((round(i / C.SAMPLE_FPS, 1), prev, m['state'], round(m['closure'], 1))); prev = m['state']
fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.1, 2.3), gridspec_kw={'height_ratios': [3, 0.7], 'hspace': 0.12}, sharex=True)
a1.plot(t, ratio, color='#1F3A5F', lw=0.9); a1.axhline(0.6, color='#C0504D', ls='--', lw=0.7); a1.axhline(0.7, color='#2E9E6B', ls='--', lw=0.7)
bb = dict(fc='white', ec='none', pad=0.6, alpha=0.9)
a1.text(t[-1], 0.46, 'closed < 0.60', ha='right', fontsize=6.5, color='#C0504D', bbox=bb); a1.text(t[-1], 0.76, 'naturally open >= 0.70', ha='right', fontsize=6.5, color='#2E9E6B', bbox=bb)
a1.axvspan(0, 5, color='#DDDDDD', alpha=0.6); a1.text(2.5, 1.2, 'calibration', ha='center', fontsize=6.5)
a1.set_ylabel('EAR / baseline'); a1.set_ylim(-0.05, 1.4); a1.tick_params(labelbottom=False)
for s in ('top', 'right'): a1.spines[s].set_visible(False)
for i, st in enumerate(states):
    if st: a2.axvspan(t[i], t[i] + 0.1, color=COL[st], lw=0)
a2.set_yticks([]); a2.set_xlabel('time (s)'); a2.set_xlim(0, t[-1])
import matplotlib.patches as mp
a2.legend(handles=[mp.Patch(color=COL[k], label=k) for k in COL], ncol=5, frameon=False, fontsize=6.5, loc='upper center', bbox_to_anchor=(0.5, -0.9))
for s in ('top', 'right', 'left'): a2.spines[s].set_visible(False)
fig.savefig('figs/fig_replay.pdf', bbox_inches='tight'); plt.close(fig)
closed = ratio < 0.6; runs, c, st0 = [], 0, 0
for i, x_ in enumerate(closed):
    if x_:
        if c == 0: st0 = i
        c += 1
    elif c: runs.append((round(st0 / 10, 1), round(c / 10, 1))); c = 0
if c: runs.append((round(st0 / 10, 1), round(c / 10, 1)))
print('baseline EAR %.3f' % base, '| frames', len(F), '| duration %.1f s' % t[-1], '| face found %.0f%%' % (100 * F[:, 7].mean()))
print('closure episodes (start s, length s):', runs); print('transitions:', trans)
