# ============================================================================
# Cell 15 — save the two summary tables next to the raw .pt/.csv on Drive,
# and plot vote@k gain over control per subset.
# ============================================================================
import matplotlib.pyplot as plt
FIT.to_csv(os.path.join(DRIVE_DIR, TAG + ".fit_table.csv"), index=False)
LATENT.to_csv(os.path.join(DRIVE_DIR, TAG + ".latent_table.csv"), index=False)
if len(PROBE): PROBE.to_csv(os.path.join(DRIVE_DIR, TAG + ".question_probe.csv"), index=False)
if "ROT" in dir() and len(ROT): ROT.to_csv(os.path.join(DRIVE_DIR, TAG + ".rotation.csv"), index=False)
print("Saved:", TAG + ".fit_table.csv,", TAG + ".latent_table.csv in", DRIVE_DIR)

piv = FIT[FIT["transform"] != "ctrl_format_jitter"].pivot_table(index="subset", columns="transform", values="vs_ctrl")
piv = piv.reindex([s for s in SUBSETS if s in piv.index])
fig, ax = plt.subplots(figsize=(10, 4.5))
piv.plot.bar(ax=ax, width=0.8)
ax.axhline(0, color="black", lw=0.8)
ax.set_ylabel("vote@k accuracy gain over jitter control")
ax.set_title(f"{MODELS[MODEL_KEY]['id']} on CodeMMLU ({N_PER_SUBSET} questions per subset)")
ax.legend(fontsize=8, ncol=3); plt.xticks(rotation=30, ha="right"); plt.tight_layout(); plt.show()
