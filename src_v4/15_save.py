# ============================================================================
# Cell 15 — save the two summary tables next to the raw .pt/.csv on Drive,
# and plot each transform's gain over the FormatSpread control per subset.
# ============================================================================
import matplotlib.pyplot as plt
FIT.to_csv(os.path.join(DRIVE_DIR, TAG + ".fit_table.csv"), index=False)
LATENT.to_csv(os.path.join(DRIVE_DIR, TAG + ".latent_table.csv"), index=False)
if len(PROBE): PROBE.to_csv(os.path.join(DRIVE_DIR, TAG + ".question_probe.csv"), index=False)
if "ROT" in dir() and len(ROT): ROT.to_csv(os.path.join(DRIVE_DIR, TAG + ".rotation.csv"), index=False)
if "PRIDE" in dir() and len(PRIDE): PRIDE.to_csv(os.path.join(DRIVE_DIR, TAG + ".pride.csv"), index=False)
if "FS" in dir() and len(FS): FS.to_csv(os.path.join(DRIVE_DIR, TAG + ".formatspread.csv"))
FIT_CM.to_csv(os.path.join(DRIVE_DIR, TAG + ".fit_table_codemmlu_parser.csv"), index=False)
HEALTH.groupby(["subset", "variant"]).mean(numeric_only=True).to_csv(os.path.join(DRIVE_DIR, TAG + ".health.csv"))
print("Saved:", TAG + ".fit_table.csv,", TAG + ".latent_table.csv in", DRIVE_DIR)

piv = FIT[FIT["transform"] != "ctrl_formatspread"].pivot_table(index="subset", columns="transform", values="vs_ctrl")
piv = piv.reindex([s for s in SUBSETS if s in piv.index])
fig, ax = plt.subplots(figsize=(10, 4.5))
piv.plot.bar(ax=ax, width=0.8)
ax.axhline(0, color="black", lw=0.8)
ax.set_ylabel("accuracy gain over FormatSpread control")
ax.set_title(f"{MODELS[MODEL_KEY]['id']} on CodeMMLU ({N_PER_SUBSET} questions per subset)")
ax.legend(fontsize=8, ncol=3); plt.xticks(rotation=30, ha="right"); plt.tight_layout(); plt.show()
