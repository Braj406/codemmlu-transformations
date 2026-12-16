"""CPU stub test for boost/methods/m5_lora.py (synthetic data only; touches no results file).
python boost/methods/test_m5_lora.py"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m5_lora as M  # noqa: E402
import m5_lora_noaug, m5_lora_lm, m5_lora_noexec  # noqa: E402,F401


def synth(n=50, seed=0):
    r = np.random.default_rng(seed)
    n_opt = r.choice([2, 4, 5], size=n).astype(np.int16)
    s = r.normal(size=(n, 10)).astype(np.float32)
    s[np.arange(10)[None, :] >= n_opt[:, None]] = -np.inf
    lp = s - np.logaddexp.reduce(np.where(np.isfinite(s), s, -np.inf), axis=1, keepdims=True)
    gold = np.array([r.integers(0, k) for k in n_opt], dtype=np.int16)
    return {"letter_logp": lp.astype(np.float32), "n_opt": n_opt, "gold": gold}


def main():
    F = synth()
    st = M.fit(F, F["gold"], {"model": "qwen05", "tag": "__nonexistent_tag__"})
    assert st["selected"] is None and st["dev_record"] is None
    pred, prob = M.predict(st, F)
    assert pred.shape == (50,) and prob.shape == (50, 5)
    assert (pred < F["n_opt"]).all(), "prediction outside valid letters"
    assert np.allclose(prob.sum(1), 1, atol=1e-5)
    assert (pred == np.nanargmax(np.where(np.isfinite(F["letter_logp"]), F["letter_logp"], -np.inf), 1)).all()
    assert abs(st["train_acc"] - (pred == F["gold"]).mean()) < 1e-12
    lo, hi = M._cluster_boot(np.r_[np.ones(30), np.zeros(20)], [f"g{i // 2}" for i in range(50)], n=500)
    assert 0 <= lo <= 0.6 <= hi <= 1
    print("test_m5_lora: PASS")


if __name__ == "__main__":
    main()
