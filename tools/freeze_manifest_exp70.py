"""Build FREEZE_MANIFEST_exp70.json: SHA-256 of every file the declared run of experiment 70 depends on, and the
software environment. Run once, after DECLARATION_exp70.md is final and committed and after
`python3 analysis/exp70_reading.py --input-ceiling` has written results/exp70_input_ceiling.json. The authors then post
the declaration, this manifest and its own SHA-256 publicly, with a date, before any declared run.
exp70_declared_tests.py, exp70d_controller_rescoring.py and exp70f_foreign_ceilings.py refuse to run if any listed
file has changed.
After it runs, commit the manifest and FREEZE_ENV_exp70.txt and tag that commit (the script prints the commands).
"""
import glob, hashlib, json, os, platform, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATTERNS = ["DECLARATION_exp70.md", "gabaswitch/*.py", "experiments/_common.py", "experiments/exp45_multiseed_bank.py",
            "experiments/exp50_observability.py", "experiments/exp70_declared_tests.py",
            "experiments/exp70d_controller_rescoring.py", "analysis/exp70_reading.py", "analysis/exp70f_foreign_ceilings.py",
            "analysis/exp57_foreign_bonoclopath.py", "analysis/foreign/*.py", "tools/test_exp70_reading.py", "tools/rerun_five_seeds.py", "experiments/exp70x_additions.py",
            "analysis/exp70_ledger.py", "analysis/exp70s_secondary_reading.py", "tools/exp70_clamp_pilot.py",
            "tools/test_exp70_secondary.py", "tools/check_core_unchanged.py", "tools/fill_manuscript_exp70.py",
            "tools/test_fill_manuscript_exp70.py", "tools/make_figures_exp70.py", "tools/make_tables_exp70.py",
            "tools/test_make_figures_exp70.py", "MANUSCRIPT_SREP.md", "SUPPLEMENTARY_INFORMATION_SREP.md", "COVER_LETTER_SREP.md",
            "docs/EXP70_OUTPUTS.md", "data/chloride_switch_pooled_timing.json", "results/exp70_clamp_pilot.json",
            "results/exp70_ledger_forecast.json",
            "data/brainspan_chloride/brainspan_chloride_genes.csv", "results/exp45_multiseed_bank.json",
            "results/exp50_observability.json", "results/exp57_foreign_bonoclopath.json",
            "results/exp57_devlength_selection.json", "results/exp70_input_ceiling.json", "FREEZE_ENV_exp70.txt"]
MODELDB = os.path.join(os.path.dirname(ROOT), "public_data", "modeldb")
EXTERNAL = [f"{MODELDB}/modeldb_249706.zip", f"{MODELDB}/extracted/Bono_Clopath2019/params/model_params.txt",
            f"{MODELDB}/extracted/Bono_Clopath2019/params/plast_params.txt",
            f"{MODELDB}/extracted/Bono_Clopath2019/Network_Figures/run_fig6_fase1_preCP.py",
            f"{MODELDB}/extracted/Bono_Clopath2019/Network_Figures/run_fig6_fase1_adult.py"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    os.chdir(ROOT)
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip()
    if dirty:
        sys.exit("commit the tracked changes first:\n" + dirty)
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "unknown")
    with open("FREEZE_ENV_exp70.txt", "w") as fh:
        fh.write(f"python {sys.version.split()[0]} ({sys.executable})\nplatform {platform.platform()}\ncpu {cpu}\n\n{freeze}")
    files = {}
    for pat in PATTERNS:
        hits = sorted(glob.glob(pat))
        if not hits:
            sys.exit(f"missing: {pat}")
        for p in hits:
            files[p] = sha256(p)
    missing = [p for p in EXTERNAL if not os.path.exists(p)]
    if missing:
        sys.exit(f"missing external file(s): {missing}")
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    man = {"what": "Freeze manifest for experiment 70 (DECLARATION_exp70.md)", "git_head_at_freeze": head,
           "cpu": cpu, "python": sys.version.split()[0], "files": files,
           "external_files": {p: sha256(p) for p in EXTERNAL}}
    with open("FREEZE_MANIFEST_exp70.json", "w") as fh:
        json.dump(man, fh, indent=1)
    print(f"wrote FREEZE_MANIFEST_exp70.json: {len(files)} files + {len(EXTERNAL)} external; "
          f"manifest sha256 {sha256('FREEZE_MANIFEST_exp70.json')}")
    print("next, so that a fresh clone can run (the declared run and the five-seed re-run both start from one):\n"
          "  git add FREEZE_MANIFEST_exp70.json FREEZE_ENV_exp70.txt\n"
          "  git commit -m 'Freeze manifest for experiment 70'\n"
          "  git tag -a exp70-freeze -m 'Experiment 70 freeze'")


if __name__ == "__main__":
    main()
