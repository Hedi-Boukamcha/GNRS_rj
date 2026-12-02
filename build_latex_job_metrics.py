# build_latex_job_metrics.py
# Nouvelle version des tables (réunion) : la colonne Delta wT_j^E est remplacée par des métriques PAR JOB,
# en séparant les jobs existants (E) selon leur retard initial :
#   - Z : T_j^init = 0  (à l'heure avant acceptation)
#   - P : T_j^init > 0  (déjà en retard avant acceptation)
# Retards NON pondérés (T_j). Une ligne = une instance ; Min / Avg / Max pris sur les jobs E du groupe.
#   - groupe Z : r_j = 100 * T_j^final / d_j
#   - groupe P : r_j = 100 * (T_j^final - T_j^init) / T_j^init
#   - critère indiv : en plus, % de jobs détériorés du groupe (T_j^final > T_j^init)
# Avg = moyenne des r_j sur les jobs du groupe (pas un ratio de sommes).
#
# Entrée  : <analysis_root>/<size>/delta_x/<scenario>/instance_k_tier/order_2_acceptance_analysis.csv
# Sorties (NOUVEAUX noms, les anciennes tables ne sont pas écrasées) :
#   <analysis_root>/results_by_size/csv/job_metrics_<size>.csv                         (toutes les instances)
#   <analysis_root>/results_by_size/latex_by_size/results_jobs_<method>_<size>_<zero|late>.tex
#
# Exemples :
#   python3 build_latex_job_metrics.py                                  # v3 no_cmax, beta 0.1/0.2, total/indiv, M et L
#   python3 build_latex_job_metrics.py --roots analysis_paired_v3_no_cmax_beta_0_1/indiv --sizes m
#   python3 build_latex_job_metrics.py --out_dir /chemin/test             # écrit ailleurs (test)
# Packages LaTeX requis : booktabs, longtable
import argparse
import re
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_ROOTS = sorted(str(d.relative_to(REPO_ROOT)) for d in REPO_ROOT.glob("analysis_paired_v3_no_cmax_beta_*/*")
                       if d.is_dir() and d.name in ("total", "indiv"))

SIZE_LABEL = {"s": "Small", "m": "Medium", "l": "Large", "xl": "X-Large"}
TIER_ORDER = ["early", "middle", "late"]
TIER_LABEL = {"early": "Early", "middle": "Middle", "late": "Late"}
SCENARIO_ORDER = ["same_costs_5_5", "diff_costs_5_5", "same_costs_3_7", "diff_costs_3_7", "same_costs_7_3", "diff_costs_7_3"]
# OLD : "Same costs, E/N 5/5", ... ; NEW : proportions E / N en pourcentage
SCENARIO_LABEL = {
    "same_costs_5_5": r"Same costs, E 50\,\% / N 50\,\%", "diff_costs_5_5": r"Diff. costs, E 50\,\% / N 50\,\%",
    "same_costs_3_7": r"Same costs, E 30\,\% / N 70\,\%", "diff_costs_3_7": r"Diff. costs, E 30\,\% / N 70\,\%",
    "same_costs_7_3": r"Same costs, E 70\,\% / N 30\,\%", "diff_costs_7_3": r"Diff. costs, E 70\,\% / N 30\,\%",
}
CRITERION_LABEL = {"total": "total E criterion", "indiv": "individual E criterion"}
GROUP_LABEL = {"zero": r"existing jobs with $T_j^{\mathrm{init}}=0$", "late": r"existing jobs with $T_j^{\mathrm{init}}>0$"}
INSTANCE_RE = re.compile(r"instance_(\d+)_(early|middle|late)$")
EPS = 1e-9


def group_metrics(jobs: pd.DataFrame, group: str) -> dict:
    """Métriques d'un groupe (zero | late) pour les jobs E d'une instance."""
    g = jobs[jobs.Tj_initial <= EPS] if group == "zero" else jobs[jobs.Tj_initial > EPS]
    if g.empty:
        return {"n": 0, "n_E": len(jobs), "n_det": 0, "pct_det": None, "min": None, "avg": None, "max": None,
                "min_abs": None, "max_abs": None}
    if group == "zero":
        r = 100 * g.Tj_final / g.dj
    else:
        r = 100 * (g.Tj_final - g.Tj_initial) / g.Tj_initial
    det = (g.Tj_final > g.Tj_initial + EPS).sum()
    # OLD : "pct_det": 100 * det / len(g)  (par rapport aux jobs du groupe)
    # NEW : par rapport à TOUS les jobs E de l'instance
    # NEW : écart absolu (unités de temps) T_j^final - T_j^init (= T_j^final pour le groupe zero), pour Min / Max du LaTeX
    diff = g.Tj_final - g.Tj_initial
    return {"n": len(g), "n_E": len(jobs), "n_det": int(det), "pct_det": 100 * det / len(jobs),
            "min": r.min(), "avg": r.mean(), "max": r.max(),   # en % (gardés dans le CSV)
            "min_abs": diff.min(), "max_abs": diff.max()}      # NEW : en unités de temps


def collect(root: Path, size: str) -> pd.DataFrame:
    """Une ligne par (delta, scénario, instance, groupe)."""
    rows = []
    for csv in sorted((root / size).glob("delta_*/*/instance_*/order_2_acceptance_analysis.csv")):
        m = INSTANCE_RE.match(csv.parent.name)
        if not m:
            continue
        df = pd.read_csv(csv)
        jobs = df[df.Pool == "Existants"].dropna(subset=["Tj_initial", "Tj_final", "dj"])
        delta = float(csv.parent.parent.parent.name.removeprefix("delta_").replace("_", "."))
        # NEW : taux d'acceptation de l'instance (summary.csv, comme les anciennes tables)
        summ = csv.parent / "summary.csv"
        acc = 100 * pd.read_csv(summ).acceptance_ratio.iloc[0] if summ.exists() else None
        for group in ("zero", "late"):
            rows.append({"size": size, "delta": delta, "scenario": csv.parent.parent.name,
                         "instance": int(m.group(1)), "tier": m.group(2), "group": group,
                         "acc": acc,  # NEW
                         **group_metrics(jobs, group)})
    return pd.DataFrame(rows)


def select_instances(df: pd.DataFrame, group: str, n_per_tier: int) -> dict:
    """(scenario, tier) -> les n plus petits numéros d'instance où le groupe est non vide pour TOUS les deltas.
    Option C : mêmes numéros pour la paire same_costs_X / diff_costs_X (instances appariées) :
    une instance n'est retenue que si le groupe est non vide dans les DEUX scénarios de la paire."""
    d = df[df.group == group]
    ok = d[d.n > 0].groupby(["scenario", "tier", "instance"]).delta.nunique()
    ok = ok[ok == d.delta.nunique()].reset_index()
    eligible = {k: set(g.instance) for k, g in ok.groupby(["scenario", "tier"])}
    sel = {}
    for scen, tier in {(s, t) for s, t in eligible}:
        prop = scen.split("_costs_")[-1]  # ex. "5_5"
        pair = [f"same_costs_{prop}", f"diff_costs_{prop}"]
        common = set.intersection(*(eligible.get((p, tier), set()) for p in pair))
        sel[(scen, tier)] = sorted(common)[:n_per_tier]
    return sel
    # OLD (essai) : les n premières instances (1..n) sans filtre -> moitié de lignes "--" dans la table late
    # return {k: sorted(set(g.instance))[:n_per_tier] for k, g in df.groupby(["scenario", "tier"])}


def fmt(x, digits=1) -> str:
    return "--" if x is None or pd.isna(x) else f"{x:.{digits}f}"


def build_latex(df: pd.DataFrame, group: str, criterion: str, size: str, title: str, label: str, n_per_tier: int,
                beta: str = "", acc_betas: list[str] | None = None) -> str:  # NEW : beta (ex. "0.1") affiché dans la légende
    # NEW (option A) : acc_betas = ["0.1", "0.2"] -> une colonne Acc. par beta (colonnes acc_<beta> de df) ;
    # Det. / Min / Max viennent du premier beta (identiques entre betas en indiv).
    deltas = sorted(df.delta.unique())
    with_det = criterion == "indiv"
    # stats = (["Det."] if with_det else []) + ["Min", "Avg", "Max"]  # OLD
    # stats = ([r"Det.\ (\%)"] if with_det else []) + [r"Min (\%)", r"Avg (\%)", r"Max (\%)"]  # OLD : tout en %
    # stats = ([r"Det.\ (\%)"] if with_det else []) + [r"Min", r"Avg (\%)", r"Max"]  # OLD : avec Avg
    # stats = ([r"Det.\ (\%)"] if with_det else []) + [r"Min", r"Max"]  # OLD
    # stats = ([r"Det.\ (\%)"] if with_det else []) + [r"Min", r"Max", r"Acc.\ (\%)"]  # OLD (un seul beta)
    acc_heads = [rf"Acc$_{{{b}}}$" for b in acc_betas] if acc_betas else [r"Acc.\ (\%)"]  # NEW
    stats = ([r"Det.\ (\%)"] if with_det else []) + [r"Min", r"Max"] + acc_heads  # NEW
    # OLD (essai, table trop large) : total -> Min / Max par beta
    # if acc_betas and not with_det:
    #     stats = [h for b in acc_betas for h in (rf"Min$_{{{b}}}$", rf"Max$_{{{b}}}$")] + acc_heads
    k = len(stats)
    # NEW : déviation relative sans facteur 100 (ratio brut) pour Min / Max
    dev = r"T_j^{\mathrm{final}}/d_j" if group == "zero" else \
          r"(T_j^{\mathrm{final}}-T_j^{\mathrm{init}})/T_j^{\mathrm{init}}"
    ratio = r"$100\,T_j^{\mathrm{final}}/d_j$" if group == "zero" else \
            r"$100\,(T_j^{\mathrm{final}}-T_j^{\mathrm{init}})/T_j^{\mathrm{init}}$"
    det_txt = (r" Det.\ is the number of jobs of the group whose tardiness increased, as a percentage of all existing jobs of the instance ($T_j^{\mathrm{final}}>T_j^{\mathrm{init}}$)."
               if with_det else "")
    # OLD : légende longue (titre complet, définitions, notations G / E)
    # caption = (rf"{title} -- {SIZE_LABEL.get(size, size)} instances, {GROUP_LABEL[group]}. "
    #            rf"One row per instance ({n_per_tier} per cut-time tier); Min, Avg and Max are taken over the existing jobs "
    #            rf"of the group of {ratio} (unweighted tardiness, in \%).{det_txt}"
    #            r" $G$: existing jobs of the group; $E$: all existing jobs of the instance.")
    # NEW : légende courte -- agent, reward sans Cmax, critère, taille, groupe
    cond = r"$T_j^{\mathrm{init}}=0$" if group == "zero" else r"$T_j^{\mathrm{init}}>0$"
    crit = "individual" if criterion == "indiv" else "total"
    # caption = rf"Complete agent, reward without $C_{{\max}}$, {crit} criterion -- {SIZE_LABEL.get(size, size)} instances, {cond}"  # OLD
    beta_txt = rf", $\beta={beta}$" if beta else ""  # NEW
    if acc_betas:  # NEW (option A)
        beta_txt = rf", $\beta\in\{{{', '.join(acc_betas)}\}}$"
    caption = rf"Complete agent, reward without $C_{{\max}}$, {crit} criterion{beta_txt} -- {SIZE_LABEL.get(size, size)} instances, {cond}"
    sel = select_instances(df, group, n_per_tier)
    d = df[df.group == group].set_index(["delta", "scenario", "tier", "instance"])

    # OLD : colonne "Scenario" (large) en tête de ligne, aucune séparation entre tiers -> trop large, illisible
    # NEW : le scénario devient une ligne-titre sur toute la largeur ; une ligne sépare chaque tier
    ncols = 2 + k * len(deltas)
    colspec = "ll" + "".join("|" + "r" * k for _ in deltas)  # NEW (OLD: "lll|" + "|".join(["c" * k] * len(deltas)))
    # NEW : ligne de formules au-dessus des Delta
    # OLD : notation ensembliste avec G
    # det_formula = (r"Det.\ $=100\,\frac{|\{j\in G:\,T_j^{\mathrm{final}}>T_j^{\mathrm{init}}\}|}{|E|}$ ; " if with_det else "")
    # head0 = (rf" & & \multicolumn{{{k * len(deltas)}}}{{c}}{{{det_formula}"
    #          rf"Min, Avg, Max over $j\in G$ of $r_j={ratio.strip('$')}$}} \\")
    # NEW : formules simplifiées, sans G
    det_formula = (r"Det.\ $=100 \times \dfrac{\text{nb.\ deteriorated jobs}}{|E|}$ \quad ; \quad " if with_det else "")
    head0 = (rf" & & \multicolumn{{{k * len(deltas)}}}{{c}}{{{det_formula}"
             + (r"Min, Max of $T_j^{\mathrm{final}}-T_j^{\mathrm{init}}$" if with_det else rf"Min, Max of deviation ${dev}$")  # NEW : sans r_j (OLD : Min, Max of $r_j={dev}$)
             + (rf" \quad ; \quad Acc$_{{\beta}}$: acceptance rate (\%) with $\beta$" if acc_betas else "")  # NEW
             # + (rf" (Min, Max: $\beta={acc_betas[0]}$)" if acc_betas and not with_det else "")  # OLD : Min/Max du 1er beta seulement
             # OLD : explication a/b retirée de la ligne de formules (à expliquer dans le texte)
             # + (rf" \quad ; \quad $a/b$: Min or Max with $\beta={acc_betas[0]}$ / $\beta={acc_betas[1]}$ when they differ"
             #    if acc_betas and len(acc_betas) == 2 and not with_det else "")
             + r"} \\")  # NEW : indiv -> écart absolu ; total -> déviation relative sans %
    head1 = " & & " + " & ".join(rf"\multicolumn{{{k}}}{{c}}{{$\Delta={dl:g}$}}" for dl in deltas) + r" \\"
    cmid = " ".join(rf"\cmidrule(lr){{{3 + i * k}-{2 + (i + 1) * k}}}" for i in range(len(deltas)))
    head2 = "Tier & Inst. & " + " & ".join(stats * len(deltas)) + r" \\"
    lines = [r"\begingroup", r"\scriptsize", r"\setlength{\tabcolsep}{4pt}",  # NEW (OLD 2pt) : un peu d espace, la table est maintenant étroite
             # OLD : table étirée sur toute la largeur -> colonnes très espacées quand la table est étroite
             # r"\setlength{\LTleft}{0pt}", r"\setlength{\LTright}{0pt}",
             # rf"\begin{{longtable}}{{@{{\extracolsep{{\fill}}}}{colspec}@{{}}}}",
             rf"\begin{{longtable}}{{{colspec}}}",  # NEW : largeur naturelle, centrée
             rf"\caption{{{caption}}}\label{{{label}}}\\", r"\toprule", head0, r"\midrule", head1, cmid, head2, r"\midrule",
             r"\endfirsthead",
             r"\toprule", head0, r"\midrule", head1, cmid, head2, r"\midrule", r"\endhead", r"\bottomrule", r"\endfoot"]
    first_scen = True
    for scen in [s for s in SCENARIO_ORDER if s in df.scenario.unique()]:
        if not first_scen:
            lines.append(r"\midrule[\heavyrulewidth]")  # NEW : séparation forte entre scénarios
        first_scen = False
        lines.append(rf"\multicolumn{{{ncols}}}{{l}}{{\textbf{{{SCENARIO_LABEL.get(scen, scen)}}}}} \\")  # NEW
        lines.append(r"\midrule")
        tiers = [t for t in TIER_ORDER if sel.get((scen, t))]
        for ti, tier in enumerate(tiers):
            if ti > 0:
                lines.append(rf"\cmidrule(lr){{1-{ncols}}}")  # NEW : ligne entre les tiers
            tier_cell = TIER_LABEL[tier]
            for inst in sel[(scen, tier)]:
                cells = []
                for dl in deltas:
                    r = d.loc[(dl, scen, tier, inst)]
                    # vals = ([r.pct_det] if with_det else []) + [r["min"], r["avg"], r["max"]]  # OLD
                    # vals = ([r.pct_det] if with_det else []) + [r["min_abs"], r["max_abs"]]  # OLD
                    # vals = ([r.pct_det] if with_det else []) + [r["min_abs"], r["max_abs"], r["acc"]]  # OLD : écart absolu
                    # vals = ([r.pct_det] if with_det else []) + [r["min"] / 100, r["max"] / 100, r["acc"]]  # OLD : relatif partout
                    # NEW : indiv -> écart absolu (T_final - T_init) ; total -> déviation relative (ratio brut)
                    accs = [r[f"acc_{b}"] for b in acc_betas] if acc_betas else [r["acc"]]  # NEW (option A)
                    if with_det:
                        vals = [r.pct_det, r["min_abs"], r["max_abs"], *accs]
                    # elif acc_betas:  # OLD (essai, table trop large) : Min / Max de chaque beta
                    #     vals = [v for b in acc_betas for v in (r[f"min_{b}"] / 100, r[f"max_{b}"] / 100)] + accs
                    else:
                        vals = [r["min"] / 100, r["max"] / 100, *accs]
                    # cells += [fmt(v, 0) if with_det and i == 0 else fmt(v) for i, v in enumerate(vals)]  # OLD
                    # NEW : Det. et Min / Max (retards entiers) sans décimale ; Avg (%) avec 1 décimale
                    # cells += [fmt(v, 0) for v in vals]  # OLD
                    n0 = 1 if with_det else 0  # NEW : Det. et Acc. sans décimale, Min / Max (ratios) avec 2 décimales
                    dec = 0 if with_det else 2  # NEW : absolu entier (indiv), ratio à 2 décimales (total)
                    n_mm = 2  # nb de colonnes Min / Max (OLD essai : 2 * len(acc_betas) en total)
                    new_cells = [fmt(v, dec) if n0 <= i < n0 + n_mm else fmt(v, 0) for i, v in enumerate(vals)]
                    if acc_betas and len(acc_betas) == 2 and not with_det:  # NEW : "a/b" si Min ou Max diffère entre betas
                        b1, b2 = acc_betas
                        for i, col in enumerate(("min", "max")):
                            a, b = fmt(r[f"{col}_{b1}"] / 100, dec), fmt(r[f"{col}_{b2}"] / 100, dec)
                            if a != b:
                                new_cells[n0 + i] = f"{a}/{b}"
                    cells += new_cells
                lines.append(f"{tier_cell} & {inst} & " + " & ".join(cells) + r" \\")
                tier_cell = ""
    lines += [r"\end{longtable}", r"\endgroup"]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--roots", nargs="+", default=DEFAULT_ROOTS, help="Dossiers d'analyse <..._beta_x>/<total|indiv>")
    parser.add_argument("--sizes", nargs="+", default=["m", "l"])
    parser.add_argument("--n_per_tier", type=int, default=5)
    parser.add_argument("--out_dir", type=str, default=None, help="Écrire ailleurs (sinon : dans chaque dossier d'analyse)")
    parser.add_argument("--per_beta", action="store_true", help="Une table par beta (ancien mode) au lieu des tables combinées")  # NEW
    args = parser.parse_args()

    if not args.per_beta:  # NEW (option A) : betas combinés
        main_combined(args)
        return

    n_files = 0
    for root_str in args.roots:
        root = REPO_ROOT / root_str
        criterion = root.name
        base, beta = root.parent.name.removeprefix("analysis_").rsplit("_beta_", 1)
        method = f"{base}_beta_{beta}_{criterion}"
        title = rf"Complete agent ({base.replace('_', ' ')}), $\beta={beta.replace('_', '.')}$, {CRITERION_LABEL[criterion]}"
        out = Path(args.out_dir) / method if args.out_dir else root / "results_by_size"
        (out / "csv").mkdir(parents=True, exist_ok=True)
        (out / "latex_by_size").mkdir(parents=True, exist_ok=True)
        for size in args.sizes:
            df = collect(root, size)
            if df.empty:
                print(f"[WARN] aucune donnée : {root_str}/{size}")
                continue
            csv_path = out / "csv" / f"job_metrics_{size}.csv"
            df.to_csv(csv_path, index=False)
            print(f"[INFO] {csv_path} -> {len(df)} lignes")
            for group in ("zero", "late"):
                tex_path = out / "latex_by_size" / f"results_jobs_{method}_{size}_{group}.tex"
                tex_path.write_text(build_latex(df, group, criterion, size, title,
                                                f"tab:results_jobs_{method}_{size}_{group}", args.n_per_tier,
                                                beta=beta.replace("_", ".")))  # NEW
                print(f"[INFO] {tex_path}")
                n_files += 1
    print(f"[INFO] {n_files} tables générées")


def main_combined(args) -> None:
    """NEW (option A) : une table par (critère, taille, groupe) avec les deux betas.
    Det. / Min / Max du premier beta, une colonne Acc. par beta.
    Sortie : analysis_<base>_betas_combined/<critère>/results_by_size/{csv,latex_by_size}/ (n'écrase rien)."""
    groups: dict = {}
    for root_str in args.roots:
        root = REPO_ROOT / root_str
        base, beta = root.parent.name.removeprefix("analysis_").rsplit("_beta_", 1)
        groups.setdefault((base, root.name), []).append((beta.replace("_", "."), root))
    n_files = 0
    keys = ["delta", "scenario", "instance", "tier", "group"]
    for (base, criterion), items in sorted(groups.items()):
        items = sorted(items, key=lambda x: float(x[0]))
        betas = [b for b, _ in items]
        method = f"{base}_betas_{criterion}"
        out = (Path(args.out_dir) / method if args.out_dir
               else REPO_ROOT / f"analysis_{base}_betas_combined" / criterion / "results_by_size")
        (out / "csv").mkdir(parents=True, exist_ok=True)
        (out / "latex_by_size").mkdir(parents=True, exist_ok=True)
        for size in args.sizes:
            dfs = {b: collect(root, size) for b, root in items}
            if any(d.empty for d in dfs.values()):
                print(f"[WARN] données manquantes : {base} {criterion} {size}")
                continue
            df = dfs[betas[0]].copy()
            for b in betas:
                # df = df.merge(dfs[b][keys + ["acc"]].rename(columns={"acc": f"acc_{b}"}), on=keys, how="left")  # OLD
                df = df.merge(dfs[b][keys + ["acc", "min", "max"]].rename(  # NEW : + Min / Max de chaque beta
                    columns={"acc": f"acc_{b}", "min": f"min_{b}", "max": f"max_{b}"}), on=keys, how="left")
            csv_path = out / "csv" / f"job_metrics_betas_{size}.csv"
            df.to_csv(csv_path, index=False)
            print(f"[INFO] {csv_path} -> {len(df)} lignes")
            for group in ("zero", "late"):
                tex_path = out / "latex_by_size" / f"results_jobs_{method}_{size}_{group}.tex"
                tex_path.write_text(build_latex(df, group, criterion, size, "", f"tab:results_jobs_{method}_{size}_{group}",
                                                args.n_per_tier, acc_betas=betas))
                print(f"[INFO] {tex_path}")
                n_files += 1
    print(f"[INFO] {n_files} tables générées")


if __name__ == "__main__":
    main()
