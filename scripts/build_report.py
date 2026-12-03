"""Generate English results and scientific figures from computed artifacts."""
from __future__ import annotations
import csv,json,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def rows(path):
    with (ROOT/path).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def obj(path):return json.loads((ROOT/path).read_text(encoding='utf-8'))
def pct(value):return f'{float(value)*100:.2f}%'
def number(value):return f'{int(value):,}'
def save(fig,name):
    out=ROOT/'reports/figures';out.mkdir(exist_ok=True,parents=True)
    for ext in ('png','svg'):fig.savefig(out/f'{name}.{ext}',dpi=180,bbox_inches='tight',facecolor='white')
    plt.close(fig)

def secondary_section():
    """Build this section only from completed secondary outputs; no placeholders."""
    extended=obj('reports/secondary/profiles/extended/summary.json')
    expanded=obj('reports/secondary/profiles/expanded/summary.json')
    horizon=obj('reports/secondary/horizon48/summary.json')
    if horizon.get('status')!='complete':raise ValueError('48-hour analysis is not complete')
    h=horizon['model_results']
    variants=[('IQR and slopes',extended,'profiles/extended'),('Include 665 without follow-up',expanded,'profiles/expanded'),('Observed through hour 48',h,'horizon48/models')]
    def comparison(model):return next(r for r in model['primary_comparison'] if r['split']=='confirmation' and r['source']=='all')
    table=[]
    for name,model,path in variants:
        chosen=next(r for r in model['candidate_metrics'] if r['k']==model['selected_k'])
        c=comparison(model)
        table.append(f"| [{name}](../reports/secondary/{path}/summary.json) | {number(model['patients'])} | {len(model['selected_variables'])} | {model['pca_components_80']} / {pct(model['pca_retained_variance'])} | {model['selected_k']} | {chosen['silhouette']:.3f} | {chosen['stability_median_ari']:.3f} | {model['confirmation_silhouette']:.3f} | {c['ari_to_primary']:.3f} ({number(c['common_patients'])}) |")
    profile_table=[]
    for name,model,_ in variants:
        for r in model['cluster_descriptions']:
            if r['split']!='confirmation':continue
            profile_table.append(f"| {name} | {r['cluster']} | {number(r['patients'])} | {r['unknown_outcome_patients']} | {r['positive_count']}/{number(r['known_outcome_patients'])} | {pct(r['positive_fraction_among_known'])} | {pct(r['source_A_fraction'])} |")
    fresh=rows('reports/secondary/horizon48/rules/fresh/confirmation.csv')
    frozen=rows('reports/secondary/horizon48/rules/fresh/frozen_selected.csv')
    lookup={r['rule_id']:r for r in fresh if r['family']=='physiology'}
    selected=[lookup[r['rule_id']] for r in frozen if r['family']=='physiology']
    fresh_table='\n'.join(f"| {i+1} | {r['antecedent']} | {r['joint_count']}/{r['antecedent_count']} | {float(r['lift']):.3f} | {float(r['lift_ci_low']):.3f}–{float(r['lift_ci_high']):.3f} |" for i,r in enumerate(selected))
    crossing=sum(float(r['lift_ci_low'])<=1<=float(r['lift_ci_high']) for r in selected)
    original=rows('reports/secondary/horizon48/rules/frozen_primary_confirmation.csv')
    scenarios=('original_primary_any_later','restricted_any_later','restricted_horizon25_48')
    original_lookup={(r['rule_id'],r['scenario']):r for r in original}
    original_order=sorted([r for r in original if r['scenario']==scenarios[0]],key=lambda r:int(r['selection_rank']))
    comparison_rows=[]
    for r in original_order:
        cells=[]
        for scenario in scenarios:
            cell=original_lookup[r['rule_id'],scenario]
            cells.append(f"{float(cell['lift']):.3f} [{float(cell['lift_ci_low']):.3f}, {float(cell['lift_ci_high']):.3f}]")
        comparison_rows.append(f"| {r['selection_rank']} | {r['antecedent']} | {' | '.join(cells)} |")
    first=original_lookup[original_order[0]['rule_id'],scenarios[-1]]
    extended_candidates=obj('reports/secondary/profiles/extended/preprocessing.json')['discovery_coverage_by_source']['A']
    dropped=[name for name in extended_candidates if name not in extended['selected_variables']]
    added=expanded['patients']-extended['patients']
    source_ari='; '.join(f"{name}: {next(r['ari_cluster_vs_source'] for r in model['source_ari'] if r['split']=='confirmation'):.3f}" for name,model,_ in variants)
    return f'''## Completed planned secondary analyses

The three previously pending planned analyses are now computed. These extend the primary specification without replacing its results. Each uses the unchanged global patient split, discovery-only coverage selection (70% in each source), imputation, standardization and PCA. Each evaluates k=2–6 with 20 initializations and 30 independent 80% discovery subsamples per k, refitting preprocessing and PCA within each subsample. The same outcome-free mean-rank criterion selects k. Confirmation assignments use the frozen discovery model. These runs add 450 stability fits in total.

| Secondary analysis | Records | Retained features | PCs / retained variance | Selected k | Discovery silhouette | Median stability ARI | Full confirmation silhouette | ARI to primary (common confirmation N) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(table)}

ARI compares partitions only among records shared by the two analyses and is invariant to cluster-number permutations. Cluster numbers do not identify the same group across separate fits. High agreement and subsampling stability do not establish clinical phenotypes. Confirmation cluster/source ARIs are {source_ari}. A small source ARI does not rule out source-related confounding or measurement effects. All candidate metrics, source-specific descriptions, feature profiles, frozen contrasts and their exploratory intervals remain in each linked output directory.

### Extended first-day representation

The candidate representation contains the original 16 median variables plus IQR and ordinary-least-squares slope for HR, O2Sat, Temp, MAP and Resp, using only observed ICU hours 1–24. Both added statistics require at least three observations; slopes use the actual ICU-hour coordinates and require three distinct times. IQR is in the original variable's units; slope is in those units per ICU hour. Counts are retained. The per-source discovery coverage rule retained {len(extended['selected_variables'])} features. Dropped candidate features: {', '.join(dropped) if dropped else 'none'}.

IQR describes within-day spread; slope compresses the day into a linear trend and can miss nonlinearity or reflect when measurements were taken. This representation is not a forecasting model. The additional dimensions also change feature weighting and Euclidean distances, so changed assignments cannot be interpreted as proof of improved clinical quality. The primary medians and raw extremes remain unchanged.

### Baseline-complete records without follow-up

Adding {number(added)} records ending exactly at hour 24 increases the unsupervised population to {number(expanded['patients'])}. Their first-day measurements can inform profiles, but their later outcome is unknown. All {expanded['outcomes']['unknown_outcome_patients']} remain explicitly missing in outcome tables. Positive fractions and their bootstrap intervals use known-outcome records only; the unknown records are never counted as negative. Comparison ARIs use only common patients and preserve the original discovery/confirmation assignment.

The table below keeps total cluster size distinct from the known-outcome denominator. Outcome fractions for the first two variants concern any later observed positive label; the last variant concerns hours 25–48. They are different estimands and should not be ranked as model performance.

| Variant | Cluster | Confirmation records | Unknown outcome | Positive / known outcome | Observed positive fraction | Source A share |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(profile_table)}

### Restricted 48-hour population and endpoint

Eligibility requires observation from ICU hour 1 through at least hour 48 and no positive label through hour 24. First-day features remain identical to their primary values. There are 7,797 records: 5,466 discovery (100 horizon-positive) and 2,331 confirmation (42 horizon-positive). The outcome is a first positive label in hours 25–48. The 781 records first positive after hour 48 are negative within this horizon, not negative for their whole observed record.

The recording pattern materially selects this population: all 226 primary records first positive in hours 25–38 are excluded, as are 5 of 147 first positive in hours 39–48. All positive records have at most 10 positive rows. This audit observation does not establish why records end, or justify assumptions about survival or discharge. Both the population and endpoint change; this is not a definitive replication test or an estimate of 48-hour incidence among all admitted patients.

The fresh rule search uses max(20,ceil(0.005×5,466)) = 28 jointly positive discovery records, without lowering the threshold. It finds 39 physiological candidates; two pairs are removed by the unchanged redundancy rule, and the ten frozen rules are all single-variable antecedents. The separate observation-process branch finds 900 candidates and retains its own ten rules. Fresh tertiles use only this restricted discovery population. All ten physiological confirmation results are shown in frozen discovery order:

| Discovery order | Antecedent | Confirmation positive / antecedent | Lift | Exploratory 95% interval |
|---|---|---:|---:|---:|
{fresh_table}

{crossing} of the ten intervals include 1. Only 42 confirmation positives support all of these estimates; the 1,000-replicate patient bootstrap is conditional on frozen selection and boundaries, without multiplicity adjustment. Source and complete-case estimates are retained in [the fresh rule outputs](../reports/secondary/horizon48/rules/fresh/summary.json).

The original ten physiological rules are also evaluated without changing their selection or original cutpoints. The middle column below changes only population; the last changes population and endpoint. All columns use their own outcome prevalence in the lift denominator. The comparisons are descriptive and are not tests of a change in lift.

| Original order | Frozen antecedent | Original population / any later label | Restricted population / any later label | Restricted population / label 25–48 |
|---|---|---:|---:|---:|
{chr(10).join(comparison_rows)}

For the original first rule, the restricted horizon yields {first['joint_count']}/{first['antecedent_count']} positives, lift {float(first['lift']):.3f} with interval {float(first['lift_ci_low']):.3f}–{float(first['lift_ci_high']):.3f}; the interval includes 1. The original result remains unchanged. [Complete scenario/source/denominator estimates](../reports/secondary/horizon48/rules/frozen_primary_evaluations.csv).

'''

def main(figures_only=False):
    m=obj('reports/models/summary.json'); f=obj('reports/features/preprocessing.json')
    rules=rows('reports/rules/confirmation.csv'); frozen=rows('reports/rules/frozen_selected.csv')
    rsummary=obj('reports/rules/summary.json');t=obj('reports/temporal/summary.json')
    temporal=rows('reports/temporal/selected_patterns_12h_observed.csv')
    rule_lookup={r['rule_id']:r for r in rules}
    selected=[rule_lookup[r['rule_id']] for r in frozen if r['family']=='physiology']
    clusters=[r for r in m['selected_cluster_descriptions'] if r['split']=='confirmation']
    chosen=next(r for r in m['candidate_metrics'] if r['k']==m['selected_k'])
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    variance=rows('reports/models/pca_variance.csv')
    fig,ax=plt.subplots(figsize=(9,4.7))
    x=np.arange(1,len(variance)+1);y=np.array([float(r['cumulative_ratio']) for r in variance])*100
    ax.plot(x,y,'o-',color='#16817e');ax.axhline(80,color='#976a2c',linestyle='--',label='Planned 80% target')
    ax.axvline(m['pca_components_80'],color='#203e60',linestyle=':',alpha=.7)
    ax.set(xlabel='Number of principal components',ylabel='Cumulative explained variance (%)',ylim=(0,103),xticks=x)
    ax.set_title(f"Discovery PCA retains {m['pca_components_80']} components",loc='left',weight='bold');ax.legend(frameon=False);ax.grid(alpha=.15)
    save(fig,'results_pca')
    fig,ax=plt.subplots(figsize=(9,4.8))
    for i,c in enumerate(clusters):
        point=c['positive_fraction']*100
        ax.bar(i,point,width=.55,color=['#203e60','#16817e'][i%2])
        ax.errorbar(i,point,yerr=[[point-c['positive_ci_low']*100],[c['positive_ci_high']*100-point]],color='#172a3b',capsize=6)
        ax.text(i,point+.8,f"{point:.2f}%\n{c['positive_count']}/{c['patients']:,}",ha='center')
    ax.set(xticks=range(len(clusters)),xticklabels=[f"Cluster {c['cluster']}" for c in clusters],ylabel='Later observed positive labels (%)',ylim=(0,9))
    ax.set_title('Confirmation labels by frozen cluster',loc='left',weight='bold')
    fig.text(.12,.01,'95% patient bootstrap intervals. Unequal follow-up; these are observed-record proportions.',fontsize=9)
    save(fig,'results_clusters')
    fig,ax=plt.subplots(figsize=(10,6.8))
    for i,r in enumerate(selected):
        v=float(r['lift']);lo=float(r['lift_ci_low']);hi=float(r['lift_ci_high'])
        ax.errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt='o',color='#16817e',capsize=4)
    ax.axvline(1,color='#9d7131',linestyle='--')
    ax.set(yticks=np.arange(len(selected)),yticklabels=[r['antecedent'].replace(' AND ',' + ') for r in selected],xlabel='Confirmation lift with 95% patient bootstrap interval')
    ax.invert_yaxis();ax.grid(axis='x',alpha=.15)
    ax.set_title('All 10 frozen physiological rules',loc='left',weight='bold',pad=14)
    fig.text(.05,.005,'Order fixed by discovery ranking. Ranges are observed tertiles, not clinical cutoffs.',fontsize=9)
    save(fig,'results_rules')
    plot=temporal[:5];fig,ax=plt.subplots(figsize=(11,5.5));yy=np.arange(len(plot))
    for offset,key,label,col in [(-.18,'confirmation_case_support','Cases','#203e60'),(.18,'confirmation_control_support','Matched controls','#16817e')]:
        ax.barh(yy+offset,[100*float(r[key]) for r in plot],height=.32,label=label,color=col)
    ax.set(yticks=yy,yticklabels=[r['pattern'].replace(' -> ',' / ') for r in plot],xlabel='Distinct patients supporting the sequence (%)');ax.invert_yaxis()
    ax.set_title('First 5 discovery-selected temporal patterns',loc='left',weight='bold');ax.legend(frameon=False)
    fig.text(.05,.005,'Confirmation: 517 matched pairs. Consecutive 3-hour bins. Descriptive frequencies only.',fontsize=9)
    save(fig,'results_temporal')
    if figures_only:
        print('Wrote four PNG/SVG results figures; historical report prose was not generated.')
        return
    cluster_table='\n'.join(f"| {c['cluster']} | {number(c['patients'])} | {c['positive_count']} | {pct(c['positive_fraction'])} | {pct(c['positive_ci_low'])}–{pct(c['positive_ci_high'])} | {pct(c['source_A_fraction'])} |" for c in clusters)
    rules_table='\n'.join(f"| {i+1} | {r['antecedent']} | {r['joint_count']}/{r['antecedent_count']} | {pct(r['confidence'])} | {float(r['lift']):.3f} | {float(r['lift_ci_low']):.3f}–{float(r['lift_ci_high']):.3f} |" for i,r in enumerate(selected))
    temporal_table='\n'.join(f"| {r['pattern']} | {r['confirmation_case_count']}/{r['confirmation_case_n']} ({pct(r['confirmation_case_support'])}) | {r['confirmation_control_count']}/{r['confirmation_control_n']} ({pct(r['confirmation_control_support'])}) | {100*float(r['confirmation_support_difference']):.2f} |" for r in temporal)
    candidate_table='\n'.join(f"| {r['k']} | {r['silhouette']:.3f} | {r['stability_median_ari']:.3f} | {pct(r['smallest_cluster_fraction'])} | {r['mean_selection_rank']:.2f} |" for r in m['candidate_metrics'])
    report=f'''# Group 1 computed results

The planned descriptive analyses have been executed on the local PhysioNet2019 data. The results show modest associations with later observed labels and recurring pre-label sequences. Clusters are stable under patient subsampling but change substantially under robust scaling. These findings do not establish clinical phenotypes, causation, or predictive performance.

## Cohorts and preparation

The full audit covers40,336 records and1,552,210 hourly rows. The primary admission-aligned cohort contains23,216 records, including1,154 with a later observed positive label. The persistent global manifest assigns all records once, including those used only for temporal analysis.

Discovery contains{number(m['discovery_patients'])} primary records and808 positives. Confirmation contains{number(m['confirmation_patients'])} and346 positives. The split is70/30 within source/outcome strata, seed42. Raw measurements remain unchanged. No unplanned value trimming or clinical cutoffs were applied.

Sixteen variables met the planned70% patient-coverage threshold in each discovery source: {', '.join(m['selected_variables'])}. Patient medians use ICU hours1–24. Imputation medians, means, standard deviations, and tertile boundaries use discovery patients only. All confirmation transformations reuse these frozen values. Age, gender, source, units, future duration, and labels remain supplementary descriptors.

See [the audit](data-audit.md) for delayed starts, missingness, and follow-up differences. The primary outcome is a positive label observed later in the available record. It does not estimate a common-horizon risk.

## PCA

The first two principal components explain{pct(m['pca_first_two_variance'])} of discovery variance. Retaining{m['pca_components_80']} components explains{pct(m['pca_retained_variance'])}, meeting the planned80% target. A two-dimensional scatter therefore shows a limited projection of the16-dimensional input.

![PCA explained variance](../reports/figures/results_pca.png)

All weights and loadings are saved in [pca_loadings.csv](../reports/models/pca_loadings.csv). The covariance implementation was independently checked against an SVD.

## Clustering

The predeclared equal-rank combination of silhouette, median subsample ARI, and smallest-cluster fraction selected k={m['selected_k']}. The ranking used no outcome information. k=3 has a slightly higher silhouette but ranks below k=2 on stability and cluster balance.

| k | Silhouette | Median stability ARI | Smallest cluster | Mean selection rank |
|---|---:|---:|---:|---:|
{candidate_table}

All20 initializations converged for each candidate and every stability fit. Stability used30 independent80% patient subsamples per k, refitting preparation and PCA each time. Discovery silhouette used the same seeded5,000 patients across candidates. Confirmation silhouette, computed on all6,965 records, is{m['confirmation_silhouette']:.3f}.

The selected model's silhouette of{chosen['silhouette']:.3f} indicates substantial overlap even though its median subsample ARI is{chosen['stability_median_ari']:.3f}. Stability of a partition does not establish well-separated biological groups.

| Confirmation cluster | Records | Later positives | Observed proportion |95% bootstrap interval | Source A share |
|---|---:|---:|---:|---:|---:|
{cluster_table}

![Confirmation cluster label proportions](../reports/figures/results_clusters.png)

The largest discovery profile contrasts are Hgb, Hct, and MAP. In confirmation, cluster0 medians exceed cluster1 by2.70,7.80, and12.50 respectively in the dataset's recorded units. The differences have patient-bootstrap intervals in [profile_contrasts.csv](../reports/models/profile_contrasts.csv). They are descriptive, unadjusted contrasts selected on discovery data. Source composition and age also differ; source-specific results are retained rather than attributing these associations solely to physiology.

The original standardized feature-space sensitivity agrees closely with the primary confirmation assignments (ARI{m['sensitivities']['original_standardized_space']['confirmation_ari_to_primary']:.3f}). The median/IQR scaling sensitivity gives ARI{m['sensitivities']['robust_scaling']['confirmation_ari_to_primary']:.3f}, with discovery cluster sizes{m['sensitivities']['robust_scaling']['discovery_cluster_sizes']}. This substantial change limits any claim that the identified profiles are invariant to preprocessing. The primary specification remains unchanged.

## Association rules

Discovery required at least{rsummary['minimum_discovery_joint_count']} patients jointly supporting an antecedent and the positive outcome, exactly max(20,ceil(0.005×discovery N)). The physiological search found587 qualifying candidates. After the predefined redundant-pair filter, the10 rules below were frozen by discovery lift and count. No confirmation-based reranking or filtering was used.

All antecedent bins are discovery tertiles of observed patient medians. Missing values generate no physiological value item. Lower/middle/upper are empirical ranges, not abnormal/normal categories. The confirmation baseline positive proportion is{pct(346/6965)}.

| Discovery order | Antecedent | Confirmation joint/antecedent | Confidence | Lift |95% bootstrap lift interval |
|---|---|---:|---:|---:|---:|
{rules_table}

![All frozen rule confirmation lifts](../reports/figures/results_rules.png)

Several intervals include1; these findings remain inconclusive. Intervals are exploratory and not adjusted for the large discovery search. Support uses all eligible patients, confidence uses antecedent patients, and lift divides confidence by the corresponding population's observed positive proportion. Source and complete-case estimates use their own consistent denominators. See [source estimates](../reports/rules/source_estimates.csv) and [complete-case estimates](../reports/rules/complete_case_estimates.csv).

The separate observation-process search found1,195 candidates. The rule EtCO2=observed AND SaO2=observed has confirmation lift3.097, but every one of its364 antecedent patients belongs to source B. This is evidence that measurement/source structure can produce strong associations; it is not a physiological threshold result.

## Temporal patterns

The event-aligned analysis screened2,932 positive records. Of these,993 lacked the preceding12-hour history and303 had no eligible unused exact-time/source/split control. It retained{number(t['matched_pairs'])} pairs:1,119 discovery and517 confirmation. Controls have no positive label through the reference hour but may become positive later.

Each window ends before the first positive label or matched reference. Four consecutive3-hour bins use observed medians for HR, Resp, MAP, Temp, and O2Sat. Boundaries come from primary discovery baseline data. Each length-two or length-three sequence counts at most once per patient per role. Primary analysis performs no filling.

The discovery minimum was56 case patients, producing1,688 qualifying patterns, including1,427 fully observed patterns. The10 displayed physiological sequences were frozen by discovery case-minus-control support, case count, and lexical order. Unknown-containing patterns were reported separately.

| Discovery-selected pattern | Confirmation cases | Confirmation controls | Difference in percentage points |
|---|---:|---:|---:|
{temporal_table}

![Selected temporal patterns](../reports/figures/results_temporal.png)

The leading pattern has three consecutive bins with Resp above19.5833, the frozen upper-tertile boundary. Confirmation support is180/517 cases versus125/517 controls, a10.64-percentage-point difference. It can occur at either valid three-bin position in the12-hour window; repeated occurrences do not add support. The difference is positive in both sources. The boundary is not a clinical diagnostic cutoff.

There are209 discovery and85 confirmation patients who contribute once in each role. Because of matching, overlap, and exploratory selection, temporal results report descriptive frequencies without inferential intervals or population prevalence estimates. Matching follows ascending reference hour and patient ID, with seed42 for control draws; unmatched cases limit generalization.

Completed sensitivities use the same matching with at most two hours of causal forward filling, and the last six hours of history. Six-hour windows contain only two bins, so they cannot evaluate three-event patterns. [Primary-pattern sensitivity table](../reports/temporal/primary_pattern_sensitivity.csv).

{secondary_section()}
## Limitations and conditional extensions

- Admission-aligned selection excludes8,793 delayed-start records and early positive labels. Exclusion differs by source.
- Follow-up is unequal, and all positive records have at most10 positive rows. The observed label groups do not estimate fixed-horizon incidence.
- The first positive challenge label is an early label reference, six hours before the challenge-defined onset when the transition is observable. It is not the onset itself. [Official definition](https://physionet.org/content/challenge-2019/1.0.0/).
- Source-specific measurement practices and missingness can drive associations. Raw extremes remain present in the prespecified median-based representation.
- Clustering changes markedly with scaling. High resampling ARI alone does not establish clinical subtypes.
- Rule intervals are exploratory, and temporal comparisons are descriptive. No causal, predictive-accuracy, external-hospital, or treatment-effect claims are supported.
- Completed planned secondary work: IQR/slope representation, inclusion of665 baseline-complete records with unknown later outcomes, and the restricted48-hour population/endpoint with both fresh and original frozen rules.
- Remaining conditional or suggested extensions:50%/80% coverage thresholds, clustering with missingness indicators, delayed-start baseline windows, and discovery on A with confirmation on B. These are distinct from the three formerly pending planned analyses now completed.

## Reproduction and review

See [README](../README.md) for commands. [Validation report](../reports/validation/report.md) records the exact executed checks. The Portuguese [HTML draft](../presentation/index.html) is local and self-contained. Course duration, team names, and the instructor's preferred terminology remain for human review; no names or results were invented.

The original [analysis plan](analysis-plan.md) is preserved. Implementation decisions appear in reports/features/decisions.md, reports/models/decisions.md, reports/rules/summary.json, reports/temporal/decisions.md, and the two secondary analysis directories. Raw data and split hashes are included in the generated provenance files. [Secondary verification](../reports/validation/secondary_completion/evidence.json) records independently recomputed cohorts, parameters, assignments and point estimates, with its verification limits stated explicitly.
'''
    # Keep prose spacing conventional even when numbers are interpolated next to words.
    import re
    report=re.sub(r'(?<=[A-Za-z])(?=\d)', ' ', report)
    report=re.sub(r'(?<=\d)(?=[A-Za-z])', ' ', report)
    # Preserve dataset identifiers and paths altered by the generic text-spacing pass.
    for token in ['Hgb','Hct','MAP','O2Sat','EtCO2','SaO2','PC1','PC2','horizon48']:
        spaced=re.sub(r'(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])',' ',token)
        report=report.replace(spaced,token)
    (ROOT/'docs/results.md').write_text(report,encoding='utf-8')
    print('Wrote docs/results.md and four PNG/SVG results figures.')

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figures-only',action='store_true',help='Render the four evidence figures without historical report prose or secondary dependencies.')
    main(figures_only=parser.parse_args().figures_only)
