"""Render the completed profile extension outputs as a standalone English report."""
from pathlib import Path
import csv
import json

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/extensions/profiles'
def rows(file):
    with (OUT/file).open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
def f(value,digits=3):return f'{float(value):.{digits}f}'
def integer(value):return f'{int(value):,}'
def pct(value):return f'{float(value)*100:.1f}%'
def table(header,body):
    return '\n'.join(['| '+' | '.join(header)+' |','|'+'|'.join(['---']*len(header))+'|']+['| '+' | '.join(map(str,row))+' |' for row in body])

def main():
    result=json.loads((OUT/'summary.json').read_text());assert result['status']=='complete'
    verification=json.loads((OUT/'verification.json').read_text());assert verification['passed']
    variants=result['variants'];counts=rows('cohort_counts_followup.csv');agreements=rows('pairwise_agreement.csv')
    original=json.loads((ROOT/'reports/models/summary.json').read_text())
    def cohort(name,source='all',split='all',outcome='all'):
        return next(r for r in counts if (r['cohort'],r['source'],r['split'],r['outcome_group'])==(name,source,split,outcome))
    def agreement(a,b,source='all'):
        return float(next(r['ari'] for r in agreements if {r['a'],r['b']}=={a,b} and r['split']=='confirmation' and r['source']==source))
    def metric(s):return next(m for m in s['candidate_metrics'] if m['k']==s['selected_k'])
    primary,recorded,added=cohort('primary'),cohort('recorded'),cohort('added')
    labels={'primary_values':'Values, primary / same reduced search','recorded_values':'Values, first 24 recorded hours',
            'primary_behavior':'Measurement counts only, primary','primary_combined':'Values + counts, equal block weight',
            'coverage50':'Values, 50% source coverage','coverage80':'Values, 80% source coverage'}
    body=[]
    body.append('# Descriptive profile extensions: time origin and measurement behavior\n')
    body.append('These are exploratory extensions of the original PCA/K-means analysis of the PhysioNet Challenge 2019 public A/B records. They preserve the raw observations, primary results, original presentation and the global discovery/confirmation patient split. They describe patient-record profiles; they do not estimate clinical utility, causality or external-hospital performance.\n')
    body.append('## Main findings\n')
    body.append(f'Using the first 24 **recorded** hours retains all {integer(primary["patients"])} primary patients and adds {integer(added["patients"])} delayed-start records, for {integer(recorded["patients"])} patients with later observation. The additions contain {integer(added["positive_count"])} later observed positive labels. Most additions are from A: {integer(cohort("added","A")["patients"])} versus {integer(cohort("added","B")["patients"])} from B.\n')
    body.append(f'The alternative-window model selects k={variants["recorded_values"]["selected_k"]}. On the same 6,965 primary confirmation patients, its agreement with the original model is ARI={f(agreement("original","recorded_values"))}; agreement with the same-settings values reference is {f(agreement("primary_values","recorded_values"))}. The windows of these shared patients are identical. Therefore, their assignment changes reflect changed discovery population, preprocessing and model fitting—not a different within-patient window.\n')
    body.append(f'On the unchanged primary cohort, measurement counts alone select k={variants["primary_behavior"]["selected_k"]} and agree with the same-settings values partition at ARI={f(agreement("primary_values","primary_behavior"))}. The equal-block combined partition agrees at ARI={f(agreement("primary_values","primary_combined"))}. Source association is reported below; neither agreement nor silhouette proves clinical validity.\n')
    body.append('## Cohort and time-reference definition\n')
    body.append('The alternative cohort requires valid consecutive recorded ICU times, at least 24 recorded rows, no positive label in those first 24 rows, and at least one later observed row. Baseline row positions are 1–24; actual ICU time runs from S through S+23, where S is the first recorded ICU hour. The outcome is a positive label observed later in the available record. A record without a later observed positive is not evidence of no future sepsis. Records ending exactly after the baseline remain excluded here, so no unknown follow-up outcome is relabeled negative. The earlier +665 no-follow-up sensitivity remains separate.\n')
    body.append(table(['Source','Primary N / later positive','Added N / later positive','Recorded-window N / later positive'],[
        [s,integer(cohort('primary',s)['patients'])+' / '+integer(cohort('primary',s)['positive_count']),
         integer(cohort('added',s)['patients'])+' / '+integer(cohort('added',s)['positive_count']),
         integer(cohort('recorded',s)['patients'])+' / '+integer(cohort('recorded',s)['positive_count'])] for s in ('A','B','all')])+'\n')
    body.append(f'Among additions, the starting ICU hour has median {f(added["window_start_iculos_median"],1)}, IQR {f(added["window_start_iculos_p25"],1)}–{f(added["window_start_iculos_p75"],1)}, and range {f(added["window_start_iculos_min"],0)}–{f(added["window_start_iculos_max"],0)}. These are later observation windows, not admission-aligned first days. Source A accounts for {pct(int(cohort("primary","A")["patients"])/int(primary["patients"]))} of primary patients and {pct(int(cohort("recorded","A")["patients"])/int(recorded["patients"]))} after expansion.\n')
    body.append(table(['Cohort / observed outcome','N','Remaining hours: median [IQR]'],[
        [name+' / '+outcome,integer(cohort(name,outcome=outcome)['patients']),
         f(cohort(name,outcome=outcome)['future_hours_median'],1)+' ['+f(cohort(name,outcome=outcome)['future_hours_p25'],1)+', '+f(cohort(name,outcome=outcome)['future_hours_p75'],1)+']']
         for name in ('primary','added','recorded') for outcome in ('observed_positive','no_positive_observed')])+'\n')
    body.append('The mutually exclusive exclusion counts by source are in [recorded_cohort_flow.csv](recorded_cohort_flow.csv); the complete patient inventory, both eligibility flags, exclusion reasons and preserved split are in [cohort_membership.csv](cohort_membership.csv). Detailed source/split/outcome follow-up summaries are in [cohort_counts_followup.csv](cohort_counts_followup.csv).\n')
    body.append('## Prespecified extension protocol\n')
    body.append('All models reuse the master split. Discovery determines coverage selection, median imputation, mean/SD scaling (population SD), PCA and k. No label or confirmation metric enters selection. Values use observed baseline medians with no filling of the hourly series, clipping or new clinical thresholds. The 70% rule requires any observed patient median in at least 70% of discovery patients **in each source**. The 50% and 80% variants repeat this selection at their named thresholds.\n')
    body.append('The behavior representation uses each of the 34 variables’ number of finite recorded measurements divided by 24. Zero means no recorded measurement; it is a valid observed count, not a physiological zero. Nonconstant count features enter after discovery standardization. Patient-level any-measurement coverage is reported separately: adding it as another clustering feature would partly duplicate the deterministic zero/nonzero information in the count. No source indicator, ICU starting time, total record length or outcome enters the clustering matrix.\n')
    body.append('For the combined representation, values pass the source coverage rule and count features remain available for all patients. Each feature is standardized, then each block is divided by the square root of its retained feature count. The value block and count block each have total discovery variance 1 before PCA, preventing the larger count block from dominating merely because it contains more columns. This is an explicit sensitivity choice, not an estimated optimal weighting.\n')
    body.append('PCA retains at least 80% discovery variance without whitening. Every variant considers k=2–6, with seed 42 and 10 k-means++ starts per fit. Ten 80% discovery subsamples refit coverage, imputation, scaling, block weights, PCA and all candidates. Selection minimizes the equal mean rank of discovery silhouette, median subsample ARI and smallest-cluster fraction; lower k breaks ties. Discovery silhouette uses the same seeded sample of up to 5,000 patients; confirmation silhouette uses all confirmation patients and cannot affect selection.\n')
    body.append('**Computational difference from the original:** the original used 20 starts and 30 subsamples. These extensions use 10/10 to share resources. The repeated primary values variant uses exactly the extension settings and isolates this procedural change. Across six variants there are 30 full-data candidate fits and 300 subsample fits, each with 10 starts. BLAS environment limits are set to one thread before NumPy imports.\n')
    body.append('## Model comparisons\n')
    table_rows=[]
    original_sil=original.get('confirmation_silhouette')
    table_rows.append(['Original primary',len(original['selected_variables']),original['pca_components_80'],original['selected_k'],f(metric(original)['silhouette']),f(original_sil) if original_sil is not None else 'See original report','1.000'])
    for name in labels:
        s=variants[name]
        table_rows.append([labels[name],len(s['selected_features']),s['pca_components'],s['selected_k'],f(metric(s)['silhouette']),f(s['confirmation_silhouette']),f(agreement('original',name))])
    body.append(table(['Representation','Features','PCs ≥80%','k','Discovery silhouette','Confirmation silhouette','ARI vs original*'],table_rows)+'\n')
    body.append('*ARI uses the same 6,965 shared primary confirmation IDs. Silhouettes use each variant’s own representation and, for recorded-window expansion, a different population; they are not scores on a common clinical objective. The three principal comparisons are not winner selection.\n')
    body.append(table(['Comparison with same-settings values','Pooled ARI','A-only ARI','B-only ARI'],[
        [labels[name],*[f(agreement('primary_values',name,s)) for s in ('all','A','B')]]
        for name in ('recorded_values','primary_behavior','primary_combined','coverage50','coverage80')])+'\n')
    body.append('## Measurement behavior and source enrichment\n')
    source_rows=[]
    for name in ('primary_values','primary_behavior','primary_combined','recorded_values'):
        s=variants[name];clusters=[r for r in s['cluster_descriptions'] if r['split']=='confirmation']
        source_rows.append([labels[name],f(s['source_ari']['confirmation']),
            ', '.join('C'+str(r['cluster'])+': '+pct(r['source_A_fraction']) for r in clusters),
            ', '.join('C'+str(r['cluster'])+': '+f(r['mean_measured_variable_count'],1) for r in clusters)])
    body.append(table(['Representation','ARI(cluster, source)','A proportion within confirmation clusters','Mean variables measured at least once'],source_rows)+'\n')
    body.append('A high within-cluster A fraction must be compared with its cohort’s overall A fraction. Each variant’s `cluster_descriptions.csv` also reports this enrichment ratio, observed positive count/fraction and remaining follow-up. Its `measurement_profiles.csv` reports all 34 variables’ any-measurement fraction, mean observed hours and observed median by cluster and split. Source dependence can reflect measurement practice, population differences and clinical state jointly; these data do not identify their causes. Values-only profiles are also affected by observation availability through median imputation.\n')
    body.append('## Coverage sensitivity\n')
    baseline=set(variants['primary_values']['selected_features'])
    for name in ('coverage50','coverage80'):
        names=set(variants[name]['selected_features']);new=sorted(s.replace('value__','') for s in names-baseline);removed=sorted(s.replace('value__','') for s in baseline-names)
        body.append(f'- {name.replace("coverage", "")} percent: {len(names)} features. Added relative to 70%: {", ".join(new) or "none"}. Removed: {", ".join(removed) or "none"}.\n')
    body.append('Coverage thresholds and combined-block weighting are researcher choices. The results quantify partition sensitivity, not proof that one cutoff is correct. Stability under patient subsampling is conditional on representation and does not establish robustness to changing that representation.\n')
    body.append('## Verification, reproduction and limits\n')
    body.append(f'Independent verification passed {len(verification["checks"])} checks. It rederived eligibility from all audit records, checked all split memberships, reproduced primary shared features exactly, reread 12 source/cohort-stratified raw windows, independently reconstructed every transformed row, covariance eigenvalues, frozen assignment and selection ranking, recomputed shared-ID ARIs, and reproduced exact primary reference centers with a same-seed refit. Input SHA-256 hashes matched at completion. See [verification.json](verification.json).\n')
    body.append('Run from the project root, using the existing NumPy/SciPy environment:\n\n```powershell\npython scripts/extension_profiles.py --variant all\npython scripts/extension_profiles_verify.py\npython scripts/extension_profiles_report.py\n```\n')
    body.append('The runner checkpoints every candidate/subsample fit under a signature covering data arrays, code, numerical routines, configuration and NumPy version. Outputs live only in `reports/extensions/profiles/` and `derived/extensions/profiles/`. No original data, split, report or presentation is overwritten. Machine-readable [summary.json](summary.json) and [pairwise_agreement.csv](pairwise_agreement.csv) retain the detailed results.\n')
    body.append('Remaining limits: variable and selectively observed follow-up; no fixed-horizon incidence; retrospective label construction; dependence of measurement availability on care and patient condition; rare or extreme observations affecting standardized distances; reduced stability replication; and internal A/B confirmation rather than a held-out hospital. All proportions here are descriptive point estimates. No multiplicity-adjusted inference or clinical superiority claim is made. Leave-source-out rule/pattern replication was considered but is outside this profile extension; no cross-source transportability claim is substituted for it.\n')
    (OUT/'report.md').write_text('\n'.join(body),encoding='utf-8',newline='\n')
    print(OUT/'report.md')

if __name__=='__main__':main()
