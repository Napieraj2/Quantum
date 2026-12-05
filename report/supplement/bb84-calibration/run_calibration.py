"""Reproduce the interval-aware BB84 calibration comparison.

Fixed nonnegative score weights make alarm events increasing in errors.
The upper corner of an independent calibration confidence box therefore
stochastically dominates every noise-only path inside that box.
An order-statistic threshold with independent uniform tie breakers controls
the remaining null tail with a finite-sample cutoff-fitting failure budget.
"""
from pathlib import Path
import sys, json, time, hashlib
import numpy as np
import pandas as pd
from scipy.stats import binom, t, beta
from calibration_bounds import bounds

ROOT=Path(__file__).resolve().parent.parent
BASE=Path(__file__).resolve().parent
OUT=BASE/'calibration_aware';OUT.mkdir(exist_ok=True)
SOURCE=next((BASE/'snapshot').glob('Quantum-*'))
sys.path.insert(0,str(SOURCE))
from quantum_study import bb84 as b

LOOKS=np.array([25,50,100])
TRUE=np.array([.002,.002,.038,.038])
ALPHA=.04
DELTA_CAL=.005
DELTA_CUTOFF=.005
SEED=2026113007
REPLICATES=32
CUTOFF_PATHS=50000
EVALUATION_PATHS=20000
DETECTORS=('Pooled QBER','Basis U2','State U4')
METHODS=('Known rates','Plug-in rates','Interval-aware')

def sample(rng,n,rates,f=0.,eve_z=.5):
    """Fresh states and Bernoulli errors, accumulated over disjoint increments."""
    total_n=np.zeros((n,4),np.int64);total_e=total_n.copy()
    nc=[];ec=[]
    attack=.5*f*np.array([1-eve_z,1-eve_z,eve_z,eve_z])
    probabilities=rates+(1-2*rates)*attack
    for increment in np.diff(np.r_[0,LOOKS]):
        counts=rng.multinomial(int(increment),[.25]*4,size=n)
        total_n=total_n+counts
        total_e=total_e+rng.binomial(counts,probabilities)
        nc.append(total_n.copy());ec.append(total_e.copy())
    return np.stack(nc,axis=1),np.stack(ec,axis=1)

def score(counts,errors,fit):
    """Independent vectorized implementation of project score definitions."""
    if not np.all((fit>0)&(fit<1)):
        raise ValueError('Smoothed fitted rates must be strictly between zero and one.')
    fitted_basis=fit.reshape(2,2).mean(1).repeat(2)
    # Define a monotone rule even for extreme hypothetical calibrations.
    # No observed calibration in this study needs this safeguard.
    weights2=np.maximum(0,(1-2*fitted_basis)/(fitted_basis*(1-fitted_basis)))
    weights4=np.maximum(0,(1-2*fit)/(fit*(1-fit)))
    pooled=errors.sum(2)/counts.sum(2)
    u2=((errors-counts*fitted_basis)*weights2).sum(2)
    u4=((errors-counts*fit)*weights4).sum(2)
    centers,scales=b._null_standardization(LOOKS,fit)
    scales=np.where(scales>0,scales,1.)
    return (np.stack([pooled,u2,u4],axis=2)-centers)/scales

def certified_rank(n,alpha=ALPHA,delta=DELTA_CUTOFF):
    # P[Binomial(n,1-alpha) >= rank] <= delta.
    rank=int(binom.ppf(1-delta,n,1-alpha))+1
    if rank>n:raise ValueError('Too few fitting paths for the requested guarantee.')
    return rank

def threshold(z,ties,rank=None):
    rank=certified_rank(len(z)) if rank is None else rank
    maxima=z.max(axis=1)
    cut=[];tie_cut=[]
    for j in range(3):
        order=np.lexsort((ties,maxima[:,j]))
        selected=order[rank-1]
        cut.append(maxima[selected,j]);tie_cut.append(ties[selected])
    return np.array(cut),np.array(tie_cut)

def alarms(z,ties,rule):
    cut,tie_cut=rule
    hit=(z>cut)|((z==cut)&(ties[:,None,None]>tie_cut))
    any_alarm=hit.any(1)
    stop=np.where(any_alarm,LOOKS[hit.argmax(1)],LOOKS[-1])
    return any_alarm,stop

def test():
    tests={}
    rng=np.random.default_rng(99173)
    counts,errors=sample(rng,4000,TRUE,.025,.5)
    fit=np.array([.0025,.0015,.04,.036])
    own=score(counts,errors,fit)
    centers,scales=b._null_standardization(LOOKS,fit)
    existing=np.stack([b.detector_scores(counts[:,j],errors[:,j],fit) for j in range(3)],axis=1)
    reference=(existing-centers)/scales
    tests['score_agreement_max_abs']=float(abs(own-reference).max())
    assert np.allclose(own,reference,rtol=1e-12,atol=1e-12)
    tests['rank_tail_checks']=[]
    for n in (1000,5000,50000):
        rank=certified_rank(n)
        tail=float(binom.sf(rank-1,n,1-ALPHA))
        previous=float(binom.sf(rank-2,n,1-ALPHA))
        assert tail<=DELTA_CUTOFF and previous>DELTA_CUTOFF
        tests['rank_tail_checks'].append(dict(n=n,rank=rank,tail=tail,previous_rank_tail=previous))
    bounds_tail_failures=[]
    for n in (20,100,1000,10000):
        x=np.arange(n+1)/n;lower,upper=bounds(x,n,DELTA_CAL/8)
        for probability in (0.,.002,.01,.038,.1,.5,.9,.998,1.):
            pmf=binom.pmf(np.arange(n+1),n,probability)
            a=float(pmf[lower>probability].sum())
            c=float(pmf[upper<probability].sum())
            assert max(a,c)<=DELTA_CAL/8+1e-12
            bounds_tail_failures.append(max(a,c))
    tests['bernoulli_new_budget_exact_binomial_cases']=len(bounds_tail_failures)
    tests['bernoulli_new_budget_max_tail_failure']=max(bounds_tail_failures)
    # A shared-uniform coupling proves errorwise dominance for these fixtures.
    rates_upper=TRUE+.02
    c=rng.multinomial(100,[.25]*4,size=1000)
    uniforms=rng.random((1000,100,4))
    positions=np.arange(100)[None,:,None]<c[:,None,:]
    low=((uniforms<TRUE)&positions).sum(1)
    high=((uniforms<rates_upper)&positions).sum(1)
    assert np.all(high>=low)
    # Direct score monotonicity with fixed counts at every look.
    raised=np.minimum(counts,errors+1)
    z2=score(counts,raised,fit)
    assert np.all(z2>=own-1e-12)
    for extreme in (np.repeat(.5,4),np.array([.8,.7,.6,.9])):
        assert np.all(score(counts,raised,extreme)>=score(counts,errors,extreme)-1e-12)
    ties=rng.random(len(own));rule=threshold(own,ties,rank=3000)
    hit,stop=alarms(own,ties,rule)
    maxima=own.max(1)
    direct=(maxima>rule[0])|((maxima==rule[0])&(ties[:,None]>rule[1]))
    assert np.array_equal(hit,direct)
    assert np.all(np.isin(stop,LOOKS))
    # Uniform tie ranking must select the intended continuous-tail event.
    zeros=np.zeros((4000,3,3));ties=np.arange(4000)/4000
    rule=threshold(zeros,ties,rank=3000)
    hit,_=alarms(zeros,ties,rule)
    assert np.all(hit.sum(0)==1000)
    # No-attack empirical error law from an independent sampler.
    c,e=sample(rng,20000,TRUE)
    rates=e[:,-1].sum(0)/c[:,-1].sum(0)
    se=np.sqrt(TRUE*(1-TRUE)/c[:,-1].sum(0))
    assert np.all(abs(rates-TRUE)<5*se)
    tests.update(monotone_coupling=True,monotone_score=True,max_vs_first_alarm=True,tie_rank=True,independent_sampling=True,status='passed')
    (OUT/'validation.json').write_text(json.dumps(tests,indent=2))
    print(json.dumps(tests,indent=2),flush=True)

def protect():
    paths=[]
    for directory in (ROOT/'source',ROOT/'source_2026-11-24'):
        paths.extend(p for p in directory.rglob('*') if p.is_file() and '.git' not in p.parts and '__pycache__' not in p.parts)
    paths.extend((ROOT/'report_2026-11-24').glob('*.docx'))
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}

def run():
    before=protect()
    (OUT/'protected_files_before.json').write_text(json.dumps(before,indent=2))
    rows=[];calibrations=[];rules=[]
    start=time.time()
    roots=np.random.SeedSequence(SEED).spawn(2*REPLICATES)
    for size_index,size in enumerate((1000,10000)):
        for rep in range(REPLICATES):
            root=roots[size_index*REPLICATES+rep]
            cal_seed,fit_seed,tie_seed,eval_seed,eval_tie_seed=root.spawn(5)
            cal_rng=np.random.default_rng(cal_seed)
            observed=cal_rng.binomial(size,TRUE)
            fit=(observed+.5)/(size+1)
            lo,upper=bounds(observed/size,size,DELTA_CAL/8)
            for j,state in enumerate(('z0','z1','x_plus','x_minus')):
                calibrations.append(dict(calibration_per_state=size,replicate=rep,state=state,errors=int(observed[j]),fitted_rate=float(fit[j]),lower=float(lo[j]),upper=float(upper[j]),true_rate=TRUE[j],covers=bool(lo[j]<=TRUE[j]<=upper[j])))
            fit_roots=fit_seed.spawn(3)
            fit_ties=np.random.default_rng(tie_seed).random(CUTOFF_PATHS)
            fitted_rules={}
            for method,baseline,score_fit,domain in [('Known rates',TRUE,TRUE,0),('Plug-in rates',fit,fit,1),('Interval-aware',upper,fit,2)]:
                c,e=sample(np.random.default_rng(fit_roots[domain]),CUTOFF_PATHS,baseline)
                z=score(c,e,score_fit)
                rule=threshold(z,fit_ties)
                fitted_rules[method]=rule
                for j,d in enumerate(DETECTORS):rules.append(dict(calibration_per_state=size,replicate=rep,method=method,detector=d,cutoff=float(rule[0][j]),tie_cutoff=float(rule[1][j])))
            # Physical evaluation paths and tie draws are shared across methods.
            eval_roots=eval_seed.spawn(7)
            tie_roots=eval_tie_seed.spawn(7)
            scenarios=[(0.,.5),(.005,.5),(.01,.5),(.025,.1),(.025,.5),(.025,.9),(.1,.5)]
            for domain,(fraction,eve_z) in enumerate(scenarios):
                c,e=sample(np.random.default_rng(eval_roots[domain]),EVALUATION_PATHS,TRUE,fraction,eve_z)
                ties=np.random.default_rng(tie_roots[domain]).random(EVALUATION_PATHS)
                scores_fit=score(c,e,fit);scores_true=score(c,e,TRUE)
                for method in METHODS:
                    hit,stop=alarms(scores_true if method=='Known rates' else scores_fit,ties,fitted_rules[method])
                    for j,detector in enumerate(DETECTORS):
                        events=int(hit[:,j].sum());cost=stop[:,j]
                        rows.append(dict(calibration_per_state=size,replicate=rep,method=method,detector=detector,intercept_fraction=fraction,eve_p_z=eve_z,trials=EVALUATION_PATHS,alarm_count=events,alarm_rate=events/EVALUATION_PATHS,mean_retained_checks=float(cost.mean()),cost_conditional_se=float(cost.std(ddof=1)/np.sqrt(EVALUATION_PATHS)),lower_95_conditional=float(beta.ppf(.025,events,EVALUATION_PATHS-events+1)) if events else 0.,upper_95_conditional=float(beta.ppf(.975,events+1,EVALUATION_PATHS-events)) if events<EVALUATION_PATHS else 1.))
            pd.DataFrame(rows).to_csv(OUT/'replicate_results.csv',index=False)
            pd.DataFrame(calibrations).to_csv(OUT/'calibrations.csv',index=False)
            pd.DataFrame(rules).to_csv(OUT/'fitted_thresholds.csv',index=False)
            print(f'n={size}, calibration replicate {rep+1}/{REPLICATES}; elapsed {time.time()-start:.1f}s',flush=True)
    after=protect()
    assert before==after,'An existing protected file changed.'
    manifest=dict(seed=SEED,replicates_per_calibration_size=REPLICATES,calibration_sizes=[1000,10000],cutoff_paths_per_method_replicate=CUTOFF_PATHS,evaluation_paths_per_scenario_replicate=EVALUATION_PATHS,q_z=.002,q_x=.038,looks=LOOKS.tolist(),conditional_null_tail=ALPHA,calibration_failure_budget=DELTA_CAL,cutoff_failure_budget=DELTA_CUTOFF,total_false_alarm_bound=ALPHA+DELTA_CAL+DELTA_CUTOFF,epsilon_per_calibration_tail=DELTA_CAL/8,certified_rank=certified_rank(CUTOFF_PATHS),cutoff_rank_failure=float(binom.sf(certified_rank(CUTOFF_PATHS)-1,CUTOFF_PATHS,1-ALPHA)),source_commit='82201fc9e47bf0cf3ea94e342693b78a07242e71',guarantee='Per preselected detector and predeclared schedule, averaged over calibration and threshold fitting; stationary independent state-conditioned noise; no post-hoc detector selection or simultaneous guarantee for the displayed grid.',nonnegative_weight_safeguard_used=bool((pd.DataFrame(calibrations).fitted_rate>=.5).any()),protected_files_unchanged=True,protected_file_count=len(before),elapsed_seconds=time.time()-start)
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
    summarize()

def summarize():
    f=pd.read_csv(OUT/'replicate_results.csv')
    keys=['calibration_per_state','method','detector','intercept_fraction','eve_p_z']
    rows=[]
    for key,g in f.groupby(keys,sort=False):
        row=dict(zip(keys,key));n=len(g);critical=t.ppf(.975,n-1)
        row.update(replicates=n,evaluation_trials_per_replicate=int(g.trials.iloc[0]),total_evaluation_paths=int(g.trials.sum()),alarm_count_sum=int(g.alarm_count.sum()))
        for metric in ('alarm_rate','mean_retained_checks'):
            values=g[metric];mean=float(values.mean());se=float(values.std(ddof=1)/np.sqrt(n));radius=float(critical*se)
            row[metric]=mean;row[metric+'_se']=se
            row[metric+'_lower_95']=max(0.,mean-radius)
            row[metric+'_upper_95']=min(1.,mean+radius) if metric=='alarm_rate' else min(100.,mean+radius)
        rows.append(row)
    summary=pd.DataFrame(rows);summary.to_csv(OUT/'summary.csv',index=False)
    pairs=[]
    for key,g in f.groupby(['calibration_per_state','detector','intercept_fraction','eve_p_z'],sort=False):
        pivot=g.pivot(index='replicate',columns='method',values='alarm_rate')
        delta=pivot['Interval-aware']-pivot['Plug-in rates']
        mean=float(delta.mean());se=float(delta.std(ddof=1)/np.sqrt(len(delta)));radius=float(t.ppf(.975,len(delta)-1)*se)
        pairs.append(dict(zip(['calibration_per_state','detector','intercept_fraction','eve_p_z'],key),aware_minus_plugin_rate=mean,lower_95=mean-radius,upper_95=mean+radius,replicates=len(delta)))
    pd.DataFrame(pairs).to_csv(OUT/'paired_differences.csv',index=False)
    print(summary[(summary.intercept_fraction.isin([0,.025]))&(summary.eve_p_z==.5)][['calibration_per_state','method','detector','intercept_fraction','alarm_rate','mean_retained_checks']].to_string(index=False),flush=True)

if __name__=='__main__':
    {'test':test,'run':run,'summary':summarize}[sys.argv[1]]()
