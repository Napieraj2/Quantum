"""Local analysis only: Mannalath et al., arXiv:2410.04095v5, Eq.4.

Uses the clipped gamma intervals with strict failure events described after
Eq.4. These are calibration-rate intervals, not key-security guarantees.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binom
OUT=Path(__file__).resolve().parent
EPSILON=.05/8  # Four states, two tails, union failure <= .05.

def bounds(x,n,epsilon=EPSILON):
    k=2*np.log(1/epsilon)/(9*n)
    center=3*k+(1-2*k)*np.asarray(x)
    radius=3*np.sqrt(k*(k+np.asarray(x)-np.asarray(x)**2))
    # Enforce the exact endpoint identities against floating-point roundoff.
    lower=np.where(np.asarray(x)==0,0,np.maximum(0,(center-radius)/(1+4*k)))
    upper=np.where(np.asarray(x)==1,1,np.minimum(1,(center+radius)/(1+4*k)))
    return lower,upper

def main():
    import json
    f=pd.read_csv(OUT.parent/'validation_2026-11-23/bb84_terminal_full.csv')
    cols=['noise_profile','calibration_trials_per_state','baseline_fit','qhat_z0','qhat_z1','qhat_x_plus','qhat_x_minus']
    f=f.loc[f.calibration_trials_per_state>0,cols].drop_duplicates()
    rows=[]
    for _,r in f.iterrows():
        n=int(r.calibration_trials_per_state)
        for state in ('z0','z1','x_plus','x_minus'):
            count=round((n+1)*r['qhat_'+state]-.5)
            assert abs((count+.5)/(n+1)-r['qhat_'+state])<1e-12
            lo,hi=bounds(count/n,n)
            rows.append(dict(noise_profile=r.noise_profile,fit=int(r.baseline_fit),state=state,n=n,observed_errors=count,empirical_rate=count/n,smoothed_fitted_rate=r['qhat_'+state],lower=float(lo),upper=float(hi),one_sided_failure=EPSILON,joint_four_state_confidence_at_least=.95))
    pd.DataFrame(rows).to_csv(OUT/'bernoulli_calibration_bounds.csv',index=False)
    checks=[]
    for n in (20,100,1000,10000):
        x=np.arange(n+1)/n;lo,hi=bounds(x,n)
        assert np.all(lo<=x) and np.all(hi>=x)
        slo,shi=bounds(1-x,n)
        assert np.max(abs(slo-(1-hi)))<1e-12
        assert np.all(np.diff(lo)>=-1e-12) and np.all(np.diff(hi)>=-1e-12)
        for p in (0.,.002,.01,.038,.1,.5,.9,.998,1.):
            pmf=binom.pmf(np.arange(n+1),n,p)
            lower_failure=float(pmf[lo>p].sum());upper_failure=float(pmf[hi<p].sum())
            assert lower_failure<=EPSILON+1e-12 and upper_failure<=EPSILON+1e-12
            checks.append(dict(n=n,p=p,lower_failure=lower_failure,upper_failure=upper_failure))
    report=dict(source='https://arxiv.org/html/2410.04095v5',method='Clipped gamma intervals following Eq.4; strict one-sided failures',epsilon_per_tail=EPSILON,simultaneous_four_state_coverage_at_least=.95,calibration_rows=len(rows),exact_binomial_checks=checks,maximum_checked_tail_failure=max(max(r['lower_failure'],r['upper_failure']) for r in checks),not_done='Propagation of rate intervals into detector weights, cutoffs and held-out comparisons. Checks do not independently prove the published nonidentical-Bernoulli theorem.')
    (OUT/'calibration_bound_validation.json').write_text(json.dumps(report,indent=2))
    print(pd.DataFrame(rows).query("noise_profile == 'Erven reference' and fit == 1").to_string(index=False))
    print('Validated',len(checks),'exact binomial cases; max failure',report['maximum_checked_tail_failure'])

if __name__=='__main__':main()
