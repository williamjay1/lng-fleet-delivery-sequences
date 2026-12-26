"""Verify fixed inputs and reconstruct the analytical results in a scratch directory."""
from pathlib import Path
import tempfile,hashlib,sys,subprocess,shutil,csv,os
os.environ['OPENBLAS_NUM_THREADS']='1'
here=Path(__file__).resolve().parent
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def audit():
    import pandas as pd
    def read(name):return pd.read_csv(here/(name+'.csv'),dtype=str,keep_default_na=False)
    plan=read('forward_lock');f=read('forward_results')
    assert set(plan[plan.eligible=='1'].provisional_imo)==set(f.imo) and len(plan)==17
    assert len(set(f.imo))==16 and set(f.imo).isdisjoint(set(read('archive_links').imo)|set(read('validation_panel').imo))
    assert f.confirmed_by_cutoff.astype(int).sum()==14 and len(f[f.annual_outcome==''])==2
    q=f[f.quarter_main=='1']
    assert len(q)==8 and (q.delivery<=q.quarter_end).all()==False
    assert sum(q.delivery<=q.quarter_end)==5 and (q.confirmed_by_cutoff=='1').all()
    assert sum(q.by_quarter_if_chart_overrides_text.astype(int))==6 and sum(q.by_quarter_if_musandam_july.astype(int))==4
    monthly=read('gtt')
    for s,k,t in [('forward',10,7),('archive',18,16)]:
        ok=monthly[(monthly.cohort==s)&(monthly.matched=='1')]
        assert len(ok)==k and sum(ok.month_agreement=='1')==t
    assert set(read('receipt_additions').source)<=set(read('sources').key)
    for n in ('sources','forward_sources'):
        dat=read(n)
        assert all(dat.url.str.startswith(('http://','https://')))
    c=read('capital_service')
    x=read('client_links').set_index('imo').loc[c.imo]
    assert len(c)==3 and list(c.customer)==list(x.customer)
    assert (c.announcement_date<c.delivery_date).all() and (c.delivery_date==c.charter_start_date).all()
    assert c.market_position.to_list()==['below','above','above']
    assert read('capital_valuations').signed_addition_usdm.astype(float).to_list()==[-5.036,58.254]
    print('Independent vessel IDs, quarterly deadlines and source keys verified.')
if __name__=='__main__':
    for s in (here/'MANIFEST.sha256').read_text('utf8').splitlines():
        h,k=s.split('  ',1)
        assert sha(here/k)==h,k
    audit()
    outputs='owner_tests owner_checks owner_groups owner_fixed owner_folds owner_predictions owner_scores owner_bounds owner_late receipt_check receipt_bounds gtt_tests gtt_bounds gtt_scores horizon waiting_pairs completions_2025 score_bounds_groups score_bounds followup project_tests duration_groups duration_tests duration_curve history_flow historical history_tests history_predictions history_duration history_groups sensitivity influence sequence_groups sequence_tests robust8_groups robust8_summary robust8_uncertainty robust8_events nomination8_order nomination8_checks nomination8_groups transfer8_forecasts transfer8_source exercise9_groups exercise9_summary exercise9_sensitivity exercise9_dates customers9_draws customers9_starts customers9_schedule customers9_groups customers9_summary access10_draws access10_summary day_checks account_checks date_conflict envelope11 local11 profile11_all profile11_curve profile11_groups profile11_omit profile11_results spacing11_cells spacing11_pairs spacing11_summary validation11 validation11_annual validation11_bounds validation11_dates validation11_status value11_curve value11_month value11_omit value11_results'.split()
    with tempfile.TemporaryDirectory() as work:
        root=Path(work)
        for f in here.iterdir():
            if f.suffix in ('.csv','.py') and f.name not in [s+'.csv' for s in outputs]:shutil.copyfile(f,root/f.name)
        for name in 'owner_archive vintage_test owner_late owner_tests owner_fixed owner_bounds receipt_check gtt gtt_early gtt_results ice_check success_check exposure history checks sequence robust8 nomination8 transfer8 exercise9 customers9 access10 transactions10 dates10 profile11 validation11 spacing11 value11 envelope11 local11 figures11'.split():
            if name=='gtt_results':
                subprocess.run([sys.executable,'-B','owner_predict.py'],cwd=root,check=True)
            print('Running',name,flush=True)
            subprocess.run([sys.executable,'-B',name+'.py'],cwd=root,check=True)
        for name in outputs:
            a=root/(name+'.csv');b=here/a.name
            if sha(a)!=sha(b):
                import pandas as pd
                pd.testing.assert_frame_equal(pd.read_csv(a),pd.read_csv(b),check_exact=False,atol=2e-8,rtol=2e-8)
            print('Output OK',a.name,sha(a)==sha(b))
        import pymupdf as fitz
        for i in [1,2,3,4,5]:
            name='Figure_'+str(i)+'.pdf'
            with fitz.open(root/name) as a,fitz.open(here/name) as b:
                print(name,'same rendering',a[0].get_pixmap().samples==b[0].get_pixmap().samples)
    print('All checks completed.')

