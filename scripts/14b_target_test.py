import pandas as pd, numpy as np, re
from sklearn.metrics import roc_auc_score
v='/mnt/project-files/pipeline/validation/'
FOREIGN=set("""kremlin putin russia russian russians china chinese beijing ccp iran iranian tehran irgc hamas hezbollah israel israeli
netanyahu gaza taliban regime regimes lukashenko belarus xi myanmar junta saudi assad syria north_korea dictator dictators terrorists terrorist
oligarchs oligarch kleptocrats p_and_o post_office_executives company companies firms water_companies executives bosses""".split())
DOMESTIC=set("""government minister ministers prime_minister secretary_of_state chancellor home_secretary tory tories conservative conservatives
labour snp party hon right_hon gentleman lady member members opposition benches front_bench speaker parliament house_of_commons
judges judiciary courts civil_service civil_servants electoral_commission bbc mayor leader_of_the_opposition ministerial_code
he she they""".split())
sp=pd.read_parquet('/tmp/work/corpus/speeches.parquet',columns=['speech_id','tokens'])
c=pd.read_csv(v+'claude_coding/codes.csv')
k=pd.concat([pd.read_csv(v+'coding_key_DO_NOT_OPEN_BEFORE_CODING.csv'),pd.read_csv(v+'coding_key_topup_DO_NOT_OPEN_BEFORE_CODING.csv')])
m=c.merge(k,left_on='id',right_on='code_id').merge(sp,on='speech_id')
def counts(t):
    toks=t.split(); f=sum(x in FOREIGN for x in toks); d=sum(x in DOMESTIC for x in toks); return f,d
m[['nf','nd']]=m.tokens.apply(lambda t: pd.Series(counts(t)))
m['fshare']=m.nf/(m.nf+m.nd).clip(lower=1)
m['w']=np.where(m.decile.isin([9,10]),30/80,1.0)
for name,s in [('adj',m.score_adj),('adj, foreign-share damped',m.score_adj-2*m.fshare),
               ('adj x (1-fshare)',np.where(m.score_adj>0,m.score_adj*(1-m.fshare),m.score_adj)),
               ('raw',m.score),('raw x (1-fshare)',np.where(m.score>0,m.score*(1-m.fshare),m.score))]:
    print(f'{name:28s}', round(roc_auc_score(m.code,s,sample_weight=m.w),3))
print(m.groupby('code').fshare.mean())
