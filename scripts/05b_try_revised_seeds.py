import glob, numpy as np, pandas as pd, itertools
from gensim.models import KeyedVectors
kvs=[KeyedVectors.load(f) for f in sorted(glob.glob('/tmp/work/w2v/w2v_seed*.kv'))]
proj0=pd.read_csv('/mnt/project-files/pipeline/data/step2/seed_review/word_axis_projection.csv',index_col=0)
common=list(proj0.index)
C=["honourable","respectfully","grateful","commend","constructive","courtesy","courteous","collegiate","thoughtful","constructively"]
N=["liar","lied","misled","dishonest","hypocrisy","betrayal","disgrace","contempt","cover_up","sham"]
P=[]
for k in kvs:
    m=k[common]; m=m/np.linalg.norm(m,axis=1,keepdims=True)
    u=lambda w: k[w]/np.linalg.norm(k[w])
    ax=np.mean([u(w) for w in N],0)-np.mean([u(w) for w in C],0); ax/=np.linalg.norm(ax); P.append(m@ax)
P=np.array(P); print('run r:',min(np.corrcoef(P)[np.triu_indices(5,1)]).round(3))
s=pd.Series(P.mean(0),index=common); print('corr with draft axis', s.corr(proj0.axis_projection).round(3))
print('NORM END:', ', '.join(s.sort_values(ascending=False).index[:40]))
print('CONV END:', ', '.join(s.sort_values().index[:25]))
