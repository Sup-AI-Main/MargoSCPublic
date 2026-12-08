"""Post-review exploratory analyses; frozen September inputs; offline inference."""
from pathlib import Path
import os,sys,json,re,csv,math
from collections import defaultdict
import numpy as np
from scipy.stats import binomtest,spearmanr,pearsonr
ROOT=Path(__file__).resolve().parents[2]; HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'paper/revision_20260914'))
import experiments as e
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
import torch
from sentence_transformers import SentenceTransformer
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
torch.set_num_threads(6)
old=ROOT/'paper/revision_20260915'
data=json.loads((old/'data/catalog_private.json').read_text())
b=json.loads((ROOT/'paper/revision_20260914/data/baselines.json').read_text())
codes=sorted(c for c in b if c!='BLAW2013')
docs=[re.sub(r'General Description:|Expected Student Learning Outcomes:',' ',b[c].split('\n',1)[1]) for c in codes]
rows=json.loads((old/'results/external_rows.json').read_text())
out={'design':'Post-review exploratory comparisons on the previously inspected catalog; no independent confirmation claimed.','models':[]}
def add(method,scores):
 for i,s in enumerate(scores):
  ix=codes.index(data[i]['course']); x=s[ix]
  rank=float(1+np.sum(s>x+1e-6)+.5*(np.sum(abs(s-x)<=1e-6)-1))
  rows.append(dict(id=data[i]['id'],course=data[i]['course'],method=method,rank=rank,r1=int(rank<=1),r3=int(rank<=3),r5=int(rank<=5),mrr=1/rank,top_course=codes[int(np.argmax(s))]))
stemmer=PorterStemmer()
def stem(t):return ' '.join(stemmer.stem(x) for x in e.tokens(t) if x not in ENGLISH_STOP_WORDS)
sd=[stem(t) for t in docs]
add('BM25 stem stop',[e.lexical(stem(r['text']),sd,'bm25') for r in data])
for name,method,normal,instruction in [
 ('sentence-transformers/multi-qa-mpnet-base-dot-v1','MPNet raw dot',e.co._normalize_for_embedding,''),
 ('sentence-transformers/all-MiniLM-L6-v2','MiniLM cosine',e.minimal,''),
 ('BAAI/bge-base-en-v1.5','BGE cosine',e.minimal,'Represent this sentence for searching relevant passages: ')]:
 print('Loading',name,flush=True)
 model=SentenceTransformer(name,device='cpu',local_files_only=True)
 dd=[normal(t) for t in docs];qq=[instruction+normal(r['text']) for r in data]
 lengths=[len(model.tokenizer(t, truncation=False)['input_ids']) for t in dd]
 qlengths=[len(model.tokenizer(t, truncation=False)['input_ids']) for t in qq]
 cache=HERE/(method.replace(' ','_')+'.npz')
 if cache.exists():z=np.load(cache);dv=z['dv'];qv=z['qv']
 else:
  dv=model.encode(dd,normalize_embeddings=False,batch_size=16,show_progress_bar=False)
  qv=model.encode(qq,normalize_embeddings=False,batch_size=16,show_progress_bar=False)
  np.savez_compressed(cache,dv=dv,qv=qv)
 if method!='MPNet raw dot':dv=dv/np.linalg.norm(dv,axis=1,keepdims=True);qv=qv/np.linalg.norm(qv,axis=1,keepdims=True)
 add(method,qv@dv.T)
 out['models'].append(dict(name=name,method=method,max_length=model.max_seq_length,candidates_over_limit=sum(x>model.max_seq_length for x in lengths),candidates_over_512=sum(x>512 for x in lengths),max_candidate_tokens=max(lengths),queries_over_limit=sum(x>model.max_seq_length for x in qlengths),instruction=instruction))
 del model
methods=list(dict.fromkeys(r['method'] for r in rows)); out['metrics']=[]
for m in methods:
 rr=[r for r in rows if r['method']==m];groups=defaultdict(list)
 for r in rr:groups[r['course']].append(r)
 out['metrics'].append(dict(method=m,**{k:float(np.mean([np.mean([x[k] for x in g]) for g in groups.values()])) for k in ['r1','r3','r5','mrr']}))
# One deterministic query per label avoids counting PHIL twice in McNemar.
ids=[min(r['id'] for r in data if r['course']==c) for c in sorted({r['course'] for r in data})]
out['paired']=[]
for comp in ['tfidf','bm25','MPNet raw dot','MiniLM cosine','BGE cosine','BM25 stem stop']:
 aa={r['id']:r for r in rows if r['method']=='embedding'};bb={r['id']:r for r in rows if r['method']==comp}
 for metric in ['r1','r3','r5']:
  win=sum(aa[i][metric]>bb[i][metric] for i in ids);loss=sum(aa[i][metric]<bb[i][metric] for i in ids)
  out['paired'].append(dict(comparator=comp,metric=metric,n=71,wins=win,losses=loss,p=float(binomtest(win,win+loss,.5).pvalue) if win+loss else 1.))
ps=sorted(range(len(out['paired'])),key=lambda i:out['paired'][i]['p']);last=0
for j,i in enumerate(ps):
 last=max(last,min(1,(len(ps)-j)*out['paired'][i]['p']));out['paired'][i]['holm_p']=last
overlap=[]
for r in data:
 q=set(e.tokens(r['text']));d=set(e.tokens(docs[codes.index(r['course'])]));ov=len(q&d)/len(q|d)
 overlap.append(dict(id=r['id'],course=r['course'],jaccard=ov))
median=float(np.median([r['jaccard'] for r in overlap]));out['overlap']={'median':median,'min':min(r['jaccard'] for r in overlap),'max':max(r['jaccard'] for r in overlap),'rows':overlap,'strata':[]}
for group in ['low','high']:
 selected={r['id'] for r in overlap if (r['jaccard']<=median)==(group=='low')}
 for m in ['embedding','tfidf','bm25','BGE cosine']:
  rr=[r for r in rows if r['id'] in selected and r['method']==m]
  out['overlap']['strata'].append(dict(group=group,method=m,n=len(rr),**{k:float(np.mean([x[k] for x in rr])) for k in ['r1','r3','r5','mrr']}))
out['chance']={f'r{k}':k/91 for k in [1,3,5]};out['chance']['mrr']=sum(1/k for k in range(1,92))/91
fr=list(csv.DictReader((ROOT/'paper/revision_20260914/results/independent_format_scores.csv').open(encoding='utf-8-sig')))
x=[float(r['pdf_score']) for r in fr];y=[float(r['docx_score']) for r in fr]
out['format']={'n':len(x),'pearson':float(pearsonr(x,y).statistic),'spearman':float(spearmanr(x,y).statistic),'note':'Pooled score association, not candidate ranking agreement or evidence of identical content.'}
out['failures']=[dict(r,text=next(x['text'] for x in data if x['id']==r['id'])) for r in rows if r['method']=='embedding' and r['rank']>5]
(HERE/'analysis.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
(HERE/'rankings.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in out.items() if k not in ['overlap','failures']},indent=2),flush=True)
