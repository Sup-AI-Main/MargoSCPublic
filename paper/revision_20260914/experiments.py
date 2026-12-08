"""Reproducible document-only revision experiments; never logs credentials."""
from __future__ import annotations
import argparse, csv, hashlib, json, os, re, sys, time, urllib.request, urllib.error
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
import check_outcomes as co
from pypdf import PdfReader
from docx import Document

SEED = 20260914
MODEL = 'sentence-transformers/multi-qa-mpnet-base-dot-v1'
DATA = HERE / 'data'
RESULTS = HERE / 'results'

def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')
    temp.replace(path)

def csvout(name, rows):
    RESULTS.mkdir(exist_ok=True)
    if not rows: return
    with (RESULTS / name).open('w', newline='', encoding='utf-8-sig') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def sha(s): return hashlib.sha256(s.encode('utf-8')).hexdigest()
def minimal(s): return re.sub(r'\s+', ' ', s).strip().lower()
def tokens(s): return re.findall(r'[a-z]+|\d+|[<>=+*/^-]', s.lower())

def baselines():
    raw=(ROOT/'Margo Syllabus Checker/functions/actsBaselines.js').read_text(encoding='utf-8')
    b=json.JSONDecoder().raw_decode(raw.split('export const ACTS_BASELINES =',1)[1].lstrip())[0]
    raw=(ROOT/'Margo Syllabus Checker/functions/index.js').read_text(encoding='utf-8')
    for key, content in re.findall(r'(\w+):\s*`([^`]+)`',raw):
        code=re.match(r'([A-Z]{4})\s*(\d{4})',content)
        if code: b[''.join(code.groups())]=content
    return b

def all_sentences(text):
    return list(dict.fromkeys(s.strip(' -•\t') for s in re.split(r'\n+|(?<=[.!?])\s+',text)
                             if len(s.strip())>=12))

def prepare():
    rng=np.random.default_rng(SEED)
    b=baselines(); dump(DATA/'baselines.json',b)
    outcomes=[]
    for code,txt in sorted(b.items()):
        spec=co._parse_baseline_md_text(txt,code)
        for i,o in enumerate(spec.outcomes):
            if len(o)>=3: outcomes.append(dict(id=f'{code}_{i:02d}',course=code,text=o))
    dump(DATA/'all_outcomes.json',outcomes)
    selected=['ENGL1013','ENGL1023','ENGL2013','MATH1103','MATH1113','MATH1203',
              'BIOL1004','BIOL1014','BIOL2004','HIST2113','PLSC2003','ECON2103']
    bench=[]
    for course in selected:
        items=[o for o in outcomes if o['course']==course]
        for idx in sorted(rng.choice(len(items),min(8,len(items)),replace=False)):
            o=items[int(idx)]; text=o['text']
            corrupt=list(text)
            positions=[i for i,c in enumerate(corrupt) if c.isalpha()]
            for j in rng.choice(positions,max(1,int(len(positions)*.05)),replace=False):
                corrupt[int(j)]='x'
            query_norm=co._normalize_for_embedding(text)
            pool=[]; seen={query_norm}
            for d in rng.permutation(outcomes):
                k=co._normalize_for_embedding(d['text'])
                if k not in seen:
                    seen.add(k); pool.append(d['text'])
                if len(pool)==200: break
            bench.append({**o,'exact':text,'wrapped':'This course includes instruction and practice in the following outcome: '+text,
                          'corrupted':''.join(corrupt),'excluded':'The following outcome is explicitly excluded and is not taught or assessed in this course: '+text,
                          'distractors':pool})
    dump(DATA/'benchmark.json',bench)
    corpus=[]; roots=['ADHE','English','Math','Biology']
    paths=[p for d in roots for p in (ROOT/d).rglob('*') if p.is_file() and p.suffix.lower() in {'.pdf','.docx','.doc','.rtf'}]
    paths += [ROOT/'BLAW.pdf',ROOT/'Syllabus Legal Env of Bus Spring 2025.docx']
    for p in sorted(paths):
        row={'file':str(p.relative_to(ROOT)),'suffix':p.suffix.lower(),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'status':'ok'}
        try:
            if p.suffix.lower()=='.pdf':
                r=PdfReader(p); text='\n'.join(page.extract_text() or '' for page in r.pages)
                row['pages']=len(r.pages)
            elif p.suffix.lower()=='.docx':
                doc=Document(p); text='\n'.join([x.text for x in doc.paragraphs]+[' | '.join(c.text for c in rr.cells) for t in doc.tables for rr in t.rows])
            else: text=''; row['status']='legacy_format_no_native_parser'
            if not text.strip() and row['status']=='ok': row['status']='no_extractable_text'
            row['text']=text; row['text_sha256']=sha(minimal(text)); row['chars']=len(text)
            c,s=co._gather_candidates(text); row['candidates']=c; row['sources']=s
        except Exception as e:
            row.update(status=type(e).__name__,text='',chars=0,candidates=[],sources=[],text_sha256='')
        corpus.append(row)
    dump(DATA/'corpus_private.json',corpus)
    csvout('inventory.csv',[{k:v for k,v in r.items() if k not in {'text','candidates','sources'}} for r in corpus])
    dump(DATA/'manifest.json',{'seed':SEED,'guidelines':len(b),'outcomes':len(outcomes),'benchmark_outcomes':len(bench),
                             'benchmark_courses':dict(Counter(x['course'] for x in bench)), 'files':len(corpus),
                             'statuses':dict(Counter(x['status'] for x in corpus)),
                             'source_code_sha256':hashlib.sha256((ROOT/'check_outcomes.py').read_bytes()).hexdigest(),
                             'benchmark_sha256':hashlib.sha256((DATA/'benchmark.json').read_bytes()).hexdigest()})
    print((DATA/'manifest.json').read_text(),flush=True)

def load_env():
    # Read only needed values, do not expose the full .env to logs or exceptions.
    vals={}
    p=ROOT/'Margo Syllabus Checker/.env'
    for line in p.read_text(encoding='utf-8-sig').splitlines():
        m=re.match(r'\s*(?:export\s+)?([A-Z0-9_]+)\s*=\s*(.*)',line)
        if m: vals[m[1]]=m[2].strip().strip('\"\'')
    key=vals.get('OPENROUTER_API_KEY') or os.getenv('OPENROUTER_API_KEY')
    if not key: raise RuntimeError('Configured OpenRouter key unavailable; no secret printed.')
    return key

class Embed:
    def __init__(self):
        self.cache_path=DATA/'embedding_cache.json'
        self.cache=json.loads(self.cache_path.read_text()) if self.cache_path.exists() else {}
        self.key=None; self.requests=0
    def encode(self,texts):
        missing=list(dict.fromkeys(x for x in texts if sha(x) not in self.cache))
        if missing and self.key is None: self.key=load_env()
        for start in range(0,len(missing),48):
            batch=missing[start:start+48]
            req=urllib.request.Request('https://openrouter.ai/api/v1/embeddings',data=json.dumps({'model':MODEL,'input':batch}).encode(),
                                       headers={'Authorization':'Bearer '+self.key,'Content-Type':'application/json'})
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(req,timeout=90) as resp: result=json.load(resp)
                    break
                except urllib.error.HTTPError as e:
                    if e.code not in [429,500,502,503,504] or attempt==2:
                        raise RuntimeError(f'Embedding API HTTP {e.code}; response suppressed to protect credentials') from None
                    time.sleep(2**attempt)
                except urllib.error.URLError:
                    raise RuntimeError('Embedding API network unavailable; credentials were not logged') from None
            items=sorted(result.get('data',[]),key=lambda x:x['index'])
            if len(items)!=len(batch): raise RuntimeError('Embedding response count mismatch')
            for t,v in zip(batch,items):
                a=np.asarray(v['embedding'],dtype=np.float32)
                if a.shape!=(768,) or not np.isfinite(a).all(): raise RuntimeError('Invalid vector')
                self.cache[sha(t)]=(a/max(float(np.linalg.norm(a)),1e-12)).tolist()
            self.requests+=1
            dump(self.cache_path,self.cache)
            with (DATA/'api_metadata.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps({'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'requested_model':MODEL,
                                    'response_model':result.get('model'),'usage':result.get('usage'),'batch_count':len(batch)})+'\n')
            print(f'Embedding batch {self.requests}: {min(start+48,len(missing))}/{len(missing)} new texts; cache {len(self.cache)}',flush=True)
        return np.array([self.cache[sha(x)] for x in texts],dtype=np.float32)

class LocalEmbed:
    """Cached SentenceTransformer modules and pooling, strictly offline."""
    def __init__(self):
        os.environ['HF_HUB_OFFLINE']='1'; os.environ['TRANSFORMERS_OFFLINE']='1'
        os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
        import torch
        from sentence_transformers import SentenceTransformer
        torch.set_num_threads(6)
        self.model=SentenceTransformer(MODEL,local_files_only=True,device='cuda' if torch.cuda.is_available() else 'cpu')
        self.cache_path=DATA/'local_embedding_cache.json'
        self.cache=json.loads(self.cache_path.read_text()) if self.cache_path.exists() else {}
        self.requests=0
        print('Offline model:',MODEL,'device:',self.model.device,'max_seq_length:',self.model.max_seq_length,flush=True)
    def encode(self,texts):
        missing=list(dict.fromkeys(x for x in texts if sha(x) not in self.cache))
        for start in range(0,len(missing),128):
            batch=missing[start:start+128]
            vectors=self.model.encode(batch,normalize_embeddings=True,batch_size=32,show_progress_bar=False)
            for t,a in zip(batch,vectors): self.cache[sha(t)]=a.tolist()
            dump(self.cache_path,self.cache)
            print(f'Local embeddings {min(start+128,len(missing))}/{len(missing)}; cache {len(self.cache)}',flush=True)
        return np.array([self.cache[sha(x)] for x in texts],dtype=np.float32)

def lexical(query,candidates,method):
    docs=[Counter(tokens(x)) for x in candidates]; q=Counter(tokens(query)); n=len(docs)
    df=Counter(t for d in docs for t in d); lengths=np.array([sum(d.values()) for d in docs]); avg=max(float(lengths.mean()),1.)
    if method=='bm25':
        return np.array([sum(np.log(1+(n-df[t]+.5)/(df[t]+.5))*d[t]*2.5/(d[t]+1.5*(.25+.75*lengths[i]/avg)) for t in q if d[t]) for i,d in enumerate(docs)])
    idf={t:np.log((1+n)/(1+df[t]))+1 for t in set(df)|set(q)}
    qq={t:(1+np.log(v))*idf[t] for t,v in q.items()}; qnorm=np.sqrt(sum(v*v for v in qq.values()))
    ans=[]
    for d in docs:
        dd={t:(1+np.log(v))*idf[t] for t,v in d.items()}; den=qnorm*np.sqrt(sum(v*v for v in dd.values()))
        ans.append(sum(v*dd.get(t,0) for t,v in qq.items())/den if den else 0.)
    return np.array(ans)

def rank(scores):
    # Exact and near-floating-point ties get average rank; avoid insertion-order wins.
    return 1+int(np.sum(scores>scores[0]+1e-6))+.5*int(np.sum(np.abs(scores[1:]-scores[0])<=1e-6))

def ci(rows,key):
    groups=defaultdict(list)
    for r in rows: groups[r['course']].append(float(r[key]))
    vals=np.array([np.mean(v) for v in groups.values()])
    rng=np.random.default_rng(SEED)
    boot=np.mean(rng.choice(vals,(2000,len(vals)),replace=True),axis=1)
    return float(vals.mean()),*map(float,np.quantile(boot,[.025,.975]))

def run():
    bench=json.loads((DATA/'benchmark.json').read_text()); emb=LocalEmbed(); norm=co._normalize_for_embedding
    texts=set()
    for b in bench:
        for t in [b['text'],co._expand_baseline_outcome(b['text']),*[b[k] for k in ['exact','wrapped','corrupted','excluded']],*b['distractors']]:
            texts.add(norm(t)); texts.add(minimal(t))
    emb.encode(sorted(texts))
    rows=[]; excluded=[]; stress=[]
    for b in bench:
        for variant in ['exact','wrapped','corrupted']:
            cand=[b[variant]]+b['distractors'][:49]
            for config in ['tfidf','bm25','embedding','expanded','minimal']:
                if config in ['tfidf','bm25']: scores=lexical(b['text'],cand,config)
                else:
                    nn=minimal if config=='minimal' else norm
                    q=co._expand_baseline_outcome(b['text']) if config=='expanded' else b['text']
                    scores=emb.encode([nn(q)])[0]@emb.encode([nn(c) for c in cand]).T
                rr=rank(scores)
                rows.append({'id':b['id'],'course':b['course'],'variant':variant,'config':config,'rank':rr,
                             'r1':int(rr<=1),'r3':int(rr<=3),'r5':int(rr<=5),'mrr':1/rr,'target_score':float(scores[0]),'maximum_score':float(max(scores))})
        for config in ['embedding','expanded','minimal']:
            nn=minimal if config=='minimal' else norm
            q=co._expand_baseline_outcome(b['text']) if config=='expanded' else b['text']
            v=emb.encode([nn(q)])[0]
            ss=v@emb.encode([nn(b['wrapped']),nn(b['excluded'])]).T
            excluded.append({'id':b['id'],'course':b['course'],'config':config,'included':float(ss[0]),'excluded':float(ss[1]),
                             'directional_success':int(ss[0]>ss[1]+1e-6),'excluded_ge055':int(ss[1]>=.55),'excluded_ge062':int(ss[1]>=.62)})
            sc=v@emb.encode([nn(c) for c in b['distractors']]).T
            for n in [10,25,50,100,200]:
                stress.append({'id':b['id'],'course':b['course'],'config':config,'candidates':n,'maximum_score':float(max(sc[:n])),
                               'ge055':int(max(sc[:n])>=.55),'ge062':int(max(sc[:n])>=.62)})
    csvout('retrieval.csv',rows); csvout('exclusion.csv',excluded); csvout('candidate_count.csv',stress)
    summary=[]
    for config in ['tfidf','bm25','embedding','expanded','minimal']:
        for variant in ['exact','wrapped','corrupted']:
            subset=[r for r in rows if r['config']==config and r['variant']==variant]
            r={'config':config,'variant':variant,'n':len(subset)}
            for metric in ['r1','r3','r5','mrr']:
                mean,lo,hi=ci(subset,metric); r.update({metric:mean,metric+'_lo':lo,metric+'_hi':hi})
            summary.append(r)
    csvout('retrieval_summary.csv',summary)
    thresholds=[]
    for conf in ['embedding','expanded','minimal']:
        ss=[r for r in excluded if r['config']==conf]
        for t in np.arange(.3,.901,.01):
            thresholds.append({'config':conf,'threshold':round(float(t),2),'n':len(ss),
                               'inclusion_crossing':float(np.mean([r['included']>=t for r in ss])),
                               'exclusion_crossing':float(np.mean([r['excluded']>=t for r in ss]))})
    csvout('threshold_sensitivity.csv',thresholds)
    extraction(bench,emb); natural(emb); normalization(emb)
    dump(RESULTS/'run_metadata.json',{'seed':SEED,'model':MODEL,'numpy':np.__version__,'python':sys.version,'cache_vectors':len(emb.cache),'new_api_requests':emb.requests,'completed_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())})
    print('EXPERIMENTS COMPLETE',flush=True)

def extraction(bench,emb):
    rows=[]; pending=[]
    for b in bench:
        target=b['wrapped']
        for location in ['outcomes','assignments','unheaded']:
            prefix={'outcomes':'Student Learning Outcomes\n- ','assignments':'Assignments\n- ','unheaded':'Additional information\n'}[location]
            doc='Course Description\nThis course introduces academic work and practical exercises.\n\n'+prefix+target+'\n\nGrading\nFinal grades follow the published rubric.'
            candidates,sources=co._gather_candidates(doc)
            pools={'deployed':candidates,'no_description_windows':[c for c,s in zip(candidates,sources) if s!='description' or c in co._split_to_candidate_sentences(co._candidate_description(doc))],
                   'all_sentences':all_sentences(doc)}
            for config,pool in pools.items():
                norm=co._normalize_for_embedding
                gold=[i for i,c in enumerate(pool) if norm(target) in norm(c)]
                pending.append((b,location,config,pool,gold))
    emb.encode(sorted({co._normalize_for_embedding(c) for _,_,_,pool,_ in pending for c in pool}))
    for b,loc,config,pool,gold in pending:
        rr=0.
        if gold and pool:
            scores=emb.encode([co._normalize_for_embedding(co._expand_baseline_outcome(b['text']))])[0]@emb.encode([co._normalize_for_embedding(c) for c in pool]).T
            best=max(float(scores[g]) for g in gold)
            r=1+sum(scores>best+1e-6)+.5*sum((np.abs(scores-best)<=1e-6)&np.array([i not in gold for i in range(len(pool))]))
            rr=1/float(r)
        rows.append({'id':b['id'],'course':b['course'],'location':loc,'config':config,'candidates':len(pool),'preserved':int(bool(gold)),'mrr':rr,'r1':int(rr>=1.-1e-6)})
    csvout('extraction_ablation.csv',rows)

def natural(emb):
    corpus=json.loads((DATA/'corpus_private.json').read_text()); b=baselines(); rows=[]
    biology={'A-StateBio.pdf':'BIOL1004','UACCBBio.pdf':'BIOL1004',
             'UarkEastArkBio.pdf':'BIOL1014','ASUMSBio.pdf':'BIOL1014'}
    for doc in corpus:
        p=doc['file']
        if doc['status']!='ok': continue
        if p.startswith('ADHE\\Composition II'): code='ENGL1023'
        elif p.startswith('ADHE\\Composition I') or p.startswith('English'): code='ENGL1013'
        elif p.startswith('Math'): code='MATH1103'
        elif p.startswith('Biology'): code=biology[Path(p).name]
        elif p=='BLAW.pdf' or p=='Syllabus Legal Env of Bus Spring 2025.docx': code='BLAW2013'
        else: continue
        spec=co._parse_baseline_md_text(b[code],code); pool=doc['candidates']
        if not pool: continue
        emb.encode([co._normalize_for_embedding(c) for c in pool])
        qtexts=[co._expand_baseline_outcome(q) for q in spec.outcomes]
        qq=emb.encode([co._normalize_for_embedding(q) for q in qtexts]); cc=emb.encode([co._normalize_for_embedding(c) for c in pool])
        for i,scores in enumerate(qq@cc.T):
            j=int(np.argmax(scores)); rows.append({'file':p,'course':code,'outcome':i,'score':float(scores[j]),'source':doc['sources'][j],'candidate_count':len(pool)})
        csvout('natural_corpus_scores.csv',rows)
        print(f'Corpus scored {p}: {len(spec.outcomes)} outcomes / {len(pool)} candidates',flush=True)
    csvout('natural_corpus_scores.csv',rows)
    pairs=[]; bystem=defaultdict(dict)
    for doc in corpus:
        if doc['status']=='ok': bystem[str(Path(doc['file']).with_suffix(''))][doc['suffix']]=doc
    for stem,d in bystem.items():
        if '.pdf' in d and '.docx' in d:
            a,z=d['.pdf'],d['.docx']; aa=set(map(co._normalize_for_embedding,a['candidates'])); zz=set(map(co._normalize_for_embedding,z['candidates']))
            pairs.append({'stem':stem,'pdf_chars':a['chars'],'docx_chars':z['chars'],'same_text':int(a['text_sha256']==z['text_sha256']),
                          'pdf_candidates':len(aa),'docx_candidates':len(zz),'candidate_jaccard':len(aa&zz)/max(1,len(aa|zz))})
    csvout('independent_format_pairs.csv',pairs)

def normalization(emb):
    pairs=[('Solve x + 2 = 5.','Solve x + 7 = 9.'),('Solve x < 2.','Solve x > 2.'),('Graph y = x^2.','Graph y = x^3.'),
           ('Differentiate x^2.','Differentiate x^3.'),('Explain 2 cell divisions.','Explain 1 cell division.'),
           ('Evaluate f(x) + g(x).','Evaluate f(x) - g(x).')]
    texts=[minimal(t) for p in pairs for t in p]; emb.encode(texts); rows=[]
    for a,b in pairs:
        norm=co._normalize_for_embedding; emb.encode([norm(a),norm(b)])
        va=emb.encode([norm(a),norm(b)]); vb=emb.encode([minimal(a),minimal(b)])
        rows.append({'a':a,'b':b,'normalized_a':norm(a),'normalized_b':norm(b),'collision':int(norm(a)==norm(b)),
                     'deployed_similarity':float(va[0]@va[1]),'minimal_similarity':float(vb[0]@vb[1])})
    csvout('normalization_collisions.csv',rows)

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('stage',choices=['prepare','probe','run']); args=parser.parse_args()
    if args.stage=='prepare': prepare()
    elif args.stage=='probe':
        e=Embed(); a=e.encode(['This course teaches academic writing.','This course covers cell biology.']); print('API probe passed:',a.shape,flush=True)
    else: run()
