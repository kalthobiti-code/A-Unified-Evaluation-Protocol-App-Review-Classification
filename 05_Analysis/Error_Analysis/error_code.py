"""Verify final qualitative evidence and reproduce Tables24/26 and reliability.

Python3.10+ standard library only. No model loading, training, sampling, or
automated assignment of human qualitative categories takes place.
"""
from pathlib import Path
from collections import Counter
from zipfile import ZipFile
from xml.etree import ElementTree as ET
import argparse, csv, json, hashlib, posixpath

NS={'w':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
BASE=Path(__file__).resolve().parent
DS=('f-droid','clap','pan')
PAR=('Zero-Shot','Prompting','PEFT')
CODES=tuple(f'C{i}' for i in range(1,6))

def require(test, message):
    if not test: raise ValueError(message)

def read_xlsx(path, sheet=None):
    """Read supplied flat prediction inputs without external packages."""
    with ZipFile(path) as z:
        strings=[]
        if 'xl/sharedStrings.xml' in z.namelist():
            for si in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('w:si',NS):
                strings.append(''.join(si.itertext()))
        book=ET.fromstring(z.read('xl/workbook.xml'))
        sheets=book.findall('w:sheets/w:sheet',NS)
        chosen=next((s for s in sheets if s.get('name')==sheet),None) if sheet else sheets[0]
        require(chosen is not None,f'Missing sheet {sheet} in {path.name}')
        rid=chosen.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id')
        rels=ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))
        target=next(r.get('Target') for r in rels if r.get('Id')==rid)
        member=target.lstrip('/') if target.startswith('/') else posixpath.normpath('xl/'+target)
        rows=[]
        for row in ET.fromstring(z.read(member)).findall('w:sheetData/w:row',NS):
            result={}
            for cell in row.findall('w:c',NS):
                letters=''.join(c for c in cell.get('r','') if c.isalpha())
                v=cell.find('w:v',NS)
                val=v.text if v is not None else ''
                if cell.get('t')=='s':val=strings[int(val)]
                elif cell.get('t')=='inlineStr':val=''.join(cell.find('w:is',NS).itertext())
                result[letters]=val or ''
            rows.append(result)
        header=rows[0]
        return [{name:r.get(k,'') for k,name in header.items() if name} for r in rows[1:]]

def write_csv(path, rows, fields):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,default=BASE/'results')
    args=ap.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    d=json.loads((BASE/'qualitative_final.json').read_text(encoding='utf8'))
    cases=d['cases'];ind=d['independent_coding'];res=d['consensus_resolutions']
    require(len(cases)==118 and len({r['id'] for r in cases})==118,'Expected118 unique cases')
    require(len(ind)==30 and len({r['id'] for r in ind})==30,'Expected30 independent cases')
    by_id={r['id']:r for r in cases}
    require(all(r['Error_Category'] in CODES for r in cases),'Invalid qualitative code')
    require(all(r['true_label']!=r['predicted_label'] for r in cases),'Correct prediction in error sample')
    expected_errors={'f-droid':(870,1224,252),'clap':(1764,2050,355),'pan':(486,835,290)}
    controls=[]
    for ds in DS:
        for i,p in enumerate(PAR):
            if p=='PEFT':
                name=f'all_folds_predictions{ds}.xlsx';rows=read_xlsx(BASE/name)
                gold,pred='true_label','pred_label'
            else:
                suffix='zeroshot' if p=='Zero-Shot' else 'fewshot'
                name=f'RESULT_{ds}_meta-llama-3-8b-instruct_{suffix}.xlsx'
                rows=read_xlsx(BASE/name,'Predictions');gold,pred='gold','Predicted'
            total_errors=sum(r[gold]!=r[pred] for r in rows)
            require(total_errors==expected_errors[ds][i],f'Error-pool mismatch: {ds}/{p}')
            triples={(r['text'],r[gold],r[pred]) for r in rows}
            subset=[r for r in cases if r['dataset']==ds and r['paradigm']==p]
            for r in subset:
                require((r['text'],r['true_label'],r['predicted_label']) in triples,f'Prediction mismatch {r["id"]}')
                if r['source_row_candidates']:
                    ids={str(x) for x in r['source_row_candidates']}
                    matches=[x for x in rows if x.get('source_row_id') in ids]
                    require(matches and all((x['text'],x[gold],x[pred])==(r['text'],r['true_label'],r['predicted_label']) for x in matches),f'Source-row mismatch {r["id"]}')
            controls.append(dict(dataset=ds,paradigm=p,total_rows=len(rows),total_errors=total_errors,qualitative_n=len(subset)))
    for r in ind:
        require(r['id'] in by_id,'Independent case absent from final sample')
        c=by_id[r['id']]
        require((r['text'],r['true_label'],r['predicted_label'])==(c['text'],c['true_label'],c['predicted_label']),'Independent evidence differs from final prediction')
        require(r['Agreement']==int(r['Primary_Code']==r['Coder2_Code']),'Wrong agreement field')
    require(len({(r['dataset'],r['paradigm']) for r in ind})==9,'Independent subset does not cover9 conditions')
    pa=Counter(r['Primary_Code'] for r in ind);pb=Counter(r['Coder2_Code'] for r in ind)
    n=len(ind);agree=sum(r['Agreement'] for r in ind);po=agree/n
    pe=sum(pa[k]*pb[k] for k in CODES)/n**2;kappa=(po-pe)/(1-pe)
    require(agree==24 and abs(kappa-d['reliability']['cohen_kappa'])<1e-12,'Reliability mismatch')
    require(len(res)==6,'Expected6 consensus resolutions')
    require(sum(r['Primary_Code']!=r['Final_Consensus_Code'] for r in res)==4,'Expected4 consensus category changes')
    for r in res:require(by_id[r['id']]['Error_Category']==r['Final_Consensus_Code'],'Consensus not preserved')
    table25=[]
    for ds in DS:
        for p in PAR:
            subset=[r for r in cases if r['dataset']==ds and r['paradigm']==p]
            co=Counter(r['Error_Category'] for r in subset)
            table25.append(dict(dataset=ds,paradigm=p,n=len(subset),**{k:co[k] for k in CODES}))
    total=Counter(r['Error_Category'] for r in cases)
    require(total==Counter({'C1':12,'C2':38,'C3':18,'C4':15,'C5':35}),'Category total mismatch')
    saved=read_xlsx(BASE/'Error_Coding_Complete_118.xlsx','Cases')
    require(len(saved)==118,'Workbook case count differs')
    for x,c in zip(saved,cases):
        require(all(x[k]==str(c[k]) for k in ['id','dataset','paradigm','text','true_label','predicted_label','Error_Category']),'Workbook cases differ from final JSON')
    table25.append(dict(dataset='Total',paradigm='',n=len(cases),**{k:total[k] for k in CODES}))
    write_csv(args.output/'Table24_sample_sizes.csv',[{k:r[k] for k in ('dataset','paradigm','n')} for r in table25[:-1]],['dataset','paradigm','n'])
    write_csv(args.output/'Table26_category_counts.csv',table25,['dataset','paradigm','n',*CODES])
    fields=['id','dataset','paradigm','configuration','text','true_label','predicted_label','Error_Category','coding_order','independently_double_coded']
    write_csv(args.output/'coded_cases_118.csv',[{k:r[k] for k in fields} for r in cases],fields)
    write_csv(args.output/'independent_coding_30.csv',ind,list(ind[0]))
    report=dict(status='PASS',n=len(cases),peft_n=sum(r['paradigm']=='PEFT' for r in cases),
       independent_n=n,agreements=agree,agreement=po,expected_agreement=pe,cohen_kappa=kappa,
       double_coded_coverage=n/len(cases),prediction_controls=controls,
       scope='Final coded sample and supplied prediction evidence. No new coding, sampling, training or semantic saturation verification.',
       independent_subset_note='Eligibility-filtered historical independent subset; not a new random sample of the final118 cases.')
    (args.output/'QUALITATIVE_VERIFICATION_REPORT.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f'PASS: {len(cases)} cases,39 PEFT,30 independently coded,24 agreements, kappa={kappa:.10f}')
    print(f'All9 prediction inputs and final category counts verified. Results: {args.output}')

if __name__=='__main__':main()
