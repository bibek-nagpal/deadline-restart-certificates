"""Check numerical source hashes, references and final PDF integrity."""
from pathlib import Path
import hashlib,json,re
from restart_certification.paths import ROOT,RESULTS
def main():
    import fitz
    paper=ROOT/'paper';checks={}
    record=json.loads((paper/'NUMERICAL_CONSISTENCY.json').read_text())
    for name,sha in record['source_sha256'].items():
        path=RESULTS/name.removeprefix('results/')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==sha,name
    checks['numerical_source_hashes']=len(record['source_sha256'])
    sources={'matched_source.csv':'main/benchmark_summary.csv','finite_power_source.csv':'main/finite_power.csv','cost_source.csv':'main/pilot_costs.csv','solver_source.csv':'main/solver_positive/summary.csv'}
    for name,rel in sources.items():assert (paper/'tables'/name).read_bytes()==(RESULTS/rel).read_bytes(),name
    tex=(paper/'main.tex').read_text();inputs=''.join(p.read_text() for p in (paper/'tables').glob('*.tex'))
    keys=set(re.findall(r'@\w+\{([^,]+),',(paper/'references.bib').read_text()))
    cited={k.strip() for group in re.findall(r'\\cite\w*(?:\[[^\]]*\])?\{([^}]+)\}',tex) for k in group.split(',')}
    assert cited<=keys,cited-keys
    labels=re.findall(r'\\label\{([^}]+)\}',tex+inputs)
    assert len(labels)==len(set(labels))
    refs=set(re.findall(r'\\(?:eqref|ref)\{([^}]+)\}',tex+inputs));assert refs<=set(labels),refs-set(labels)
    doc=fitz.open(paper/'main.pdf');text='';fonts=set()
    for i,page in enumerate(doc):
        pt=page.get_text();assert len(pt)>300,(i+1,'near-empty page');text+=pt
        for b in page.get_text('blocks'):
            if b[4].strip().isdigit():continue
            assert b[0]>=60 and b[2]<=page.rect.width-60 and b[1]>=40 and b[3]<=page.rect.height-50,(i+1,b[:4])
        fonts.update(f[0] for f in page.get_fonts())
    assert '??' not in text
    for value in ['0.345235','0.344246','0.2756','0.27599','0.35204','0.981684']:assert value in text,value
    for xref in fonts:assert doc.extract_font(xref)[3],xref
    checks.update(citations=len(cited),unique_reference_labels=len(labels),pages=len(doc),embedded_fonts=len(fonts),text_bounds_passed=True,critical_reported_values_present=True)
    log=paper/'main.log'
    if log.exists():
        issues=re.findall(r'^.*(?:Overfull|Underfull|undefined|Missing character|Warning).*$' ,log.read_text(errors='replace'),re.MULTILINE)
        assert not issues,issues
        checks['tex_warnings']=issues
    print(json.dumps(checks,indent=2));return checks
